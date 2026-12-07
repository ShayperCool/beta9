package repository

import (
	"context"
	"errors"
	"sort"
	"strconv"

	"github.com/beam-cloud/beta9/pkg/common"
	"github.com/beam-cloud/beta9/pkg/types"
	"github.com/redis/go-redis/v9"
)

// ErrEvictionVictimsChanged means the chosen victims changed before the placement committed.
var ErrEvictionVictimsChanged = errors.New("eviction victims changed before placement committed")

// ErrWorkerCapacityChanged means the scheduler selected the worker from a stale snapshot.
var ErrWorkerCapacityChanged = errors.New("worker capacity changed after selection")

var ErrInsufficientEvictableCapacity = errors.New("unable to schedule container, worker out of free and evictable capacity")

// reclaimable is the one definition of capacity a non-evictable request may
// take: an evictable container on the worker that is pending or running and
// not already being evicted. Advertisement, victim selection and the Lua
// re-validation all use it.
func reclaimable(state *types.ContainerState, workerID string) bool {
	return state != nil && state.Evictable && !state.Evicting && state.WorkerId == workerID &&
		(state.Status == types.ContainerStatusPending || state.Status == types.ContainerStatusRunning)
}

// evictionVictim is a reclaimable container the scheduler will stop to make
// room for a non-evictable request.
type evictionVictim struct {
	containerID  string
	stateKey     string
	cpu          int64
	memory       int64
	gpu          uint32
	drainSeconds uint32
}

// indexedContainerFields is the subset of a container state hash the
// scheduler reads for capacity and victim selection.
var indexedContainerFields = []string{"container_id", "status", "worker_id", "evictable", "evicting",
	"cpu", "memory", "gpu", "gpu_count", "drain_seconds", "evict_order", "started_at", "reserved_cpu"}

// indexedContainerStates loads the worker's containers in one pipelined round trip.
func (r *WorkerRedisRepository) indexedContainerStates(ctx context.Context, workerID string) ([]*types.ContainerState, error) {
	indexKey := common.RedisKeys.SchedulerContainerWorkerIndex(workerID)
	keys, err := r.rdb.SMembers(ctx, indexKey).Result()
	if err != nil {
		return nil, err
	}
	if len(keys) == 0 {
		return nil, nil
	}
	pipe := r.rdb.Pipeline()
	cmds := make([]*redis.SliceCmd, len(keys))
	for i, key := range keys {
		cmds[i] = pipe.HMGet(ctx, key, indexedContainerFields...)
	}
	if _, err := pipe.Exec(ctx); err != nil {
		return nil, err
	}
	states := make([]*types.ContainerState, 0, len(keys))
	var stale []interface{}
	for i, cmd := range cmds {
		state, ok := containerStateFromFields(cmd.Val())
		if !ok || state.WorkerId != workerID {
			stale = append(stale, keys[i])
			continue
		}
		if state.ContainerId == "" {
			state.ContainerId = containerIDFromStateKey(keys[i])
		}
		states = append(states, state)
	}
	if len(stale) > 0 {
		if err := r.rdb.SRem(ctx, indexKey, stale...).Err(); err != nil {
			return nil, err
		}
	}
	return states, nil
}

// containerStateFromFields decodes an HMGET of indexedContainerFields. ok is
// false when the hash no longer exists (every field nil).
func containerStateFromFields(values []interface{}) (*types.ContainerState, bool) {
	if len(values) != len(indexedContainerFields) {
		return nil, false
	}
	str := func(i int) string { s, _ := values[i].(string); return s }
	i64 := func(i int) int64 { v, _ := strconv.ParseInt(str(i), 10, 64); return v }
	boolean := func(i int) bool { return str(i) == "1" || str(i) == "true" }
	exists := false
	for _, v := range values {
		if v != nil {
			exists = true
			break
		}
	}
	if !exists {
		return nil, false
	}
	return &types.ContainerState{
		ContainerId:  str(0),
		Status:       types.ContainerStatus(str(1)),
		WorkerId:     str(2),
		Evictable:    boolean(3),
		Evicting:     boolean(4),
		Cpu:          i64(5),
		Memory:       i64(6),
		Gpu:          str(7),
		GpuCount:     uint32(i64(8)),
		DrainSeconds: uint32(i64(9)),
		EvictOrder:   int32(i64(10)),
		StartedAt:    i64(11),
		ReservedCpu:  i64(12),
	}, true
}

// selectEvictionVictims picks reclaimable containers covering a shortfall:
// lowest EvictOrder first, then not yet running, then newest.
func (r *WorkerRedisRepository) selectEvictionVictims(ctx context.Context, worker *types.Worker, deficitCPU, deficitMemory, deficitGPU int64) ([]evictionVictim, error) {
	if deficitCPU <= 0 && deficitMemory <= 0 && deficitGPU <= 0 {
		return nil, nil
	}
	states, err := r.indexedContainerStates(ctx, worker.Id)
	if err != nil {
		return nil, err
	}
	return chooseVictims(states, worker, deficitCPU, deficitMemory, deficitGPU)
}

func chooseVictims(states []*types.ContainerState, worker *types.Worker, deficitCPU, deficitMemory, deficitGPU int64) ([]evictionVictim, error) {
	type candidate struct {
		evictionVictim
		order     int32
		running   bool
		startedAt int64
	}
	candidates := make([]candidate, 0)
	for _, state := range states {
		if !reclaimable(state, worker.Id) {
			continue
		}
		candidates = append(candidates, candidate{
			evictionVictim: evictionVictim{
				containerID:  state.ContainerId,
				stateKey:     common.RedisKeys.SchedulerContainerState(state.ContainerId),
				cpu:          state.CapacityCpu(),
				memory:       capacityMemoryForRequest(&types.ContainerRequest{Memory: state.Memory, UseVM: worker.Runtime == types.ContainerRuntimeMicroVM.String()}),
				gpu:          gpuCountForCapacity(state.Gpu, nil, state.GpuCount),
				drainSeconds: state.DrainSeconds,
			},
			order:     state.EvictOrder,
			running:   state.Status == types.ContainerStatusRunning,
			startedAt: state.StartedAt,
		})
	}
	sort.Slice(candidates, func(i, j int) bool {
		if candidates[i].order != candidates[j].order {
			return candidates[i].order < candidates[j].order
		}
		if candidates[i].running != candidates[j].running {
			return !candidates[i].running
		}
		if candidates[i].startedAt != candidates[j].startedAt {
			return candidates[i].startedAt > candidates[j].startedAt
		}
		return candidates[i].containerID < candidates[j].containerID
	})

	victims := make([]evictionVictim, 0)
	for _, c := range candidates {
		if deficitCPU <= 0 && deficitMemory <= 0 && deficitGPU <= 0 {
			break
		}
		helps := (deficitCPU > 0 && c.cpu > 0) || (deficitMemory > 0 && c.memory > 0) || (deficitGPU > 0 && c.gpu > 0)
		if !helps {
			continue
		}
		victims = append(victims, c.evictionVictim)
		deficitCPU -= c.cpu
		deficitMemory -= c.memory
		deficitGPU -= int64(c.gpu)
	}
	if deficitCPU > 0 || deficitMemory > 0 || deficitGPU > 0 {
		return nil, ErrInsufficientEvictableCapacity
	}
	return victims, nil
}

// workerGPUShareMultiplier resolves the active GPU share multiplier for a
// worker, preferring the multiplier stored directly on the worker record
// (supporting dynamic/private agent pools) and falling back to static config.
func (r *WorkerRedisRepository) workerGPUShareMultiplier(worker *types.Worker) types.GPUShareMultiplier {
	if worker == nil {
		return 0
	}
	if worker.GpuShareMultiplier > 0 {
		return worker.GpuShareMultiplier
	}
	if worker.PoolSelector != "" {
		if pool, ok := r.config.Pools[worker.PoolSelector]; ok && pool.GPUShareMultiplier.Enabled() {
			return pool.GPUShareMultiplier
		}
	}
	if worker.PoolName != "" {
		if pool, ok := r.config.Pools[worker.PoolName]; ok && pool.GPUShareMultiplier.Enabled() {
			return pool.GPUShareMultiplier
		}
	}
	return 0
}

// requestDependencies assigns each request only the victims whose capacity it
// consumes: idle capacity first, so a request that fits what is free carries
// no eviction dependency. On shared multi-GPU workers, a request that relies on
// eviction to reach MinFreeForGuaranteedFit also depends on those victims.
func requestDependencies(queued []queuedContainerRequest, free [3]int64, victims []evictionVictim, gpuShare types.GPUShareMultiplier, totalGPU uint32) (map[string][]string, map[string]uint32) {
	deps := make(map[string][]string, len(queued))
	drains := make(map[string]uint32, len(queued))
	remaining := make([][3]int64, len(victims))
	for i, v := range victims {
		remaining[i] = [3]int64{v.cpu, v.memory, int64(v.gpu)}
	}
	// For CPU/memory (and non-shared GPU), requests that may not evict are
	// evaluated first so they draw idle capacity and are never charged to a
	// victim. On shared GPU workers, GPU shares are evaluated in exact queued
	// (delivery) order to match reserveWorkerCapacity, ScheduleContainerRequests,
	// and the worker's delivery-ordered GPU reservation.
	order := make([]*types.ContainerRequest, 0, len(queued))
	for _, q := range queued {
		if !q.request.MayEvict() {
			order = append(order, q.request)
		}
	}
	for _, q := range queued {
		if q.request.MayEvict() {
			order = append(order, q.request)
		}
	}
	attachedByReq := make(map[string]map[int]bool, len(queued))
	attachVictim := func(containerID string, vi int) {
		set := attachedByReq[containerID]
		if set == nil {
			set = make(map[int]bool)
			attachedByReq[containerID] = set
		}
		if set[vi] {
			return
		}
		set[vi] = true
		deps[containerID] = append(deps[containerID], victims[vi].containerID)
		drains[containerID] = max(drains[containerID], victims[vi].drainSeconds)
	}

	for _, request := range order {
		reqGPU := int64(0)
		if !gpuShare.Enabled() {
			reqGPU = int64(gpuCountForCapacity(request.Gpu, request.GpuRequest, request.GpuCount))
		}
		need := [3]int64{request.CapacityCpu(), capacityMemoryForRequest(request), reqGPU}
		for axis := range need {
			take := min(need[axis], max(free[axis], 0))
			free[axis] -= take
			need[axis] -= take
		}
		if !request.MayEvict() {
			continue
		}
		for i := range victims {
			if need[0] <= 0 && need[1] <= 0 && need[2] <= 0 {
				break
			}
			used := false
			for axis := range need {
				if need[axis] > 0 && remaining[i][axis] > 0 {
					take := min(need[axis], remaining[i][axis])
					remaining[i][axis] -= take
					need[axis] -= take
					used = true
				}
			}
			if used {
				attachVictim(request.ContainerId, i)
			}
		}
	}

	if gpuShare.Enabled() {
		multiGPUShared := totalGPU > gpuShare.Effective()
		priorGPUVictims := make([]int, 0, len(victims))
		priorGPUVictimSet := make(map[int]bool, len(victims))
		remIdleGPU := max(free[2], 0)
		for _, q := range queued {
			request := q.request
			reqGPU := int64(gpuCountForCapacity(request.Gpu, request.GpuRequest, request.GpuCount))
			if reqGPU == 0 {
				continue
			}
			minFree, _ := gpuShare.MinFreeForGuaranteedFit(totalGPU, uint32(reqGPU))
			minNeeded := max(reqGPU, int64(minFree))
			var depNeedGPU, consumeVictimGPU int64
			if remIdleGPU >= minNeeded {
				remIdleGPU -= reqGPU
			} else {
				// Deduct only idle GPU actually consumed (matching Lua commit);
				// never credit not-yet-freed victim surplus back into remIdleGPU.
				// Attach every victim needed to reach minNeeded, while keeping
				// unconsumed victim surplus gated behind remaining[i][2] so any
				// subsequent request in the batch using it also waits for drain.
				depNeedGPU = minNeeded - remIdleGPU
				consumeVictimGPU = max(reqGPU-remIdleGPU, 0)
				remIdleGPU -= min(remIdleGPU, reqGPU)
			}
			if !request.MayEvict() {
				continue
			}
			if multiGPUShared && len(priorGPUVictims) > 0 {
				// On shared multi-GPU workers, a later evicting GPU request in
				// the same batch must not unblock ahead of earlier GPU victims
				// still draining, or it can fragment GPUs needed by earlier requests.
				for _, vi := range priorGPUVictims {
					attachVictim(request.ContainerId, vi)
				}
			}
			for i := range victims {
				if depNeedGPU <= 0 && consumeVictimGPU <= 0 {
					break
				}
				if remaining[i][2] <= 0 {
					continue
				}
				if depNeedGPU > 0 {
					depNeedGPU -= min(depNeedGPU, remaining[i][2])
				}
				if consumeVictimGPU > 0 {
					take := min(consumeVictimGPU, remaining[i][2])
					remaining[i][2] -= take
					consumeVictimGPU -= take
				}
				if multiGPUShared && !priorGPUVictimSet[i] {
					priorGPUVictimSet[i] = true
					priorGPUVictims = append(priorGPUVictims, i)
				}
				attachVictim(request.ContainerId, i)
			}
		}
	}
	return deps, drains
}
