package scheduler

import (
	"context"
	"testing"

	"github.com/beam-cloud/beta9/pkg/compute"
	"github.com/beam-cloud/beta9/pkg/types"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
)

func TestLocalKubernetesWorkerPoolGPUShareMultiplier(t *testing.T) {
	cfg := types.AppConfig{
		ClusterName: "test",
		Worker: types.WorkerConfig{
			Namespace:                  "beta9",
			ImageRegistry:              "ghcr.io/beam-cloud",
			ImageName:                  "beta9-worker",
			ImageTag:                   "latest",
			DefaultWorkerCPURequest:    2000,
			DefaultWorkerMemoryRequest: 4096,
			JobResourcesEnforced:       true,
			Pools: map[string]types.WorkerPoolConfig{
				"gpu-shared": {
					Mode:               types.PoolModeLocal,
					GPUType:            "L4",
					ContainerRuntime:   types.ContainerRuntimeRunc.String(),
					GPUShareMultiplier: 4,
					PoolSizing: types.WorkerPoolJobSpecPoolSizingConfig{
						DefaultWorkerCPU:      "4000m",
						DefaultWorkerMemory:   "16Gi",
						DefaultWorkerGpuCount: "1",
					},
				},
			},
		},
	}

	wpc := &LocalKubernetesWorkerPoolController{
		ctx:              context.Background(),
		name:             "gpu-shared",
		config:           cfg,
		workerPoolConfig: cfg.Worker.Pools["gpu-shared"],
	}

	job, worker := wpc.createWorkerJob("w-1", 4000, 16384, "L4", 1, "tok")

	// Kubernetes pod must still request 1 physical GPU, while the registered worker exposes 4 GPU shares.
	gpuReq := job.Spec.Template.Spec.Containers[0].Resources.Requests[corev1.ResourceName("nvidia.com/gpu")]
	assert.Equal(t, int64(1), gpuReq.Value())
	assert.Equal(t, uint32(4), worker.TotalGpuCount)
	assert.Equal(t, uint32(4), worker.FreeGpuCount)

	var gpuCountEnv, shareMultEnv, computeLimitEnv string
	for _, e := range job.Spec.Template.Spec.Containers[0].Env {
		if e.Name == types.WorkerGPUCountEnv {
			gpuCountEnv = e.Value
		}
		if e.Name == types.WorkerGPUShareMultiplierEnv {
			shareMultEnv = e.Value
		}
		if e.Name == types.WorkerGPUShareComputeLimitEnv {
			computeLimitEnv = e.Value
		}
	}
	assert.Equal(t, "1", gpuCountEnv)
	assert.Equal(t, "4", shareMultEnv)
	assert.Equal(t, "false", computeLimitEnv)

	wpc.workerPoolConfig.GPUShareComputeLimit = true
	jobWithCap, _ := wpc.createWorkerJob("w-2", 4000, 16384, "L4", 1, "tok")
	computeLimitEnv = ""
	for _, e := range jobWithCap.Spec.Template.Spec.Containers[0].Env {
		if e.Name == types.WorkerGPUShareComputeLimitEnv {
			computeLimitEnv = e.Value
		}
	}
	assert.Equal(t, "true", computeLimitEnv)
}

func TestAgentWorkerPoolGPUShareMultiplierCapacityAndShortfall(t *testing.T) {
	wpc := &AgentWorkerPoolController{
		ctx:         context.Background(),
		name:        "gpu-shared",
		workspaceID: "ws-1",
		workerPoolConfig: types.WorkerPoolConfig{
			Mode:               types.PoolModeExternal,
			GPUType:            "L4",
			ContainerRuntime:   types.ContainerRuntimeRunc.String(),
			GPUShareMultiplier: 4,
		},
	}

	machine := &compute.AgentTokenState{
		WorkspaceID:   "ws-1",
		PoolName:      "gpu-shared",
		MachineID:     "mach-g6f-1",
		CPUCount:      8,
		CPUMillicores: 8000,
		MemoryMB:      16384,
		GPUs:          []string{"L4"},
		GPUCount:      1,
	}

	spec := wpc.agentMachineWorker(machine)
	assert.Equal(t, uint32(4), spec.gpuCount)

	// Four 1-share requests waiting for a machine must pack onto ONE booting 1-GPU machine.
	need := wpc.machineNeed(1000, 2048, 1)
	assert.Equal(t, uint32(1), need.GPUCount)
	assert.Equal(t, uint32(1), need.GPUShares)

	booting := wpc.bootingMachineWorker(ProvisionedMachine{
		MachineID: "mach-booting",
		CPU:       8000,
		Memory:    16384,
		GPUCount:  1,
	})
	require.Equal(t, uint32(4), booting.TotalGpuCount)

	waiting := []MachineNeed{need, need, need, need}
	short := wpc.shortfall(waiting, &types.WorkerPoolSizingConfig{}, []*types.Worker{booting})
	assert.Empty(t, short, "4 waiting 1-share requests must fit in 1 booting 4x-shared GPU machine")

	// A 5th request exceeds the 4 shares and must trigger shortfall for a 2nd machine.
	short5 := wpc.shortfall(append(waiting, need), &types.WorkerPoolSizingConfig{}, []*types.Worker{booting})
	require.Len(t, short5, 1)
	assert.Equal(t, uint32(1), short5[0].GPUCount)

	// Mixed 3-share + 1-share MachineNeed.Compare must put 3-share first so
	// first-fit-decreasing packs it into a 3-share hole instead of fragmenting.
	need3 := wpc.machineNeed(1000, 2048, 3)
	assert.Less(t, need3.Compare(need), 0)

	// Buying pool floor shortfall must preserve physical DefaultWorkerGpuCount (not divide by 4).
	floorShort := wpc.shortfall(nil, &types.WorkerPoolSizingConfig{
		MinFreeGpu:            1,
		DefaultWorkerCpu:      8000,
		DefaultWorkerMemory:   16384,
		DefaultWorkerGpuCount: 4,
	}, nil)
	require.Len(t, floorShort, 1)
	assert.Equal(t, uint32(4), floorShort[0].GPUCount)
	assert.Equal(t, uint32(16), floorShort[0].GPUShares)
}

func TestLocalProvisioningPlaceholderMatchesGPUShareMultiplier(t *testing.T) {
	poolCfg := types.WorkerPoolConfig{
		Mode:               types.PoolModeLocal,
		GPUType:            "L4",
		ContainerRuntime:   types.ContainerRuntimeRunc.String(),
		GPUShareMultiplier: 4,
		PoolSizing: types.WorkerPoolJobSpecPoolSizingConfig{
			DefaultWorkerCPU:      "8000m",
			DefaultWorkerMemory:   "16Gi",
			DefaultWorkerGpuCount: "1",
		},
	}
	s := &Scheduler{
		config: types.AppConfig{
			Worker: types.WorkerConfig{
				ImageTag: "latest",
				Pools:    map[string]types.WorkerPoolConfig{"gpu-shared": poolCfg},
			},
		},
	}
	pool := &WorkerPool{
		Name:       "gpu-shared",
		Config:     poolCfg,
		Controller: &LocalWorkerPoolControllerForTest{name: "gpu-shared"},
	}

	req := &types.ContainerRequest{ContainerId: "c1", Cpu: 1000, Memory: 2048, Gpu: "L4", GpuCount: 2}
	size := s.workerSizeFor(pool, req)
	// Requesting 2 shares on a 4x pool needs only 1 physical GPU pod.
	assert.Equal(t, uint32(1), size.gpuCount)

	res := s.newProvisioningReservation(req, pool, size, 1)
	// Placeholder worker exposes 4 schedulable GPU shares.
	assert.Equal(t, uint32(4), res.worker.TotalGpuCount)
	assert.Equal(t, uint32(4), res.worker.FreeGpuCount)
}

func TestSharedGPUPoolRejectsNonMultipleMultiGPURequests(t *testing.T) {
	poolCfg := types.WorkerPoolConfig{
		Mode:               types.PoolModeLocal,
		GPUType:            "L4",
		ContainerRuntime:   types.ContainerRuntimeRunc.String(),
		GPUShareMultiplier: 4,
	}
	s := &Scheduler{
		config: types.AppConfig{
			Worker: types.WorkerConfig{
				Pools: map[string]types.WorkerPoolConfig{"gpu-shared": poolCfg},
			},
		},
	}
	pool := &WorkerPool{
		Name:   "gpu-shared",
		Config: poolCfg,
	}

	// Non-multiple multi-GPU request (5 shares on 4x pool) must be rejected by both
	// poolCanRun (routing/growth) and reserveWorkerCapacity.
	req5 := &types.ContainerRequest{ContainerId: "c5", Cpu: 1000, Memory: 2048, Gpu: "L4", GpuCount: 5}
	assert.False(t, poolCanRun(pool, routeQuery{request: req5}))

	worker := &types.Worker{
		Id:            "w-2gpu",
		PoolName:      "gpu-shared",
		Status:        types.WorkerStatusAvailable,
		Gpu:           "L4",
		TotalCpu:      8000,
		FreeCpu:       8000,
		TotalMemory:   16384,
		FreeMemory:    16384,
		TotalGpuCount: 8,
		FreeGpuCount:  8,
	}
	assert.False(t, s.reserveWorkerCapacity(worker, req5))
	assert.Equal(t, uint32(8), worker.FreeGpuCount, "rejected request must not debit GPU capacity")

	// Sub-GPU (3 shares) and whole multi-GPU (8 shares) are accepted.
	req3 := &types.ContainerRequest{ContainerId: "c3", Cpu: 1000, Memory: 2048, Gpu: "L4", GpuCount: 3}
	assert.True(t, poolCanRun(pool, routeQuery{request: req3}))
	req8 := &types.ContainerRequest{ContainerId: "c8", Cpu: 1000, Memory: 2048, Gpu: "L4", GpuCount: 8}
	assert.True(t, poolCanRun(pool, routeQuery{request: req8}))
	assert.True(t, s.reserveWorkerCapacity(worker, req8))
	assert.Equal(t, uint32(0), worker.FreeGpuCount)

	// Multi-GPU fragmentation guard: on a 2-GPU 4x worker (Total=8) with Free=2
	// (e.g., two 3-share containers split 3/4 + 3/4), a 2-share request is rejected
	// by reserveWorkerCapacity & filterWorkersByGPUShare, while 1-share still fits.
	fragWorker := &types.Worker{
		Id:            "w-2gpu-frag",
		PoolName:      "gpu-shared",
		Status:        types.WorkerStatusAvailable,
		Gpu:           "L4",
		TotalCpu:      8000,
		FreeCpu:       4000,
		TotalMemory:   16384,
		FreeMemory:    8192,
		TotalGpuCount: 8,
		FreeGpuCount:  2,
	}
	req2 := &types.ContainerRequest{ContainerId: "c2", Cpu: 1000, Memory: 2048, Gpu: "L4", GpuCount: 2}
	assert.Empty(t, s.filterWorkersByGPUShare([]*types.Worker{fragWorker}, req2))
	assert.False(t, s.reserveWorkerCapacity(fragWorker, req2))

	req1 := &types.ContainerRequest{ContainerId: "c1", Cpu: 1000, Memory: 2048, Gpu: "L4", GpuCount: 1}
	assert.Len(t, s.filterWorkersByGPUShare([]*types.Worker{fragWorker}, req1), 1)
	assert.True(t, s.reserveWorkerCapacity(fragWorker, req1))
	assert.Equal(t, uint32(1), fragWorker.FreeGpuCount)

	// On a 4-GPU 4x worker (Total=16) with Free=13 (3 used shares possibly across 3 GPUs),
	// an 8-share (2-GPU) request cannot be guaranteed 2 empty physical GPUs and is rejected.
	fourGPUFrag := &types.Worker{
		Id:            "w-4gpu-frag",
		PoolName:      "gpu-shared",
		Status:        types.WorkerStatusAvailable,
		Gpu:           "L4",
		TotalCpu:      16000,
		FreeCpu:       12000,
		TotalMemory:   32768,
		FreeMemory:    24576,
		TotalGpuCount: 16,
		FreeGpuCount:  13,
	}
	assert.Empty(t, s.filterWorkersByGPUShare([]*types.Worker{fourGPUFrag}, req8))
	assert.False(t, s.reserveWorkerCapacity(fourGPUFrag, req8))

	// When a 2-share request relies on evictable shares to satisfy MinFreeForGuaranteedFit(8, 2) == 3
	// (Free=2, Evictable=2), reserveWorkerCapacity must debit EvictableGpuCount without crediting
	// not-yet-freed victim surplus back into FreeGpuCount (so non-evicting requests and a 2nd
	// 2-share request in the same batch are both rejected).
	evictFrag := &types.Worker{
		Id:                "w-2gpu-evict",
		PoolName:          "gpu-shared",
		Status:            types.WorkerStatusAvailable,
		Gpu:               "L4",
		TotalCpu:          16000,
		FreeCpu:           8000,
		TotalMemory:       32768,
		FreeMemory:        16384,
		TotalGpuCount:     8,
		FreeGpuCount:      2,
		EvictableGpuCount: 2,
	}
	assert.True(t, s.reserveWorkerCapacity(evictFrag, req2))
	assert.Equal(t, uint32(0), evictFrag.FreeGpuCount)
	assert.Equal(t, uint32(1), evictFrag.EvictableGpuCount)
	assert.False(t, s.reserveWorkerCapacity(evictFrag, req2))
	nonEvict1 := &types.ContainerRequest{ContainerId: "c1-spot", Cpu: 1000, Memory: 2048, Gpu: "L4", GpuCount: 1, OpportunisticOnly: true}
	assert.False(t, s.reserveWorkerCapacity(evictFrag, nonEvict1))

	// When pool config is lowered from 4x to 1x while an existing 4x worker is still Available,
	// worker.GpuShareMultiplier takes precedence so scheduler filtering & reservation still
	// match repository admission (preventing selection/rejection loops).
	s1x := &Scheduler{
		config: types.AppConfig{
			Worker: types.WorkerConfig{
				Pools: map[string]types.WorkerPoolConfig{"gpu-shared": {Mode: types.PoolModeLocal, GPUType: "L4"}},
			},
		},
	}
	legacy4xWorker := &types.Worker{
		Id:                 "w-legacy-4x",
		PoolName:           "gpu-shared",
		Status:             types.WorkerStatusAvailable,
		Gpu:                "L4",
		TotalCpu:           16000,
		FreeCpu:            8000,
		TotalMemory:        32768,
		FreeMemory:         16384,
		TotalGpuCount:      8,
		FreeGpuCount:       8,
		GpuShareMultiplier: 4,
	}
	assert.Empty(t, s1x.filterWorkersByGPUShare([]*types.Worker{legacy4xWorker}, req5))
	assert.False(t, s1x.reserveWorkerCapacity(legacy4xWorker, req5))

	// MaxGuaranteedFit must return the largest valid request guaranteed to fit.
	m4 := types.GPUShareMultiplier(4)
	assert.Equal(t, uint32(8), m4.MaxGuaranteedFit(8, 8))
	assert.Equal(t, uint32(4), m4.MaxGuaranteedFit(8, 7))
	assert.Equal(t, uint32(3), m4.MaxGuaranteedFit(8, 6))
	assert.Equal(t, uint32(3), m4.MaxGuaranteedFit(8, 5))
	assert.Equal(t, uint32(2), m4.MaxGuaranteedFit(8, 4))
	assert.Equal(t, uint32(2), m4.MaxGuaranteedFit(8, 3))
	assert.Equal(t, uint32(1), m4.MaxGuaranteedFit(8, 2))
	assert.Equal(t, uint32(1), m4.MaxGuaranteedFit(8, 1))
	assert.Equal(t, uint32(0), m4.MaxGuaranteedFit(8, 0))
	assert.Equal(t, uint32(3), m4.MaxGuaranteedFit(4, 3))
	assert.Equal(t, uint32(12), m4.MaxGuaranteedFit(16, 15))
	assert.Equal(t, uint32(8), m4.MaxGuaranteedFit(16, 14))
	assert.Equal(t, uint32(4), m4.MaxGuaranteedFit(16, 13))
	assert.Equal(t, uint32(3), m4.MaxGuaranteedFit(16, 12))

	// A live 1x worker (GpuShareMultiplier == 1) in a pool whose config was just
	// upgraded to 4x must still be evaluated at 1x until rollout restarts it.
	live1xIn4xPool := &types.Worker{
		Id:                 "w-live-1x-in-4x-pool",
		PoolName:           "gpu-shared",
		Status:             types.WorkerStatusAvailable,
		Gpu:                "L4",
		TotalCpu:           32000,
		FreeCpu:            24000,
		TotalMemory:        65536,
		FreeMemory:         49152,
		TotalGpuCount:      8,
		FreeGpuCount:       6,
		GpuShareMultiplier: 1,
	}
	req4 := &types.ContainerRequest{ContainerId: "c4-full", Cpu: 1000, Memory: 2048, Gpu: "L4", GpuCount: 4}
	assert.Len(t, s.filterWorkersByGPUShare([]*types.Worker{live1xIn4xPool}, req4), 1)
	assert.True(t, s.reserveWorkerCapacity(live1xIn4xPool, req4))

	// Verify takeCapacityOf propagates GpuShareMultiplier from the real worker onto
	// the provisioning placeholder (critical for private 4x pools and 1x <-> 4x transitions).
	placeholder := pendingWorker("provisioning-priv-1", 16000, 32768, "L4", 3)
	placeholder.FreeGpuCount = 0 // request 1 (3 shares) already reserved
	realPrivate4x := &types.Worker{
		Id:                 "agent-priv-1",
		WorkspaceId:        "ws-private",
		PoolName:           "private-shared",
		Status:             types.WorkerStatusPending,
		Gpu:                "L4",
		TotalCpu:           16000,
		FreeCpu:            16000,
		TotalMemory:        32768,
		FreeMemory:         32768,
		TotalGpuCount:      8,
		FreeGpuCount:       8,
		GpuShareMultiplier: 4,
	}
	takeCapacityOf(placeholder, realPrivate4x)
	assert.Equal(t, types.GPUShareMultiplier(4), placeholder.GpuShareMultiplier)
	assert.Equal(t, uint32(5), placeholder.FreeGpuCount)
	// On a 2-GPU 4x placeholder with 5 free shares, a 3-share request fits (5>=5 -> leaves 2),
	// and a subsequent 2-share request MUST be rejected by GuaranteedFit (2 < 3).
	assert.True(t, s1x.reserveWorkerCapacity(placeholder, &types.ContainerRequest{ContainerId: "p-r2", Cpu: 1000, Memory: 1024, Gpu: "L4", GpuCount: 3}))
	assert.False(t, s1x.reserveWorkerCapacity(placeholder, &types.ContainerRequest{ContainerId: "p-r3", Cpu: 1000, Memory: 1024, Gpu: "L4", GpuCount: 2}))

	// Conversely, handing off a live 1x 8-GPU worker onto a 4x pool placeholder sets mult=1
	// so 6 free physical GPUs still accept a 4-GPU request.
	placeholder1x := pendingWorker("provisioning-pub-1", 32000, 65536, "L4", 2)
	placeholder1x.GpuShareMultiplier = 4
	placeholder1x.FreeGpuCount = 0
	realLive1x := &types.Worker{
		Id:                 "agent-live-1x",
		PoolName:           "gpu-shared",
		Status:             types.WorkerStatusPending,
		Gpu:                "L4",
		TotalCpu:           32000,
		FreeCpu:            32000,
		TotalMemory:        65536,
		FreeMemory:         65536,
		TotalGpuCount:      8,
		FreeGpuCount:       8,
		GpuShareMultiplier: 1,
	}
	takeCapacityOf(placeholder1x, realLive1x)
	assert.Equal(t, types.GPUShareMultiplier(1), placeholder1x.GpuShareMultiplier)
	assert.Equal(t, uint32(6), placeholder1x.FreeGpuCount)
	assert.True(t, s.reserveWorkerCapacity(placeholder1x, req4))
}
