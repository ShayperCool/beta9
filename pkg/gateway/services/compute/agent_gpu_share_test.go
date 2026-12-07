package compute

import (
	"testing"

	model "github.com/beam-cloud/beta9/pkg/compute"
	"github.com/beam-cloud/beta9/pkg/types"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestAgentWorkerSlotKeepsPhysicalGPUCountAndPropagatesMultiplier(t *testing.T) {
	poolCfg := types.WorkerPoolConfig{
		Mode:               types.PoolModeExternal,
		GPUType:            "L4",
		ContainerRuntime:     types.ContainerRuntimeRunc.String(),
		GPUShareMultiplier:   4,
		GPUShareComputeLimit: true,
	}
	agentState := &model.AgentTokenState{
		WorkspaceID:           "ws-1",
		PoolName:              "gpu-shared",
		MachineID:             "mach-1",
		Mode:                  string(types.PoolModeExternal),
		ManagedPoolInstanceID: "mp-1",
		CPUCount:              8,
		CPUMillicores:         8000,
		MemoryMB:              16384,
		GPUs:                  []string{"L4"},
		GPUIDs:                []string{"0"},
		GPUCount:              1,
	}
	// Scheduler registers 4 schedulable GPU shares on the worker, while the
	// machine physically has 1 GPU.
	worker := &types.Worker{
		Id:            model.AgentMachineWorkerID(agentState.MachineID),
		PoolName:      agentState.PoolName,
		MachineId:     agentState.MachineID,
		TotalCpu:      8000,
		TotalMemory:   16384,
		Gpu:           "L4",
		TotalGpuCount: 4,
		FreeGpuCount:  4,
		Runtime:       types.ContainerRuntimeRunc.String(),
	}

	slot := agentWorkerSlotState(types.AppConfig{}, agentState, worker, poolCfg, "tok-id", "tok-hash")
	assert.Equal(t, uint32(1), slot.GPUCount, "slot must keep physical GPU count for docker --gpus")
	require.NotNil(t, slot.PoolConfig)
	assert.Equal(t, types.GPUShareMultiplier(4), slot.PoolConfig.GPUShareMultiplier)
	assert.True(t, slot.PoolConfig.GPUShareComputeLimit)

	protoSlot := agentWorkerSlotToProto(slot, "tok-secret")
	assert.Equal(t, uint32(1), protoSlot.GetGpuCount())
	assert.Equal(t, uint32(4), protoSlot.GetPoolConfig().GetGpuShareMultiplier())
	assert.True(t, protoSlot.GetPoolConfig().GetGpuShareComputeLimit())

	// Normalizing 0 vs 1 multiplier (and compute limit when not sharing) must
	// yield the exact same slot generation so no spurious rollout occurs.
	slotUnset := agentWorkerSlotState(types.AppConfig{}, agentState, worker, types.WorkerPoolConfig{
		Mode: types.PoolModeExternal, GPUType: "L4", ContainerRuntime: types.ContainerRuntimeRunc.String(),
	}, "tok-id", "tok-hash")
	slotOne := agentWorkerSlotState(types.AppConfig{}, agentState, worker, types.WorkerPoolConfig{
		Mode: types.PoolModeExternal, GPUType: "L4", ContainerRuntime: types.ContainerRuntimeRunc.String(),
		GPUShareMultiplier: 1, GPUShareComputeLimit: true,
	}, "tok-id", "tok-hash")
	require.NoError(t, setAgentWorkerSlotGeneration(slotUnset))
	require.NoError(t, setAgentWorkerSlotGeneration(slotOne))
	assert.Equal(t, slotUnset.Generation, slotOne.Generation)

	// When agentState.GPUCount is 0, fallback must convert shared worker.TotalGpuCount to physical GPUs,
	// preferring worker.GpuShareMultiplier over poolConfig.GPUShareMultiplier.
	agentNoCount := *agentState
	agentNoCount.GPUCount = 0
	slotFallback := agentWorkerSlotState(types.AppConfig{}, &agentNoCount, worker, poolCfg, "tok-id", "tok-hash")
	assert.Equal(t, uint32(1), slotFallback.GPUCount)

	workerWithShare := *worker
	workerWithShare.GpuShareMultiplier = 4
	slotWorkerShareFallback := agentWorkerSlotState(types.AppConfig{}, &agentNoCount, &workerWithShare, types.WorkerPoolConfig{
		Mode: types.PoolModeExternal, GPUType: "L4", ContainerRuntime: types.ContainerRuntimeRunc.String(),
	}, "tok-id", "tok-hash")
	assert.Equal(t, uint32(1), slotWorkerShareFallback.GPUCount)
}
