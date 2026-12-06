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
