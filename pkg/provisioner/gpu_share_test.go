package provisioner

import (
	"testing"

	"github.com/beam-cloud/beta9/pkg/providers"
	"github.com/beam-cloud/beta9/pkg/scheduler"
	"github.com/beam-cloud/beta9/pkg/types"
	"github.com/stretchr/testify/require"
)

func TestSolveWithGPUShareMultiplierPacksOntoSingleGPUOffer(t *testing.T) {
	oneGPU := &candidate{
		Offer: providers.Offer{
			ID:               "l4-1x",
			CPUMillicores:    16000,
			MemoryMB:         65536,
			GPUCount:         1,
			HourlyCostMicros: 800_000,
		},
	}
	fourGPU := &candidate{
		Offer: providers.Offer{
			ID:               "l4-4x",
			CPUMillicores:    64000,
			MemoryMB:         262144,
			GPUCount:         4,
			HourlyCostMicros: 3_000_000,
		},
	}

	// Four 1-share needs on a 4x shared GPU pool fit onto a single 1-GPU machine ($0.80/hr),
	// NOT a 4-GPU machine ($3.00/hr).
	need := scheduler.MachineNeed{CPU: 2000, Memory: 4096, GPUCount: 1, GPUShares: 1}
	needs := []scheduler.MachineNeed{need, need, need, need}

	plan := solveWithSharing(needs, []*candidate{oneGPU, fourGPU}, headroom{machines: 10, gpus: 16, hourlyMicros: 100_000_000}, types.GPUShareMultiplier(4))
	require.Len(t, plan, 1)
	require.Equal(t, "l4-1x", plan[0].ID)

	// Five 1-share needs exceed 1 physical GPU's 4 shares and must buy two 1-GPU machines ($1.60/hr < $3.00/hr).
	plan5 := solveWithSharing(append(needs, need), []*candidate{oneGPU, fourGPU}, headroom{machines: 10, gpus: 16, hourlyMicros: 100_000_000}, types.GPUShareMultiplier(4))
	require.Len(t, plan5, 2)
	require.Equal(t, "l4-1x", plan5[0].ID)
	require.Equal(t, "l4-1x", plan5[1].ID)
}

func TestSolveWithGPUShareMultiplierRespectsMultiGPUFragmentation(t *testing.T) {
	twoGPU := &candidate{
		Offer: providers.Offer{
			ID:               "l4-2x",
			CPUMillicores:    32000,
			MemoryMB:         131072,
			GPUCount:         2,
			HourlyCostMicros: 1_500_000,
		},
	}

	// On a 2-GPU 4x offer (8 shares total), {3, 3, 2} cannot fit on ONE 2-GPU machine
	// because two 3-share workloads leave 1 share on GPU 0 and 1 share on GPU 1.
	need3 := scheduler.MachineNeed{CPU: 2000, Memory: 4096, GPUCount: 1, GPUShares: 3}
	need2 := scheduler.MachineNeed{CPU: 2000, Memory: 4096, GPUCount: 1, GPUShares: 2}
	plan := solveWithSharing([]scheduler.MachineNeed{need3, need3, need2}, []*candidate{twoGPU}, headroom{machines: 10, gpus: 16, hourlyMicros: 100_000_000}, types.GPUShareMultiplier(4))
	require.Len(t, plan, 2, "{3,3,2} must buy two 2-GPU machines rather than under-buying one")
}
