package worker

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"testing"

	common "github.com/beam-cloud/beta9/pkg/common"
	"github.com/beam-cloud/beta9/pkg/types"
	"github.com/opencontainers/runtime-spec/specs-go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gvisor.dev/gvisor/pkg/sync"
)

type sharedTestGPUInfoClient struct {
	GPUInfoClientForTest
	totalMemBytes map[int]int64
}

func (c *sharedTestGPUInfoClient) GetGPUMemoryUsage(gpuId int) (GPUMemoryUsageStats, error) {
	if c.totalMemBytes != nil {
		return GPUMemoryUsageStats{TotalCapacity: c.totalMemBytes[gpuId]}, nil
	}
	return GPUMemoryUsageStats{}, nil
}

func newSharedNvidiaManagerForTest(t *testing.T, gpuCount int, multiplier types.GPUShareMultiplier, totalMemBytes map[int]int64) (*ContainerNvidiaManager, string) {
	t.Helper()
	tmpDir := t.TempDir()
	fakeLib := filepath.Join(tmpDir, "libbeta9_vgpu.so")
	require.NoError(t, os.WriteFile(fakeLib, []byte("fake-so"), 0755))
	stateDir := filepath.Join(tmpDir, "state")

	mgr := &ContainerNvidiaManager{
		gpuAllocationMap:       common.NewSafeMap[[]int](),
		gpuSharesMap:           common.NewSafeMap[map[int]uint32](),
		gpuCount:               uint32(gpuCount),
		gpuShareMultiplier:     multiplier,
		vgpuLibraryPath:        fakeLib,
		vgpuStateDir:           stateDir,
		gpuTotalMemCache:       make(map[int]int64),
		mu:                     sync.Mutex{},
		statFunc:               mockStat,
		infoClient:             &sharedTestGPUInfoClient{GPUInfoClientForTest: GPUInfoClientForTest{GpuCount: gpuCount}, totalMemBytes: totalMemBytes},
		resolvedVisibleDevices: "all",
	}
	return mgr, stateDir
}

func TestSharedGPUAllocationSingleGPU(t *testing.T) {
	mgr, _ := newSharedNvidiaManagerForTest(t, 1, 4, map[int]int64{0: 8188 * 1024 * 1024})

	for i := 0; i < 4; i++ {
		cid := "ctr-" + string(rune('a'+i))
		devs, err := mgr.AssignGPUDevices(context.Background(), &types.ContainerRequest{ContainerId: cid, GpuCount: 1})
		require.NoError(t, err, "container %s should receive 1/4 share", cid)
		assert.Equal(t, []int{0}, devs)
		assert.Equal(t, map[int]uint32{0: 1}, mgr.GetContainerGPUShares(cid))
	}

	// 5th container must be rejected while all 4 shares are held.
	_, err := mgr.AssignGPUDevices(context.Background(), &types.ContainerRequest{ContainerId: "ctr-e", GpuCount: 1})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "share_multiplier=4")

	// Free one container -> 5th container now fits.
	mgr.UnassignGPUDevices(context.Background(), "ctr-b")
	devs, err := mgr.AssignGPUDevices(context.Background(), &types.ContainerRequest{ContainerId: "ctr-e", GpuCount: 1})
	require.NoError(t, err)
	assert.Equal(t, []int{0}, devs)
}

func TestSharedGPUAllocationMultiShareContainerDeduplicatesDevice(t *testing.T) {
	mgr, _ := newSharedNvidiaManagerForTest(t, 1, 4, map[int]int64{0: 8188 * 1024 * 1024})

	devsA, err := mgr.AssignGPUDevices(context.Background(), &types.ContainerRequest{ContainerId: "ctr-a", GpuCount: 2})
	require.NoError(t, err)
	assert.Equal(t, []int{0}, devsA)
	assert.Equal(t, map[int]uint32{0: 2}, mgr.GetContainerGPUShares("ctr-a"))
	assert.Equal(t, []string{"nvidia.com/gpu=0"}, mgr.CDIDevices(devsA))

	devsB, err := mgr.AssignGPUDevices(context.Background(), &types.ContainerRequest{ContainerId: "ctr-b", GpuCount: 2})
	require.NoError(t, err)
	assert.Equal(t, []int{0}, devsB)
	assert.Equal(t, map[int]uint32{0: 2}, mgr.GetContainerGPUShares("ctr-b"))

	_, err = mgr.AssignGPUDevices(context.Background(), &types.ContainerRequest{ContainerId: "ctr-c", GpuCount: 1})
	require.Error(t, err)
}

func TestSharedGPUAllocationSpreadsAcrossMultipleGPUs(t *testing.T) {
	mgr, _ := newSharedNvidiaManagerForTest(t, 2, 4, nil)

	assigned := make([]int, 0, 4)
	for i := 0; i < 4; i++ {
		devs, err := mgr.AssignGPUDevices(context.Background(), &types.ContainerRequest{ContainerId: "ctr-" + string(rune('0'+i)), GpuCount: 1})
		require.NoError(t, err)
		require.Len(t, devs, 1)
		assigned = append(assigned, devs[0])
	}
	assert.Equal(t, []int{0, 1, 0, 1}, assigned)
}

func TestConfigureSharedGPUContainerInjectsShimAndQuotas(t *testing.T) {
	// Simulated AWS g6f.large fractional L4 (3072 MiB VRAM) split into 2 shares (1536 MiB each).
	const g6fLargeMemBytes int64 = 3072 * 1024 * 1024
	mgr, stateDir := newSharedNvidiaManagerForTest(t, 1, 2, map[int]int64{0: g6fLargeMemBytes})

	_, err := mgr.AssignGPUDevices(context.Background(), &types.ContainerRequest{ContainerId: "ctr-g6f", GpuCount: 1})
	require.NoError(t, err)

	spec := &specs.Spec{Process: &specs.Process{Env: []string{"EXISTING=1"}}}
	require.NoError(t, mgr.ConfigureSharedGPUContainer("ctr-g6f", spec))

	assert.Contains(t, spec.Process.Env, "LD_PRELOAD=/usr/local/lib/libbeta9_vgpu.so")
	assert.Contains(t, spec.Process.Env, "BETA9_VGPU_ENABLED=1")
	assert.Contains(t, spec.Process.Env, "BETA9_VGPU_MEMORY_LIMIT_BYTES=1610612736") // 1536 MiB
	assert.Contains(t, spec.Process.Env, "BETA9_VGPU_SHARE_NUMERATOR=1")
	assert.Contains(t, spec.Process.Env, "BETA9_VGPU_SHARE_DENOMINATOR=2")
	assert.Contains(t, spec.Process.Env, "BETA9_VGPU_SM_LIMIT_PERCENT=100")
	assert.Contains(t, spec.Process.Env, "BETA9_VGPU_STATE_PATH=/run/beta9-vgpu/state.bin")

	hasLibMount := slices.ContainsFunc(spec.Mounts, func(m specs.Mount) bool {
		return m.Destination == containerVGPULibraryPath && slices.Contains(m.Options, "ro")
	})
	hasStateMount := slices.ContainsFunc(spec.Mounts, func(m specs.Mount) bool {
		return m.Destination == containerVGPUStateMountPath && slices.Contains(m.Options, "rw")
	})
	hasVulkanLayerMount := slices.ContainsFunc(spec.Mounts, func(m specs.Mount) bool {
		return m.Destination == containerVGPUVulkanLayerPath && slices.Contains(m.Options, "ro")
	})
	assert.True(t, hasLibMount, "expected read-only vGPU library bind mount")
	assert.True(t, hasStateMount, "expected read-write vGPU state bind mount")
	assert.True(t, hasVulkanLayerMount, "expected read-only Vulkan implicit layer manifest bind mount")

	containerStateDir := filepath.Join(stateDir, "ctr-g6f")
	_, statErr := os.Stat(containerStateDir)
	require.NoError(t, statErr)

	// Unassign must remove the per-container shared state dir.
	mgr.UnassignGPUDevices(context.Background(), "ctr-g6f")
	_, statErr = os.Stat(containerStateDir)
	assert.True(t, os.IsNotExist(statErr))
}

func TestConfigureSharedGPUContainerFallsBackToRatioWhenTotalMemUnknown(t *testing.T) {
	// e.g. MIG parent where nvidia-smi memory.total is [N/A] -> TotalCapacity=0.
	// libbeta9_vgpu.so then computes limit dynamically from cuDeviceTotalMem_v2 * num / den.
	mgr, _ := newSharedNvidiaManagerForTest(t, 1, 4, map[int]int64{0: 0})

	_, err := mgr.AssignGPUDevices(context.Background(), &types.ContainerRequest{ContainerId: "ctr-mig", GpuCount: 2})
	require.NoError(t, err)

	spec := &specs.Spec{Process: &specs.Process{Env: []string{"LD_PRELOAD=/usr/local/lib/volume_cache.so"}}}
	require.NoError(t, mgr.ConfigureSharedGPUContainer("ctr-mig", spec))

	assert.Contains(t, spec.Process.Env, "LD_PRELOAD=/usr/local/lib/volume_cache.so:/usr/local/lib/libbeta9_vgpu.so")
	assert.Contains(t, spec.Process.Env, "BETA9_VGPU_MEMORY_LIMIT_BYTES=0")
	assert.Contains(t, spec.Process.Env, "BETA9_VGPU_SHARE_NUMERATOR=2")
	assert.Contains(t, spec.Process.Env, "BETA9_VGPU_SHARE_DENOMINATOR=4")
	assert.Contains(t, spec.Process.Env, "BETA9_VGPU_SM_LIMIT_PERCENT=100")
}

func TestConfigureSharedGPUContainerAppliesComputeLimitWhenOptedIn(t *testing.T) {
	const totalMemBytes int64 = 8192 * 1024 * 1024
	mgr, _ := newSharedNvidiaManagerForTest(t, 1, 4, map[int]int64{0: totalMemBytes})
	mgr.gpuShareComputeLimit = true

	_, err := mgr.AssignGPUDevices(context.Background(), &types.ContainerRequest{ContainerId: "ctr-1q", GpuCount: 1})
	require.NoError(t, err)
	_, err = mgr.AssignGPUDevices(context.Background(), &types.ContainerRequest{ContainerId: "ctr-2q", GpuCount: 2})
	require.NoError(t, err)

	spec1 := &specs.Spec{Process: &specs.Process{Env: []string{}}}
	require.NoError(t, mgr.ConfigureSharedGPUContainer("ctr-1q", spec1))
	assert.Contains(t, spec1.Process.Env, "BETA9_VGPU_MEMORY_LIMIT_BYTES=2147483648")
	assert.Contains(t, spec1.Process.Env, "BETA9_VGPU_SM_LIMIT_PERCENT=25")

	spec2 := &specs.Spec{Process: &specs.Process{Env: []string{}}}
	require.NoError(t, mgr.ConfigureSharedGPUContainer("ctr-2q", spec2))
	assert.Contains(t, spec2.Process.Env, "BETA9_VGPU_MEMORY_LIMIT_BYTES=4294967296")
	assert.Contains(t, spec2.Process.Env, "BETA9_VGPU_SM_LIMIT_PERCENT=50")
}

func TestResolveWorkerGPUShareComputeLimit(t *testing.T) {
	got, err := resolveWorkerGPUShareComputeLimit(types.WorkerPoolConfig{})
	require.NoError(t, err)
	assert.False(t, got)

	got, err = resolveWorkerGPUShareComputeLimit(types.WorkerPoolConfig{GPUShareComputeLimit: true})
	require.NoError(t, err)
	assert.True(t, got)

	t.Setenv(types.WorkerGPUShareComputeLimitEnv, "true")
	got, err = resolveWorkerGPUShareComputeLimit(types.WorkerPoolConfig{GPUShareComputeLimit: false})
	require.NoError(t, err)
	assert.True(t, got)

	t.Setenv(types.WorkerGPUShareComputeLimitEnv, "false")
	got, err = resolveWorkerGPUShareComputeLimit(types.WorkerPoolConfig{GPUShareComputeLimit: true})
	require.NoError(t, err)
	assert.False(t, got)

	t.Setenv(types.WorkerGPUShareComputeLimitEnv, "not-a-bool")
	_, err = resolveWorkerGPUShareComputeLimit(types.WorkerPoolConfig{})
	require.Error(t, err)
}

func TestAWSFractionalVGPURecoveryNotSupportedAndMIGResolution(t *testing.T) {
	cleanup := withMockDevices("0x0000, 00000000:00:1E.0, 0, GPU-aws-g6f-l4-3q", true)
	defer cleanup()

	// AWS g6f NVIDIA vGPU / GRID guest drivers can report "[Not Supported]" for gpu_recovery_action.
	for _, action := range []string{"[Not Supported]", "Not Supported"} {
		queryGPUHealth = func(ids string) ([]byte, error) {
			return []byte("GPU-aws-g6f-l4-3q, " + action), nil
		}
		client := &NvidiaInfoClient{visibleDevices: "GPU-aws-g6f-l4-3q"}
		devs, err := client.AvailableGPUDevices()
		require.NoError(t, err, action)
		assert.Equal(t, []int{0}, devs)
	}

	// MIG slice visibility & CDI / env resolution (e.g. AWS p4d/p5 MIG slices).
	origQueryMIG := queryMIGDevices
	defer func() { queryMIGDevices = origQueryMIG }()
	queryMIGDevices = func() ([]byte, error) {
		return []byte(strings.Join([]string{
			"GPU 0: NVIDIA A100-SXM4-40GB (UUID: GPU-aws-g6f-l4-3q)",
			"  MIG 1g.5gb      Device  0: (UUID: MIG-1111-aaaa)",
			"  MIG 1g.5gb      Device  1: (UUID: MIG-2222-bbbb)",
		}, "\n")), nil
	}
	queryGPUHealth = func(string) ([]byte, error) { return []byte("GPU-aws-g6f-l4-3q, None"), nil }

	migClient := &NvidiaInfoClient{visibleDevices: "MIG-2222-bbbb"}
	devs, err := migClient.AvailableGPUDevices()
	require.NoError(t, err)
	assert.Equal(t, []int{0}, devs)

	mgr := &ContainerNvidiaManager{
		gpuAllocationMap:       common.NewSafeMap[[]int](),
		gpuSharesMap:           common.NewSafeMap[map[int]uint32](),
		gpuCount:               1,
		gpuShareMultiplier:     2,
		statFunc:               syscall.Stat,
		infoClient:             migClient,
		resolvedVisibleDevices: "MIG-2222-bbbb",
	}
	assert.Equal(t, []string{"nvidia.com/gpu=0:1"}, mgr.CDIDevices([]int{0}))
	env := mgr.InjectAssignedEnvVars([]string{}, []int{0})
	assert.Contains(t, env, "NVIDIA_VISIBLE_DEVICES=MIG-2222-bbbb")
	assert.Contains(t, env, "WORKER_GPU_DEVICES=MIG-2222-bbbb")
	assert.True(t, isNvidiaKubeletResource("nvidia.com/gpu"))
	assert.True(t, isNvidiaKubeletResource("nvidia.com/mig-1g.5gb"))
	assert.False(t, isNvidiaKubeletResource("amd.com/gpu"))
}
