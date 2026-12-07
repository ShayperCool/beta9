package worker

import (
	"context"
	"encoding/binary"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"testing"
	"time"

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
	memErr        error
}

func (c *sharedTestGPUInfoClient) GetGPUMemoryUsage(gpuId int) (GPUMemoryUsageStats, error) {
	if c.memErr != nil {
		return GPUMemoryUsageStats{}, c.memErr
	}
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

func TestSharedGPUAllocationPacksBestFitAcrossMultipleGPUs(t *testing.T) {
	mgr, _ := newSharedNvidiaManagerForTest(t, 2, 4, nil)

	// Sub-GPU requests pack best-fit onto GPU 0 first so GPU 1 stays completely free
	// for a subsequent full-GPU (4-share) container.
	assigned := make([]int, 0, 4)
	for i := 0; i < 4; i++ {
		devs, err := mgr.AssignGPUDevices(context.Background(), &types.ContainerRequest{ContainerId: "ctr-" + string(rune('0'+i)), GpuCount: 1})
		require.NoError(t, err)
		require.Len(t, devs, 1)
		assigned = append(assigned, devs[0])
	}
	assert.Equal(t, []int{0, 0, 0, 0}, assigned)

	// GPU 1 is still completely empty -> a full-GPU (4-share) container fits immediately.
	devsFull, err := mgr.AssignGPUDevices(context.Background(), &types.ContainerRequest{ContainerId: "ctr-full-gpu1", GpuCount: 4})
	require.NoError(t, err)
	assert.Equal(t, []int{1}, devsFull)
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

func TestSharedGPUMultiGPUPackingAndExclusiveSkip(t *testing.T) {
	const gpuMem int64 = 24 * 1024 * 1024 * 1024
	mgr, _ := newSharedNvidiaManagerForTest(t, 2, 4, map[int]int64{0: gpuMem, 1: gpuMem})

	// Sub-GPU 2-share request must stay on ONE physical GPU (never split 1+1 across GPUs).
	devsA, err := mgr.AssignGPUDevices(context.Background(), &types.ContainerRequest{ContainerId: "ctr-a", GpuCount: 2})
	require.NoError(t, err)
	assert.Equal(t, []int{0}, devsA)
	assert.Equal(t, map[int]uint32{0: 2}, mgr.GetContainerGPUShares("ctr-a"))

	// Next 3-share request must pack contiguously onto GPU 1 (not split 1 on GPU0 + 2 on GPU1).
	devsB, err := mgr.AssignGPUDevices(context.Background(), &types.ContainerRequest{ContainerId: "ctr-b", GpuCount: 3})
	require.NoError(t, err)
	assert.Equal(t, []int{1}, devsB)
	assert.Equal(t, map[int]uint32{1: 3}, mgr.GetContainerGPUShares("ctr-b"))

	// Duplicate AssignGPUDevices for same containerId must not self-count prior shares.
	devsB2, err := mgr.AssignGPUDevices(context.Background(), &types.ContainerRequest{ContainerId: "ctr-b", GpuCount: 3})
	require.NoError(t, err)
	assert.Equal(t, []int{1}, devsB2)

	// Non-multiple multi-GPU request (5 shares on 4x pool) must be rejected.
	mgr.UnassignGPUDevices(context.Background(), "ctr-a")
	mgr.UnassignGPUDevices(context.Background(), "ctr-b")
	_, err = mgr.AssignGPUDevices(context.Background(), &types.ContainerRequest{ContainerId: "ctr-5", GpuCount: 5})
	require.Error(t, err)

	// Whole multi-GPU request (8 shares = 2 full physical GPUs) gets both GPUs exclusively
	// and skips vGPU VRAM capping so both GPUs see full 24 GiB VRAM.
	devsFull, err := mgr.AssignGPUDevices(context.Background(), &types.ContainerRequest{ContainerId: "ctr-full", GpuCount: 8})
	require.NoError(t, err)
	assert.Equal(t, []int{0, 1}, devsFull)
	specFull := &specs.Spec{Process: &specs.Process{Env: []string{}}}
	require.NoError(t, mgr.ConfigureSharedGPUContainer("ctr-full", specFull))
	assert.Empty(t, specFull.Mounts, "exclusive whole-GPU container must not inject vGPU shim")
	assert.Empty(t, specFull.Process.Env)
}

func TestConfigureSharedGPUContainerHardeningFailClosedAndTelemetry(t *testing.T) {
	const gpuMem int64 = 8192 * 1024 * 1024
	mgr, stateDir := newSharedNvidiaManagerForTest(t, 1, 4, map[int]int64{0: gpuMem})

	_, err := mgr.AssignGPUDevices(context.Background(), &types.ContainerRequest{ContainerId: "ctr-hard", GpuCount: 1})
	require.NoError(t, err)

	// Duplicate LD_PRELOAD entries (with space separator) + Vulkan layer disable/override vars.
	origEnv := []string{
		"LD_PRELOAD=/usr/local/lib/a.so /usr/local/lib/b.so",
		"DISABLE_LAYER_BETA9_VGPU_1=1",
		"VK_LOADER_LAYERS_DISABLE=~implicit~",
		"VK_IMPLICIT_LAYER_PATH=/tmp/evil",
		"LD_PRELOAD=/usr/local/lib/c.so",
	}
	origEnvCopy := slices.Clone(origEnv)
	spec := &specs.Spec{Process: &specs.Process{Env: origEnv}}
	require.NoError(t, mgr.ConfigureSharedGPUContainer("ctr-hard", spec))
	// Caller's original backing slice must not be mutated in-place by removeEnvVar.
	assert.Equal(t, origEnvCopy, origEnv)

	// Exactly one collapsed LD_PRELOAD containing libbeta9_vgpu.so, and no Vulkan layer bypass env vars.
	ldPreloadCount := 0
	for _, e := range spec.Process.Env {
		assert.False(t, strings.HasPrefix(e, "DISABLE_LAYER_BETA9_VGPU_1="))
		assert.False(t, strings.HasPrefix(e, "VK_LOADER_LAYERS_DISABLE="))
		assert.False(t, strings.HasPrefix(e, "VK_IMPLICIT_LAYER_PATH="))
		if strings.HasPrefix(e, "LD_PRELOAD=") {
			ldPreloadCount++
			assert.Equal(t, "LD_PRELOAD=/usr/local/lib/a.so:/usr/local/lib/b.so:/usr/local/lib/c.so:/usr/local/lib/libbeta9_vgpu.so", e)
		}
	}
	assert.Equal(t, 1, ldPreloadCount)

	// Generated Vulkan layer manifest must NOT live inside the container's rw state dir
	// and must include disable_environment so the Khronos Vulkan loader loads it.
	containerStateDir := filepath.Join(stateDir, "ctr-hard")
	for _, m := range spec.Mounts {
		if m.Destination == containerVGPUVulkanLayerPath {
			assert.False(t, strings.HasPrefix(m.Source, containerStateDir+string(filepath.Separator)),
				"vulkan layer manifest must not be writable via container state mount")
			raw, readErr := os.ReadFile(m.Source)
			require.NoError(t, readErr)
			assert.Contains(t, string(raw), `"disable_environment"`)
			assert.Contains(t, string(raw), `"DISABLE_LAYER_BETA9_VGPU_1"`)
		}
	}

	// Fail closed when user mounts conflict with or shadow vGPU mount paths.
	for _, conflictingDest := range []string{
		containerVGPULibraryPath,
		"/usr/local/lib",
		containerVGPUVulkanLayerPath,
		containerVGPUStateMountPath,
		filepath.Join(containerVGPUStateMountPath, "state.bin"),
	} {
		conflictSpec := &specs.Spec{
			Process: &specs.Process{Env: []string{}},
			Mounts:  []specs.Mount{{Destination: conflictingDest, Source: "/tmp/shadow", Type: "bind"}},
		}
		err = mgr.ConfigureSharedGPUContainer("ctr-hard", conflictSpec)
		require.Error(t, err, "expected mount conflict rejection for %s", conflictingDest)
		assert.Contains(t, err.Error(), "conflicts with protected shared-GPU isolation path")
	}

	// Telemetry reads used_bytes from state.bin fixed header offset 8 and reports quota total.
	var hdr [16]byte
	binary.LittleEndian.PutUint32(hdr[0:4], vgpuStateHeaderMagic)
	binary.LittleEndian.PutUint32(hdr[4:8], vgpuStateHeaderVersion)
	binary.LittleEndian.PutUint64(hdr[8:16], 512*1024*1024)
	require.NoError(t, os.WriteFile(filepath.Join(containerStateDir, "state.bin"), hdr[:], 0666))

	used, total, ok := mgr.GetContainerGPUMemoryStats("ctr-hard")
	require.True(t, ok)
	assert.Equal(t, uint64(512*1024*1024), used)
	assert.Equal(t, uint64(2048*1024*1024), total)

	// readStateUsedBytes must reject symlinks and FIFOs without following or hanging.
	statePath := filepath.Join(containerStateDir, "state.bin")
	realTarget := filepath.Join(t.TempDir(), "host-target.bin")
	require.NoError(t, os.WriteFile(realTarget, hdr[:], 0644))
	require.NoError(t, os.Remove(statePath))
	require.NoError(t, os.Symlink(realTarget, statePath))
	assert.Equal(t, uint64(0), mgr.readStateUsedBytes("ctr-hard"), "symlink state.bin must not be followed")

	require.NoError(t, os.Remove(statePath))
	require.NoError(t, syscall.Mkfifo(statePath, 0600))
	assert.Equal(t, uint64(0), mgr.readStateUsedBytes("ctr-hard"), "FIFO state.bin must not block or return data")

	// After UnassignGPUDevices, GetContainerGPUMemoryStats must still return ok=true
	// so trailing ProcessMonitor ticks never fall back to host-wide nvidia-smi.
	mgr.UnassignGPUDevices(context.Background(), "ctr-hard")
	usedAfter, totalAfter, okAfter := mgr.GetContainerGPUMemoryStats("ctr-hard")
	assert.True(t, okAfter)
	assert.Equal(t, uint64(0), usedAfter)
	assert.Equal(t, uint64(0), totalAfter)

	// Re-assign for remaining assertions below.
	_, err = mgr.AssignGPUDevices(context.Background(), &types.ContainerRequest{ContainerId: "ctr-hard", GpuCount: 1})
	require.NoError(t, err)

	// Transient GetGPUMemoryUsage error must NOT permanently negative-cache 0 bytes.
	mgrTransient, _ := newSharedNvidiaManagerForTest(t, 1, 4, map[int]int64{0: gpuMem})
	infoClient := mgrTransient.infoClient.(*sharedTestGPUInfoClient)
	infoClient.memErr = errors.New("transient nvidia-smi timeout")
	assert.Equal(t, int64(0), mgrTransient.deviceTotalMemoryBytes(0))
	infoClient.memErr = nil
	assert.Equal(t, gpuMem, mgrTransient.deviceTotalMemoryBytes(0))

	// Fail closed if vGPU library is missing.
	mgr.vgpuLibraryPath = filepath.Join(t.TempDir(), "does-not-exist.so")
	err = mgr.ConfigureSharedGPUContainer("ctr-hard", &specs.Spec{Process: &specs.Process{Env: []string{}}})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "requires vGPU library")
}

func TestMultipleMIGSlicesOnSameParentIsolated(t *testing.T) {
	cleanup := withMockDevices("0x0000, 00000000:00:1E.0, 0, GPU-a100-parent", true)
	defer cleanup()

	origQueryMIG := queryMIGDevices
	defer func() { queryMIGDevices = origQueryMIG }()
	queryMIGDevices = func() ([]byte, error) {
		return []byte(strings.Join([]string{
			"GPU 0: NVIDIA A100-SXM4-40GB (UUID: GPU-a100-parent)",
			"  MIG 1g.5gb      Device  0: (UUID: MIG-1111-aaaa)",
			"  MIG 1g.5gb      Device  1: (UUID: MIG-2222-bbbb)",
		}, "\n")), nil
	}
	queryGPUHealth = func(string) ([]byte, error) { return []byte("GPU-a100-parent, None"), nil }

	visible := "MIG-1111-aaaa,MIG-2222-bbbb"
	migClient := &NvidiaInfoClient{visibleDevices: visible}
	mgr := &ContainerNvidiaManager{
		gpuAllocationMap:       common.NewSafeMap[[]int](),
		gpuSharesMap:           common.NewSafeMap[map[int]uint32](),
		gpuCount:               2,
		gpuShareMultiplier:     1,
		statFunc:               syscall.Stat,
		infoClient:             migClient,
		resolvedVisibleDevices: visible,
	}

	devs1, err := mgr.AssignGPUDevices(context.Background(), &types.ContainerRequest{ContainerId: "mig-c1", GpuCount: 1})
	require.NoError(t, err)
	devs2, err := mgr.AssignGPUDevices(context.Background(), &types.ContainerRequest{ContainerId: "mig-c2", GpuCount: 1})
	require.NoError(t, err)
	assert.NotEqual(t, devs1, devs2)

	assert.Equal(t, []string{"nvidia.com/gpu=0:0"}, mgr.CDIDevices(devs1))
	assert.Equal(t, []string{"nvidia.com/gpu=0:1"}, mgr.CDIDevices(devs2))
	assert.Contains(t, mgr.InjectAssignedEnvVars([]string{}, devs1), "NVIDIA_VISIBLE_DEVICES=MIG-1111-aaaa")
	assert.Contains(t, mgr.InjectAssignedEnvVars([]string{}, devs2), "NVIDIA_VISIBLE_DEVICES=MIG-2222-bbbb")

	// MIG telemetry must return ok=true so callers never pass virtual MIG slot indices to nvidia-smi --id.
	used, total, ok := mgr.GetContainerGPUMemoryStats("mig-c1")
	assert.True(t, ok)
	assert.Equal(t, uint64(0), used)
	assert.Equal(t, uint64(0), total)

	// Fail closed when MIG topology resolution fails instead of silently falling back to physical GPU 0.
	queryMIGDevices = func() ([]byte, error) {
		return nil, errors.New("nvidia-smi -L failed")
	}
	failingMgr := &ContainerNvidiaManager{
		gpuAllocationMap:       common.NewSafeMap[[]int](),
		gpuSharesMap:           common.NewSafeMap[map[int]uint32](),
		gpuCount:               2,
		gpuShareMultiplier:     1,
		statFunc:               syscall.Stat,
		infoClient:             migClient,
		resolvedVisibleDevices: visible,
	}
	_, err = failingMgr.AssignGPUDevices(context.Background(), &types.ContainerRequest{ContainerId: "mig-fail", GpuCount: 1})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "query MIG devices")
}

func TestSharedGPUDeliveryOrderPreventsFragmentation(t *testing.T) {
	mgr, _ := newSharedNvidiaManagerForTest(t, 2, 4, nil)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	w := &Worker{
		ctx:                 ctx,
		workerId:            "worker-shared-order",
		workerRepoClient:    &fakeWorkerRepoClient{},
		containerGPUManager: mgr,
		containerInstances:  common.NewSafeMap[*ContainerInstance](),
		containerCancels:    common.NewSafeMap[context.CancelFunc](),
		completedRequests:   make(chan *types.ContainerRequest, 8),
	}

	reqs := []*types.ContainerRequest{
		{ContainerId: "r1-3", DeliveryToken: "d1", Gpu: "L4", GpuCount: 3},
		{ContainerId: "r2-3", DeliveryToken: "d2", Gpu: "L4", GpuCount: 3},
		{ContainerId: "r3-1", DeliveryToken: "d3", Gpu: "L4", GpuCount: 1},
		{ContainerId: "r4-1", DeliveryToken: "d4", Gpu: "L4", GpuCount: 1},
	}
	for _, r := range reqs {
		require.True(t, w.reserveContainerInstance(r))
	}

	// Simulate r3/r4 having cached images (reaching waitForEviction immediately)
	// while r1/r2 are still pulling images. Delivery-ordered GPU reservation must
	// still reserve GPU 0 and GPU 1 for r1 and r2 first so all 4 succeed.
	slowGate := make(chan struct{})
	var wg sync.WaitGroup
	errs := make([]error, len(reqs))
	assigned := make([][]int, len(reqs))
	for i, r := range reqs {
		wg.Add(1)
		go func(idx int, req *types.ContainerRequest) {
			defer wg.Done()
			w.runContainerRequestWithRunner(req, func(runCtx context.Context, cr *types.ContainerRequest, waitForEviction func() error) error {
				if idx < 2 {
					select {
					case <-slowGate:
					case <-runCtx.Done():
						return runCtx.Err()
					}
				}
				if waitForEviction != nil {
					if err := waitForEviction(); err != nil {
						errs[idx] = err
						return err
					}
				}
				devs, err := mgr.AssignGPUDevices(runCtx, cr)
				assigned[idx] = devs
				errs[idx] = err
				return err
			})
		}(i, r)
	}

	time.Sleep(50 * time.Millisecond)
	close(slowGate)
	wg.Wait()

	for i, err := range errs {
		require.NoError(t, err, "request %s failed", reqs[i].ContainerId)
		require.Len(t, assigned[i], 1)
	}
	assert.NotEqual(t, assigned[0][0], assigned[1][0], "r1(3) and r2(3) must occupy distinct GPUs")
	assert.NotEqual(t, assigned[2][0], assigned[3][0], "r3(1) and r4(1) must fill the remaining 1 share on each GPU")

	// Verify idempotent re-invocation returns the exact same reservation.
	devsAgain, err := mgr.AssignGPUDevices(ctx, reqs[0])
	require.NoError(t, err)
	assert.Equal(t, assigned[0], devsAgain)

	// Verify cancelled context does not commit phantom GPU allocations.
	cancelCtx, cancelNow := context.WithCancel(context.Background())
	cancelNow()
	_, err = mgr.AssignGPUDevices(cancelCtx, &types.ContainerRequest{ContainerId: "r-cancelled", Gpu: "L4", GpuCount: 1})
	require.ErrorIs(t, err, context.Canceled)
	assert.Empty(t, mgr.GetContainerGPUDevices("r-cancelled"))
	assert.Nil(t, mgr.GetContainerGPUShares("r-cancelled"))
}
