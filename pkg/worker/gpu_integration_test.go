package worker

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	common "github.com/beam-cloud/beta9/pkg/common"
	"github.com/beam-cloud/beta9/pkg/types"
	"github.com/opencontainers/runtime-spec/specs-go"
	"gvisor.dev/gvisor/pkg/sync"
)

func TestIntegrationGPUIsolation(t *testing.T) {
	if os.Getenv("GPU_INTEGRATION") != "1" {
		t.Skip("set GPU_INTEGRATION=1 to run on a real GPU node")
	}

	// Step 1: Confirm PID 1 has void (the bug condition)
	pid1Env := "(unknown)"
	data, err := os.ReadFile("/proc/1/environ")
	if err == nil {
		for _, entry := range strings.Split(string(data), "\x00") {
			if strings.HasPrefix(entry, "NVIDIA_VISIBLE_DEVICES=") {
				pid1Env = strings.TrimPrefix(entry, "NVIDIA_VISIBLE_DEVICES=")
				break
			}
		}
	}
	t.Logf("PID 1 NVIDIA_VISIBLE_DEVICES = %q", pid1Env)

	// Step 2: Call the REAL resolveVisibleDevices() — reads from kubelet checkpoint
	resolved := resolveVisibleDevices()
	t.Logf("resolveVisibleDevices() = %q", resolved)

	if resolved == "void" || resolved == "" {
		t.Fatalf("resolveVisibleDevices() returned %q — checkpoint resolution failed", resolved)
	}
	if !strings.HasPrefix(resolved, "GPU-") {
		t.Fatalf("resolveVisibleDevices() returned %q — expected GPU UUID", resolved)
	}

	// Step 3: Create the REAL NvidiaInfoClient with the resolved value
	client := &NvidiaInfoClient{visibleDevices: resolved}

	// Step 4: Call the REAL AvailableGPUDevices()
	devices, err := client.AvailableGPUDevices()
	if err != nil {
		t.Fatalf("AvailableGPUDevices() error: %v", err)
	}
	t.Logf("AvailableGPUDevices() = %v", devices)

	if len(devices) == 0 {
		t.Fatal("AvailableGPUDevices() returned empty — GPU not visible")
	}
	if len(devices) != 1 {
		t.Fatalf("AvailableGPUDevices() returned %d GPUs, expected exactly 1 for per-worker isolation", len(devices))
	}

	// Step 5: Verify the OLD path (void) would have failed
	oldClient := &NvidiaInfoClient{visibleDevices: pid1Env}
	oldDevices, _ := oldClient.AvailableGPUDevices()
	t.Logf("Old path (PID 1 env=%q) -> AvailableGPUDevices() = %v", pid1Env, oldDevices)

	// Step 6: Exercise the REAL ContainerNvidiaManager.AssignGPUDevices
	manager := &ContainerNvidiaManager{
		gpuAllocationMap:       common.NewSafeMap[[]int](),
		gpuCount:               1,
		mu:                     sync.Mutex{},
		infoClient:             client,
		resolvedVisibleDevices: resolved,
	}

	assigned, err := manager.AssignGPUDevices(context.Background(), &types.ContainerRequest{ContainerId: "test-container-1", GpuCount: 1})
	if err != nil {
		t.Fatalf("AssignGPUDevices() failed: %v", err)
	}
	t.Logf("AssignGPUDevices(\"test-container-1\", 1) = %v", assigned)

	if assigned[0] != devices[0] {
		t.Fatalf("Assigned GPU %d doesn't match available GPU %d", assigned[0], devices[0])
	}

	// Step 7: Verify second allocation FAILS (only 1 GPU per worker)
	_, err = manager.AssignGPUDevices(context.Background(), &types.ContainerRequest{ContainerId: "test-container-2", GpuCount: 1})
	if err == nil {
		t.Fatal("Second allocation should fail — only 1 GPU per worker")
	}
	t.Logf("Second allocation correctly failed: %v", err)

	fmt.Printf("\nRESULT: resolved=%s gpu_index=%d old_path_would_fail=%v PASS\n",
		resolved, assigned[0], pid1Env == "void" && len(oldDevices) == 0)
}

func TestIntegrationSharedGPULiveNVIDIA(t *testing.T) {
	if os.Getenv("GPU_INTEGRATION") != "1" {
		t.Skip("set GPU_INTEGRATION=1 to run on a real GPU node")
	}

	vgpuLib := strings.TrimSpace(os.Getenv(types.WorkerVGPULibraryPathEnv))
	if vgpuLib == "" {
		vgpuLib = defaultVGPULibraryPath
	}
	if _, err := os.Stat(vgpuLib); err != nil {
		t.Skipf("vGPU library %s not found; build c/vgpu/libbeta9_vgpu.so and set %s", vgpuLib, types.WorkerVGPULibraryPathEnv)
	}

	client := &NvidiaInfoClient{visibleDevices: "all"}
	devices, err := client.AvailableGPUDevices()
	if err != nil {
		t.Fatalf("AvailableGPUDevices() error: %v", err)
	}
	if len(devices) == 0 {
		t.Fatal("no NVIDIA GPU detected on node")
	}

	stateDir := t.TempDir()
	const shares uint32 = 4
	manager := &ContainerNvidiaManager{
		gpuAllocationMap:       common.NewSafeMap[[]int](),
		gpuSharesMap:           common.NewSafeMap[map[int]uint32](),
		gpuCount:               uint32(len(devices)),
		gpuShareMultiplier:     types.GPUShareMultiplier(shares),
		vgpuLibraryPath:        vgpuLib,
		vgpuStateDir:           stateDir,
		gpuTotalMemCache:       make(map[int]int64),
		mu:                     sync.Mutex{},
		infoClient:             client,
		resolvedVisibleDevices: "all",
	}

	// Allocate all 4 shares on GPU 0 and verify the 5th fails when only 1 GPU is present.
	specsByContainer := make([]*specs.Spec, 0, shares)
	for i := uint32(0); i < shares; i++ {
		cid := fmt.Sprintf("shared-live-%d", i)
		assigned, err := manager.AssignGPUDevices(context.Background(), &types.ContainerRequest{ContainerId: cid, GpuCount: 1})
		if err != nil {
			t.Fatalf("AssignGPUDevices(%s) failed: %v", cid, err)
		}
		spec := &specs.Spec{Process: &specs.Process{Env: os.Environ()}}
		spec.Process.Env = manager.InjectAssignedEnvVars(spec.Process.Env, assigned)
		if err := manager.ConfigureSharedGPUContainer(cid, spec); err != nil {
			t.Fatalf("ConfigureSharedGPUContainer(%s) failed: %v", cid, err)
		}
		specsByContainer = append(specsByContainer, spec)
	}

	if len(devices) == 1 {
		if _, err := manager.AssignGPUDevices(context.Background(), &types.ContainerRequest{ContainerId: "shared-live-overflow", GpuCount: 1}); err == nil {
			t.Fatal("expected 5th allocation on 1 GPU with multiplier=4 to fail")
		}
	}

	// Run real nvidia-smi under the exact vGPU env vars produced by ConfigureSharedGPUContainer
	// (pointing LD_PRELOAD and state path to host paths for direct execution).
	env := append([]string(nil), specsByContainer[0].Process.Env...)
	env = upsertEnvVars(env, []string{
		"LD_PRELOAD=" + vgpuLib,
		types.Beta9VGPUStatePathEnv + "=" + filepath.Join(stateDir, "shared-live-0", "state.bin"),
	})
	cmd := exec.Command("nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits", fmt.Sprintf("--id=%d", devices[0]))
	cmd.Env = env
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("nvidia-smi with vGPU shim failed: %v (%s)", err, string(out))
	}

	hostMem, err := client.GetGPUMemoryUsage(devices[0])
	if err != nil {
		t.Fatalf("GetGPUMemoryUsage failed: %v", err)
	}
	hostMiB := hostMem.TotalCapacity / (1024 * 1024)
	expectedMiB := hostMiB / int64(shares)
	gotMiB := strings.TrimSpace(string(out))
	t.Logf("host VRAM=%d MiB, 1/%d share reported by nvidia-smi=%s MiB (expected ~%d MiB)", hostMiB, shares, gotMiB, expectedMiB)
	if gotMiB != fmt.Sprintf("%d", expectedMiB) {
		t.Fatalf("expected virtualized nvidia-smi total=%d MiB, got %q", expectedMiB, gotMiB)
	}

	for i := uint32(0); i < shares; i++ {
		manager.UnassignGPUDevices(context.Background(), fmt.Sprintf("shared-live-%d", i))
	}
}
