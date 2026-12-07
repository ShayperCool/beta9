package worker

import (
	"context"
	"encoding/binary"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"syscall"

	"github.com/beam-cloud/beta9/pkg/types"
	"github.com/rs/zerolog/log"
	"sigs.k8s.io/yaml"
	"tags.cncf.io/container-device-interface/pkg/cdi"
	cdispecs "tags.cncf.io/container-device-interface/specs-go"

	common "github.com/beam-cloud/beta9/pkg/common"
	"github.com/opencontainers/runtime-spec/specs-go"
	"gvisor.dev/gvisor/pkg/sync"
)

const (
	nvidiaDeviceKindPrefix          string = "nvidia.com/gpu"
	nvidiaFirstDevice               string = nvidiaDeviceKindPrefix + "=0"
	nvidiaCDIHookBinary             string = "nvidia-cdi-hook"
	nvidiaCDIUpdateLdcacheHook      string = "update-ldcache"
	defaultVGPULibraryPath          string = "/usr/local/lib/libbeta9_vgpu.so"
	containerVGPULibraryPath        string = "/usr/local/lib/libbeta9_vgpu.so"
	defaultVGPUVulkanLayerPath      string = "/etc/vulkan/implicit_layer.d/beta9_vgpu_layer.json"
	containerVGPUVulkanLayerPath    string = "/etc/vulkan/implicit_layer.d/beta9_vgpu_layer.json"
	defaultVGPUStateDir             string = "/tmp/beta9-vgpu"
	vgpuVulkanLayerCacheSubdir      string = ".vulkan-layer"
	containerVGPUStateMountPath     string = "/run/beta9-vgpu"
	containerVGPUStateFilePath      string = "/run/beta9-vgpu/state.bin"
	vgpuStateHeaderMagic            uint32 = 0x42395647 // "B9VG"
	vgpuStateHeaderVersion          uint32 = 3
	vgpuDisableVulkanLayerEnv       string = "DISABLE_LAYER_BETA9_VGPU_1"
	vkLoaderLayersDisableEnv        string = "VK_LOADER_LAYERS_DISABLE"
	vkImplicitLayerPathEnv          string = "VK_IMPLICIT_LAYER_PATH"
)

const beta9VulkanImplicitLayerJSON = `{
    "file_format_version": "1.0.1",
    "layers": [
        {
            "name": "VK_LAYER_BETA9_vgpu",
            "type": "GLOBAL",
            "library_path": "` + containerVGPULibraryPath + `",
            "api_version": "1.4.0",
            "implementation_version": "1",
            "description": "Beta9 virtual GPU VRAM and graphics/compute isolation layer",
            "functions": {
                "vkGetInstanceProcAddr": "beta9_vkGetInstanceProcAddr",
                "vkGetDeviceProcAddr": "beta9_vkGetDeviceProcAddr"
            },
            "enable_environment": {
                "BETA9_VGPU_ENABLED": "1"
            },
            "disable_environment": {
                "DISABLE_LAYER_BETA9_VGPU_1": "1"
            }
        }
    ]
}
`

var (
	defaultContainerCudaVersion string   = "12.4"
	defaultContainerPath        []string = []string{"/usr/local/sbin", "/usr/local/bin", "/usr/sbin", "/usr/bin", "/sbin", "/bin"}
	defaultContainerLibrary     []string = []string{"/usr/lib/x86_64-linux-gnu", "/usr/lib/worker/x86_64-linux-gnu", "/usr/local/nvidia/lib64"}
	// Keep generated CDI specs isolated from provider or host-managed CDI specs.
	nvidiaCDIConfigPaths    []string = []string{"/var/run/beam/cdi/nvidia.yaml", "/var/run/cdi/nvidia.yaml", "/etc/cdi/nvidia.yaml"}
	nvidiaCDIMountDenylist  []string = []string{"/run/nvidia-persistenced/socket", "/var/run/nvidia-persistenced/socket"}
	runNvidiaCTKCDIGenerate          = func(outputPath string) ([]byte, error) {
		return exec.Command("nvidia-ctk", "cdi", "generate", "--output", outputPath).CombinedOutput()
	}
	configureNvidiaCDICache = func(specPath string) error {
		return cdi.Configure(cdi.WithSpecDirs(filepath.Dir(specPath)))
	}
	nvidiaCDIDeviceResolvable = func() bool {
		cache := cdi.GetDefaultCache()
		return cache.GetDevice(nvidiaFirstDevice) != nil ||
			cache.GetDevice(nvidiaDeviceKindPrefix+"=0:0") != nil ||
			cache.GetDevice(nvidiaDeviceKindPrefix+"=all") != nil
	}
)

type GPUManager interface {
	AssignGPUDevices(ctx context.Context, request *types.ContainerRequest) ([]int, error)
	GetContainerGPUDevices(containerId string) []int
	UnassignGPUDevices(ctx context.Context, containerId string)
	CDIDevices(assignedDevices []int) []string
	InjectEnvVars(env []string) []string
	InjectAssignedEnvVars(env []string, assignedDevices []int) []string
	InjectMounts(mounts []specs.Mount) []specs.Mount
}

// SharedGPUConfigurator is implemented by GPUManagers that enforce per-container
// VRAM and compute limits when multiple containers share a physical GPU.
type SharedGPUConfigurator interface {
	ConfigureSharedGPUContainer(containerId string, spec *specs.Spec) error
}

// SharedGPUMemoryStatsProvider reports per-container virtualized VRAM usage and
// quota for shared GPU containers so host telemetry does not double-count or
// leak sibling containers' VRAM usage.
type SharedGPUMemoryStatsProvider interface {
	GetContainerGPUMemoryStats(containerId string) (usedBytes uint64, totalBytes uint64, ok bool)
}

type ContainerNvidiaManager struct {
	gpuAllocationMap       *common.SafeMap[[]int]
	gpuSharesMap           *common.SafeMap[map[int]uint32]
	gpuCount               uint32
	gpuShareMultiplier     types.GPUShareMultiplier
	gpuShareComputeLimit   bool
	vgpuLibraryPath        string
	vgpuVulkanLayerPath    string
	vgpuStateDir           string
	gpuTotalMemCache       map[int]int64
	migSlices              []migDeviceInfo
	migSlicesResolved      bool
	mu                     sync.Mutex
	statFunc               func(path string, stat *syscall.Stat_t) (err error)
	infoClient             GPUInfoClient
	resolvedVisibleDevices string
}

func NewContainerNvidiaManager(gpuCount uint32, runtimeName string) GPUManager {
	return NewContainerNvidiaManagerWithSharing(gpuCount, runtimeName, 1, false)
}

func NewContainerNvidiaManagerWithSharing(gpuCount uint32, runtimeName string, shareMultiplier types.GPUShareMultiplier, computeLimit bool) GPUManager {
	if gpuCount > 0 {
		// gVisor skips linker-cache scans that defeat lazy image reads, and
		// agent-hosted machines lack nvidia-persistenced. runc keeps the stock spec.
		sanitizeForGvisor := runtimeName == types.ContainerRuntimeGvisor.String()
		if err := ensureNvidiaCDIConfig(sanitizeForGvisor); err != nil {
			log.Fatal().Msgf("failed to generate cdi config: %v", err)
		}
	}

	visibleDevices := resolveVisibleDevices()
	vgpuLibPath := strings.TrimSpace(os.Getenv(types.WorkerVGPULibraryPathEnv))
	if vgpuLibPath == "" {
		vgpuLibPath = defaultVGPULibraryPath
	}
	vgpuLayerPath := strings.TrimSpace(os.Getenv(types.WorkerVGPUVulkanLayerPathEnv))
	if vgpuLayerPath == "" {
		vgpuLayerPath = defaultVGPUVulkanLayerPath
	}
	log.Info().
		Str("resolved_visible_devices", visibleDevices).
		Uint32("gpu_share_multiplier", shareMultiplier.Effective()).
		Bool("gpu_share_compute_limit", computeLimit).
		Msg("resolved NVIDIA_VISIBLE_DEVICES for GPU filtering")

	if shareMultiplier.Enabled() {
		sweepStaleVGPUStateDirs(defaultVGPUStateDir)
	}

	return &ContainerNvidiaManager{
		gpuAllocationMap:       common.NewSafeMap[[]int](),
		gpuSharesMap:           common.NewSafeMap[map[int]uint32](),
		gpuCount:               gpuCount,
		gpuShareMultiplier:     shareMultiplier,
		gpuShareComputeLimit:   computeLimit,
		vgpuLibraryPath:        vgpuLibPath,
		vgpuVulkanLayerPath:    vgpuLayerPath,
		vgpuStateDir:           defaultVGPUStateDir,
		gpuTotalMemCache:       make(map[int]int64),
		mu:                     sync.Mutex{},
		statFunc:               syscall.Stat,
		infoClient:             &NvidiaInfoClient{visibleDevices: visibleDevices},
		resolvedVisibleDevices: visibleDevices,
	}
}

func ensureNvidiaCDIConfig(sanitizeForGvisor bool) error {
	failures := make([]string, 0, len(nvidiaCDIConfigPaths))
	for _, path := range nvidiaCDIConfigPaths {
		if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
			failures = append(failures, fmt.Sprintf("%s: create dir: %v", path, err))
			continue
		}

		output, err := runNvidiaCTKCDIGenerate(path)
		if err != nil {
			failures = append(failures, fmt.Sprintf("%s: %s", path, nvidiaCDICommandError(output, err)))
			continue
		}
		if sanitizeForGvisor {
			if err := sanitizeNvidiaCDIConfig(path); err != nil {
				failures = append(failures, fmt.Sprintf("%s: sanitize generated spec: %v", path, err))
				continue
			}
		}

		if err := configureNvidiaCDICache(path); err != nil {
			failures = append(failures, fmt.Sprintf("%s: configure cache: %v", path, err))
			continue
		}
		if !nvidiaCDIDeviceResolvable() {
			failures = append(failures, fmt.Sprintf("%s: %s is not resolvable after generation", path, nvidiaFirstDevice))
			continue
		}

		log.Info().
			Str("path", path).
			Str("spec_dir", filepath.Dir(path)).
			Msg("generated NVIDIA CDI config")
		return nil
	}

	return fmt.Errorf("%s", strings.Join(failures, "; "))
}

func sanitizeNvidiaCDIConfig(path string) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}

	var spec cdispecs.Spec
	if err := yaml.Unmarshal(data, &spec); err != nil {
		return err
	}

	changed := sanitizeNvidiaCDIContainerEdits(&spec.ContainerEdits)
	for i := range spec.Devices {
		if sanitizeNvidiaCDIContainerEdits(&spec.Devices[i].ContainerEdits) {
			changed = true
		}
	}
	if !changed {
		return nil
	}

	output, err := yaml.Marshal(spec)
	if err != nil {
		return err
	}
	return os.WriteFile(path, output, 0644)
}

func sanitizeNvidiaCDIContainerEdits(edits *cdispecs.ContainerEdits) bool {
	if edits == nil {
		return false
	}

	// NVIDIA devices are world-accessible; host DRM groups are unnecessary in nvproxy.
	changed := len(edits.AdditionalGIDs) > 0
	edits.AdditionalGIDs = nil

	if len(edits.Mounts) > 0 {
		count := len(edits.Mounts)
		edits.Mounts = slices.DeleteFunc(edits.Mounts, isDeniedNvidiaCDIMount)
		changed = changed || len(edits.Mounts) != count
	}

	if len(edits.Hooks) > 0 {
		count := len(edits.Hooks)
		edits.Hooks = slices.DeleteFunc(edits.Hooks, isDeniedNvidiaCDIHook)
		changed = changed || len(edits.Hooks) != count
	}

	return changed
}

func isDeniedNvidiaCDIMount(mount *cdispecs.Mount) bool {
	if mount == nil {
		return false
	}
	for _, denied := range nvidiaCDIMountDenylist {
		if mount.HostPath == denied || mount.ContainerPath == denied {
			return true
		}
	}
	return false
}

func isDeniedNvidiaCDIHook(hook *cdispecs.Hook) bool {
	if hook == nil || hook.HookName != cdi.CreateContainerHook {
		return false
	}
	if filepath.Base(hook.Path) != nvidiaCDIHookBinary {
		return false
	}
	return slices.Contains(hook.Args, nvidiaCDIUpdateLdcacheHook)
}

func nvidiaCDICommandError(output []byte, err error) string {
	msg := strings.TrimSpace(string(output))
	if msg == "" {
		return err.Error()
	}
	return fmt.Sprintf("%v: %s", err, msg)
}

type AssignedGpuDevices struct {
}

func (c *ContainerNvidiaManager) UnassignGPUDevices(ctx context.Context, containerId string) {
	c.mu.Lock()
	c.gpuAllocationMap.Delete(containerId)
	if c.gpuSharesMap != nil {
		c.gpuSharesMap.Delete(containerId)
	}
	stateDir := c.vgpuStateDir
	c.mu.Unlock()

	if stateDir != "" && containerId != "" {
		_ = os.RemoveAll(filepath.Join(stateDir, containerId))
	}
}

func (c *ContainerNvidiaManager) AssignGPUDevices(ctx context.Context, request *types.ContainerRequest) ([]int, error) {
	gpuIds, err := c.chooseDevices(ctx, request.ContainerId, request.GpuCount)
	if err != nil {
		return nil, err
	}
	return gpuIds, nil
}

func (c *ContainerNvidiaManager) GetContainerGPUDevices(containerId string) []int {
	gpuDevices, ok := c.gpuAllocationMap.Get(containerId)
	if !ok {
		return []int{}
	}

	return gpuDevices
}

// GetContainerGPUShares returns the per-device GPU share counts held by a container.
func (c *ContainerNvidiaManager) GetContainerGPUShares(containerId string) map[int]uint32 {
	if c.gpuSharesMap != nil {
		if shares, ok := c.gpuSharesMap.Get(containerId); ok {
			out := make(map[int]uint32, len(shares))
			for gpuId, count := range shares {
				out[gpuId] = count
			}
			return out
		}
	}
	devices := c.GetContainerGPUDevices(containerId)
	if len(devices) == 0 {
		return nil
	}
	out := make(map[int]uint32, len(devices))
	for _, gpuId := range devices {
		out[gpuId]++
	}
	return out
}

func sweepStaleVGPUStateDirs(stateDir string) {
	entries, err := os.ReadDir(stateDir)
	if err != nil {
		return
	}
	for _, entry := range entries {
		if entry.Name() == vgpuVulkanLayerCacheSubdir {
			continue
		}
		_ = os.RemoveAll(filepath.Join(stateDir, entry.Name()))
	}
}

func (c *ContainerNvidiaManager) resolveMIGSlicesLocked() ([]migDeviceInfo, error) {
	if !visibleDevicesHasMIG(c.resolvedVisibleDevices) {
		return nil, nil
	}
	if c.migSlicesResolved {
		return c.migSlices, nil
	}
	migOut, err := queryMIGDevices()
	if err != nil {
		return nil, fmt.Errorf("query MIG devices for %q: %w", c.resolvedVisibleDevices, err)
	}
	migInfos := parseNvidiaSMIMIGDevices(migOut)
	var slicesOut []migDeviceInfo
	for _, token := range strings.Split(c.resolvedVisibleDevices, ",") {
		token = strings.TrimSpace(token)
		if info, ok := migInfos[token]; ok {
			slicesOut = append(slicesOut, info)
		}
	}
	if len(slicesOut) == 0 {
		return nil, fmt.Errorf("no matching MIG slices found for NVIDIA_VISIBLE_DEVICES=%q", c.resolvedVisibleDevices)
	}
	c.migSlices = slicesOut
	c.migSlicesResolved = true
	return slicesOut, nil
}

func (c *ContainerNvidiaManager) resolveMIGSlices() []migDeviceInfo {
	c.mu.Lock()
	defer c.mu.Unlock()
	slicesOut, err := c.resolveMIGSlicesLocked()
	if err != nil {
		return nil
	}
	return slicesOut
}

func (c *ContainerNvidiaManager) chooseDevices(ctx context.Context, containerId string, requestedGpuCount uint32) ([]int, error) {
	c.mu.Lock()
	defer c.mu.Unlock()

	if requestedGpuCount == 0 {
		return []int{}, nil
	}
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
	}

	sharesPerGPU := c.gpuShareMultiplier.Effective()
	usedShares := make(map[int]uint32)
	totalUsed := uint32(0)

	seenContainers := make(map[string]bool)
	if c.gpuSharesMap != nil {
		c.gpuSharesMap.Range(func(cid string, shares map[int]uint32) bool {
			if cid == containerId {
				seenContainers[cid] = true
				return true
			}
			seenContainers[cid] = true
			for gpuId, count := range shares {
				usedShares[gpuId] += count
				totalUsed += count
			}
			return true
		})
	}
	c.gpuAllocationMap.Range(func(cid string, value []int) bool {
		if cid == containerId || seenContainers[cid] {
			return true
		}
		for _, gpuId := range value {
			usedShares[gpuId]++
			totalUsed++
		}
		return true
	})

	availablePhysical, err := c.infoClient.AvailableGPUDevices()
	if err != nil {
		return nil, err
	}

	// If the worker is pinned to MIG slice UUIDs, treat each assigned MIG slice
	// on a healthy parent GPU as its own allocable device slot so multiple MIG
	// slices on the same parent GPU are isolated cleanly. Fail closed on error
	// rather than falling back to exposing the whole parent GPU.
	availableDevices := availablePhysical
	if visibleDevicesHasMIG(c.resolvedVisibleDevices) {
		migSlices, migErr := c.resolveMIGSlicesLocked()
		if migErr != nil {
			return nil, migErr
		}
		healthyParents := make(map[int]bool, len(availablePhysical))
		for _, p := range availablePhysical {
			healthyParents[p] = true
		}
		availableDevices = make([]int, 0, len(migSlices))
		for idx, mig := range migSlices {
			if healthyParents[mig.ParentIndex] {
				availableDevices = append(availableDevices, idx)
			}
		}
	}

	// If this container already holds a matching GPU reservation (e.g. eagerly
	// reserved in delivery order on a shared multi-GPU worker) and every
	// reserved device is still healthy/available, return it idempotently
	// without re-running placement.
	if existingDevices, ok := c.gpuAllocationMap.Get(containerId); ok && len(existingDevices) > 0 {
		var existingShares uint32
		if c.gpuSharesMap != nil {
			if shares, ok := c.gpuSharesMap.Get(containerId); ok {
				for _, count := range shares {
					existingShares += count
				}
			} else {
				existingShares = uint32(len(existingDevices))
			}
		} else {
			existingShares = uint32(len(existingDevices))
		}
		if existingShares == requestedGpuCount {
			availableSet := make(map[int]bool, len(availableDevices))
			for _, dev := range availableDevices {
				availableSet[dev] = true
			}
			allHealthy := true
			for _, dev := range existingDevices {
				if !availableSet[dev] {
					allHealthy = false
					break
				}
			}
			if allHealthy {
				return append([]int(nil), existingDevices...), nil
			}
		}
	}

	totalAllocable := uint32(0)
	for _, gpuId := range availableDevices {
		if usedShares[gpuId] < sharesPerGPU {
			totalAllocable += sharesPerGPU - usedShares[gpuId]
		}
	}

	if totalAllocable < requestedGpuCount {
		return nil, fmt.Errorf("not enough GPUs available: requested=%d, allocable=%d, visible=%d, configured=%d, share_multiplier=%d, already_allocated=%d, NVIDIA_VISIBLE_DEVICES=%q",
			requestedGpuCount, totalAllocable, len(availableDevices), c.gpuCount, sharesPerGPU, totalUsed, c.resolvedVisibleDevices)
	}

	assignedShares := make(map[int]uint32)
	if requestedGpuCount <= sharesPerGPU {
		// Best-fit pack sub-GPU shares onto ONE physical GPU (preferring the most
		// filled eligible GPU) so partially used GPUs fill first and empty physical
		// GPUs stay intact for full-GPU / multi-GPU requests.
		bestGPU := -1
		var bestUsed uint32
		for _, gpuId := range availableDevices {
			used := usedShares[gpuId]
			if sharesPerGPU-used < requestedGpuCount {
				continue
			}
			if bestGPU == -1 || used > bestUsed {
				bestGPU = gpuId
				bestUsed = used
			}
		}
		if bestGPU == -1 {
			return nil, fmt.Errorf("no single GPU has %d contiguous free shares: allocable=%d, visible=%d, share_multiplier=%d, already_allocated=%d",
				requestedGpuCount, totalAllocable, len(availableDevices), sharesPerGPU, totalUsed)
		}
		assignedShares[bestGPU] = requestedGpuCount
	} else {
		// Multi-GPU requests on a shared pool must request whole-GPU multiples
		// and receive exclusively owned physical GPUs (no cross-tenant mixing).
		if requestedGpuCount%sharesPerGPU != 0 {
			return nil, fmt.Errorf("multi-GPU request (%d shares) must be a multiple of gpuShareMultiplier (%d)",
				requestedGpuCount, sharesPerGPU)
		}
		wholeGPUsNeeded := requestedGpuCount / sharesPerGPU
		for _, gpuId := range availableDevices {
			if usedShares[gpuId] == 0 {
				assignedShares[gpuId] = sharesPerGPU
				wholeGPUsNeeded--
				if wholeGPUsNeeded == 0 {
					break
				}
			}
		}
		if wholeGPUsNeeded > 0 {
			return nil, fmt.Errorf("not enough empty physical GPUs available: requested_shares=%d, share_multiplier=%d, visible=%d, already_allocated=%d",
				requestedGpuCount, sharesPerGPU, len(availableDevices), totalUsed)
		}
	}

	// Build deduplicated device list in deterministic availableDevices order.
	devicesToAllocate := make([]int, 0, len(assignedShares))
	for _, gpuId := range availableDevices {
		if assignedShares[gpuId] > 0 {
			devicesToAllocate = append(devicesToAllocate, gpuId)
		}
	}

	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
	}

	c.gpuAllocationMap.Set(containerId, devicesToAllocate)
	if c.gpuSharesMap == nil {
		c.gpuSharesMap = common.NewSafeMap[map[int]uint32]()
	}
	c.gpuSharesMap.Set(containerId, assignedShares)

	return devicesToAllocate, nil
}

func (c *ContainerNvidiaManager) deviceTotalMemoryBytes(deviceIndex int) int64 {
	if visibleDevicesHasMIG(c.resolvedVisibleDevices) {
		// MIG slice total memory is queried dynamically inside the container via
		// cuDeviceTotalMem_v2 / VkPhysicalDeviceMemoryProperties so nvidia-smi on
		// the parent GPU is not needed.
		return 0
	}
	c.mu.Lock()
	if c.gpuTotalMemCache != nil {
		if cached, ok := c.gpuTotalMemCache[deviceIndex]; ok {
			c.mu.Unlock()
			return cached
		}
	}
	c.mu.Unlock()

	if c.infoClient == nil {
		return 0
	}
	stats, err := c.infoClient.GetGPUMemoryUsage(deviceIndex)
	if err != nil || stats.TotalCapacity <= 0 {
		// Never negative-cache 0 on transient nvidia-smi errors.
		return 0
	}

	c.mu.Lock()
	if c.gpuTotalMemCache == nil {
		c.gpuTotalMemCache = make(map[int]int64)
	}
	c.gpuTotalMemCache[deviceIndex] = stats.TotalCapacity
	c.mu.Unlock()
	return stats.TotalCapacity
}

// ConfigureSharedGPUContainer injects libbeta9_vgpu.so (LD_PRELOAD), its shared
// state mount, and per-container VRAM / optional compute quota env vars into the
// OCI spec when GPU sharing (gpuShareMultiplier > 1) is enabled.
func (c *ContainerNvidiaManager) ConfigureSharedGPUContainer(containerId string, spec *specs.Spec) error {
	if c == nil || !c.gpuShareMultiplier.Enabled() || spec == nil || spec.Process == nil {
		return nil
	}
	shares := c.GetContainerGPUShares(containerId)
	if len(shares) == 0 {
		return nil
	}

	shareDen := c.gpuShareMultiplier.Effective()
	var shareNum uint32
	primaryDevice := -1
	allExclusive := true
	for gpuId, count := range shares {
		if primaryDevice == -1 || gpuId < primaryDevice {
			primaryDevice = gpuId
		}
		if count > shareNum {
			shareNum = count
		}
		if count < shareDen {
			allExclusive = false
		}
	}
	// If the container exclusively owns 100% of every assigned physical GPU
	// (e.g., 4/4 shares on 1 GPU or 8/4 shares on 2 GPUs), skip vGPU capping
	// so multi-GPU / full-GPU workloads see full physical VRAM on every GPU.
	if allExclusive {
		return nil
	}
	if shareNum == 0 {
		shareNum = 1
	}
	if shareNum > shareDen {
		shareNum = shareDen
	}

	// By default, shared GPU containers enforce hard VRAM quotas while letting
	// the NVIDIA driver handle hardware time-slicing (SM limit = 100%, no
	// userspace nanosleep pauses). Proportional duty-cycle throttling is opt-in
	// via gpuShareComputeLimit.
	smLimitPct := uint32(100)
	if c.gpuShareComputeLimit {
		smLimitPct = (100 * shareNum) / shareDen
		if smLimitPct < 1 {
			smLimitPct = 1
		}
		if smLimitPct > 100 {
			smLimitPct = 100
		}
	}

	// Query total VRAM from the host GPU (works on whole GPUs and AWS g6f
	// fractional vGPUs). If unavailable (e.g. MIG slice), leave memLimitBytes = 0
	// so libbeta9_vgpu.so computes it dynamically from cuDeviceTotalMem_v2 * num / den.
	var memLimitBytes int64
	if totalBytes := c.deviceTotalMemoryBytes(primaryDevice); totalBytes > 0 {
		memLimitBytes = (totalBytes / int64(shareDen)) * int64(shareNum)
	}

	libPath := c.vgpuLibraryPath
	if libPath == "" {
		libPath = defaultVGPULibraryPath
	}
	// Fail closed: never launch a shared-GPU container without VRAM isolation.
	if _, err := os.Stat(libPath); err != nil {
		return fmt.Errorf("shared GPU isolation requires vGPU library %s: %w", libPath, err)
	}

	// Fail closed if the container spec already defines mounts shadowing any
	// protected vGPU path (otherwise a tenant volume or tmpfs could mask
	// libbeta9_vgpu.so or the Vulkan implicit layer manifest).
	protectedPaths := []string{containerVGPULibraryPath, containerVGPUVulkanLayerPath, containerVGPUStateMountPath}
	for _, m := range spec.Mounts {
		dest := filepath.Clean(m.Destination)
		for _, protected := range protectedPaths {
			if mountPathConflicts(dest, protected) {
				return fmt.Errorf("container mount %q conflicts with protected shared-GPU isolation path %q", m.Destination, protected)
			}
		}
	}

	spec.Mounts = appendMountIfAbsent(spec.Mounts, specs.Mount{
		Type:        "none",
		Source:      libPath,
		Destination: containerVGPULibraryPath,
		Options:     []string{"ro", "rbind", "rprivate", "nosuid", "nodev"},
	})

	envUpdates := []string{
		types.Beta9VGPUEnabledEnv + "=1",
		types.Beta9VGPUMemoryLimitBytesEnv + "=" + strconv.FormatInt(memLimitBytes, 10),
		types.Beta9VGPUShareNumeratorEnv + "=" + strconv.FormatUint(uint64(shareNum), 10),
		types.Beta9VGPUShareDenominatorEnv + "=" + strconv.FormatUint(uint64(shareDen), 10),
		types.Beta9VGPUSMLimitPercentEnv + "=" + strconv.FormatUint(uint64(smLimitPct), 10),
	}

	stateDir := c.vgpuStateDir
	if stateDir != "" && containerId != "" {
		containerStateDir := filepath.Join(stateDir, containerId)
		if err := os.MkdirAll(containerStateDir, 0777); err != nil {
			return fmt.Errorf("create vGPU state dir %s: %w", containerStateDir, err)
		}
		if err := os.Chmod(containerStateDir, 0777); err != nil {
			return fmt.Errorf("chmod vGPU state dir %s: %w", containerStateDir, err)
		}
		spec.Mounts = appendMountIfAbsent(spec.Mounts, specs.Mount{
			Type:        "none",
			Source:      containerStateDir,
			Destination: containerVGPUStateMountPath,
			Options:     []string{"rw", "rbind", "rprivate", "nosuid", "nodev"},
		})
		envUpdates = append(envUpdates, types.Beta9VGPUStatePathEnv+"="+containerVGPUStateFilePath)
	}

	// Mount the Vulkan implicit layer manifest so Vulkan applications (Unity,
	// Unreal, Blender, Chromium Dawn/WebGPU, DXVK/vkd3d, vulkaninfo) load
	// VK_LAYER_BETA9_vgpu automatically when BETA9_VGPU_ENABLED=1.
	// Store any fallback generated manifest atomically in a separate read-only
	// host subdir (NEVER inside the container's rw state mount, and never
	// truncating an in-use bind-mounted inode).
	layerPath, err := c.ensureVulkanLayerManifest(stateDir)
	if err != nil {
		return err
	}
	spec.Mounts = appendMountIfAbsent(spec.Mounts, specs.Mount{
		Type:        "none",
		Source:      layerPath,
		Destination: containerVGPUVulkanLayerPath,
		Options:     []string{"ro", "rbind", "rprivate", "nosuid", "nodev"},
	})

	spec.Process.Env = removeEnvVar(spec.Process.Env, vgpuDisableVulkanLayerEnv)
	spec.Process.Env = removeEnvVar(spec.Process.Env, vkLoaderLayersDisableEnv)
	spec.Process.Env = removeEnvVar(spec.Process.Env, vkImplicitLayerPathEnv)
	spec.Process.Env = withLDPreload(spec.Process.Env, containerVGPULibraryPath)
	spec.Process.Env = upsertEnvVars(spec.Process.Env, envUpdates)

	log.Info().
		Str("container_id", containerId).
		Int("gpu_index", primaryDevice).
		Uint32("share_num", shareNum).
		Uint32("share_den", shareDen).
		Int64("vram_limit_bytes", memLimitBytes).
		Uint32("sm_limit_percent", smLimitPct).
		Msg("configured shared vGPU isolation for container")
	return nil
}

// ensureVulkanLayerManifest returns the host path to beta9_vgpu_layer.json.
// When generating a fallback manifest under stateDir/.vulkan-layer, creation is
// serialized and atomic (temp file + rename) so concurrent spawns never truncate
// an already bind-mounted inode in running containers.
func (c *ContainerNvidiaManager) ensureVulkanLayerManifest(stateDir string) (string, error) {
	layerPath := c.vgpuVulkanLayerPath
	if layerPath == "" {
		layerPath = defaultVGPUVulkanLayerPath
	}
	if _, err := os.Stat(layerPath); err == nil {
		return layerPath, nil
	}
	if stateDir == "" {
		return "", fmt.Errorf("shared GPU isolation requires Vulkan implicit layer manifest %s", layerPath)
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	layerCacheDir := filepath.Join(stateDir, vgpuVulkanLayerCacheSubdir)
	generatedLayer := filepath.Join(layerCacheDir, "beta9_vgpu_layer.json")
	if _, err := os.Stat(generatedLayer); err == nil {
		return generatedLayer, nil
	}
	if err := os.MkdirAll(layerCacheDir, 0755); err != nil {
		return "", fmt.Errorf("create vGPU vulkan layer dir %s: %w", layerCacheDir, err)
	}
	tmpFile, err := os.CreateTemp(layerCacheDir, "beta9_vgpu_layer-*.json")
	if err != nil {
		return "", fmt.Errorf("create temp vGPU vulkan layer manifest: %w", err)
	}
	tmpPath := tmpFile.Name()
	if _, err := tmpFile.WriteString(beta9VulkanImplicitLayerJSON); err != nil {
		_ = tmpFile.Close()
		_ = os.Remove(tmpPath)
		return "", fmt.Errorf("write vGPU vulkan layer manifest %s: %w", tmpPath, err)
	}
	if err := tmpFile.Chmod(0644); err != nil {
		_ = tmpFile.Close()
		_ = os.Remove(tmpPath)
		return "", fmt.Errorf("chmod vGPU vulkan layer manifest %s: %w", tmpPath, err)
	}
	if err := tmpFile.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return "", fmt.Errorf("close vGPU vulkan layer manifest %s: %w", tmpPath, err)
	}
	if err := os.Rename(tmpPath, generatedLayer); err != nil {
		_ = os.Remove(tmpPath)
		return "", fmt.Errorf("install vGPU vulkan layer manifest %s: %w", generatedLayer, err)
	}
	return generatedLayer, nil
}

func mountPathConflicts(dest, protected string) bool {
	if dest == protected {
		return true
	}
	if dest == "/" {
		return false
	}
	return strings.HasPrefix(protected, dest+"/") || strings.HasPrefix(dest, protected+"/")
}

func (c *ContainerNvidiaManager) readStateUsedBytes(containerId string) uint64 {
	if c.vgpuStateDir == "" || containerId == "" ||
		containerId == "." || containerId == ".." || strings.ContainsAny(containerId, `/\`) {
		return 0
	}
	statePath := filepath.Join(c.vgpuStateDir, containerId, "state.bin")
	// Open with O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC and verify regular file so a
	// container with rw access to /run/beta9-vgpu cannot hang the root worker
	// on a FIFO or redirect it via a symlink to host files.
	fd, err := syscall.Open(statePath, syscall.O_RDONLY|syscall.O_NOFOLLOW|syscall.O_NONBLOCK|syscall.O_CLOEXEC, 0)
	if err != nil {
		return 0
	}
	f := os.NewFile(uintptr(fd), statePath)
	defer f.Close()
	fi, err := f.Stat()
	if err != nil || !fi.Mode().IsRegular() {
		return 0
	}
	var hdr [16]byte
	if n, _ := f.ReadAt(hdr[:], 0); n == len(hdr) {
		magic := binary.LittleEndian.Uint32(hdr[0:4])
		version := binary.LittleEndian.Uint32(hdr[4:8])
		if magic == vgpuStateHeaderMagic && version == vgpuStateHeaderVersion {
			return binary.LittleEndian.Uint64(hdr[8:16])
		}
	}
	return 0
}

// GetContainerGPUMemoryStats reads per-container virtualized VRAM usage from the
// container's state.bin header and computes its VRAM quota, avoiding host-wide
// nvidia-smi double-counting across shared tenants (and preventing MIG virtual
// slot indices from querying unrelated physical GPUs via nvidia-smi --id).
func (c *ContainerNvidiaManager) GetContainerGPUMemoryStats(containerId string) (uint64, uint64, bool) {
	if c == nil || containerId == "" {
		return 0, 0, false
	}
	isMIG := visibleDevicesHasMIG(c.resolvedVisibleDevices)
	if !c.gpuShareMultiplier.Enabled() {
		if isMIG {
			// Prevent ProcessMonitor from passing virtual MIG slot indices to nvidia-smi --id.
			return 0, 0, true
		}
		return 0, 0, false
	}
	shares := c.GetContainerGPUShares(containerId)
	if len(shares) == 0 {
		// On a shared-GPU worker, return ok=true even after UnassignGPUDevices
		// removes the container entry so a trailing ProcessMonitor metrics tick
		// never falls back to host-wide nvidia-smi (which would leak sibling
		// tenants' VRAM or pass virtual MIG slot indices to nvidia-smi --id).
		return 0, 0, true
	}
	shareDen := c.gpuShareMultiplier.Effective()
	var shareNum uint32
	primaryDevice := -1
	allExclusive := true
	for gpuId, count := range shares {
		if primaryDevice == -1 || gpuId < primaryDevice {
			primaryDevice = gpuId
		}
		if count > shareNum {
			shareNum = count
		}
		if count < shareDen {
			allExclusive = false
		}
	}
	if allExclusive {
		if isMIG {
			return 0, 0, true
		}
		return 0, 0, false
	}
	usedBytes := c.readStateUsedBytes(containerId)
	if isMIG {
		return usedBytes, 0, true
	}
	totalBytes := c.deviceTotalMemoryBytes(primaryDevice)
	if totalBytes <= 0 {
		return usedBytes, 0, true
	}
	quotaBytes := uint64((totalBytes / int64(shareDen)) * int64(shareNum))
	if usedBytes > quotaBytes {
		usedBytes = quotaBytes
	}
	return usedBytes, quotaBytes, true
}

func appendMountIfAbsent(mounts []specs.Mount, mount specs.Mount) []specs.Mount {
	for _, existing := range mounts {
		if existing.Destination == mount.Destination {
			return mounts
		}
	}
	return append(mounts, mount)
}

// CDIDevices returns index-based CDI device names. The generated CDI spec
// (nvidia-ctk cdi generate) names devices by index (or "<gpu>:<mig>" for MIG
// slices), so UUID selectors would be unresolvable; UUIDs are only used for
// env var pinning.
func (c *ContainerNvidiaManager) CDIDevices(assignedDevices []int) []string {
	migSlices := c.resolveMIGSlices()

	devices := make([]string, 0, len(assignedDevices))
	for _, device := range assignedDevices {
		if len(migSlices) > 0 && device >= 0 && device < len(migSlices) {
			mig := migSlices[device]
			devices = append(devices, fmt.Sprintf("%s=%d:%d", nvidiaDeviceKindPrefix, mig.ParentIndex, mig.DeviceIndex))
			continue
		}
		devices = append(devices, fmt.Sprintf("%s=%d", nvidiaDeviceKindPrefix, device))
	}
	return devices
}

func (c *ContainerNvidiaManager) InjectAssignedEnvVars(env []string, assignedDevices []int) []string {
	visibleDevices := c.assignedVisibleDevices(assignedDevices)
	if visibleDevices == "" {
		return env
	}

	return upsertEnvVars(env, []string{
		types.NvidiaVisibleDevicesEnv + "=" + visibleDevices,
		types.WorkerGPUDevicesEnv + "=" + visibleDevices,
	})
}

func (c *ContainerNvidiaManager) assignedVisibleDevices(assignedDevices []int) string {
	// If the worker itself is pinned to MIG slice UUID(s) (e.g. AWS p4d/p5 MIG),
	// preserve the specific assigned MIG UUID(s) per slot.
	migSlices := c.resolveMIGSlices()

	// Query nvidia-smi once and reuse the snapshot for every assigned device.
	uuids, err := c.infoClient.DeviceUUIDs()
	if err != nil {
		uuids = nil
	}

	devices := make([]string, 0, len(assignedDevices))
	for _, device := range assignedDevices {
		if len(migSlices) > 0 && device >= 0 && device < len(migSlices) {
			devices = append(devices, migSlices[device].UUID)
			continue
		}
		devices = append(devices, c.deviceSelector(device, uuids))
	}
	return strings.Join(devices, ",")
}

func (c *ContainerNvidiaManager) deviceSelector(device int, uuids map[int]string) string {
	index := strconv.Itoa(device)
	uuid, ok := uuids[device]
	if !ok {
		return index
	}
	if visibleDeviceMatchesUUID(c.resolvedVisibleDevices, uuid) {
		return uuid
	}
	return index
}

func visibleDeviceMatchesUUID(visibleDevices, uuid string) bool {
	for _, token := range strings.Split(visibleDevices, ",") {
		if strings.TrimSpace(token) == uuid {
			return true
		}
	}
	return false
}

func removeEnvVar(env []string, name string) []string {
	prefix := name + "="
	out := make([]string, 0, len(env))
	for _, entry := range env {
		if strings.HasPrefix(entry, prefix) {
			continue
		}
		out = append(out, entry)
	}
	return out
}

func upsertEnvVars(env []string, updates []string) []string {
	for _, update := range updates {
		name, _, ok := strings.Cut(update, "=")
		if !ok {
			continue
		}
		replaced := false
		for i, existing := range env {
			existingName, _, ok := strings.Cut(existing, "=")
			if ok && existingName == name {
				env[i] = update
				replaced = true
			}
		}
		if !replaced {
			env = append(env, update)
		}
	}
	return env
}

func (c *ContainerNvidiaManager) InjectEnvVars(env []string) []string {
	cudaEnvVarDefaults := map[string]string{
		"NVIDIA_DRIVER_CAPABILITIES": "compute,utility,graphics,ngx,video",
		"NVIDIA_REQUIRE_CUDA":        "",
		"NVARCH":                     "",
		"NV_CUDA_COMPAT_PACKAGE":     "",
		"NV_CUDA_CUDART_VERSION":     "",
		"CUDA_VERSION":               "",
		types.WorkerGPUEnv:           "",
		"CUDA_HOME":                  fmt.Sprintf("/usr/local/cuda-%s", defaultContainerCudaVersion),
	}

	imageEnvVars := make(map[string]string)
	for _, m := range env {

		// Only split on the first "=" in the env var
		// incase the value has any "=" in it
		splitVar := strings.SplitN(m, "=", 2)
		if len(splitVar) < 2 {
			continue
		}

		name := splitVar[0]
		value := splitVar[1]
		imageEnvVars[name] = value
	}

	cudaVersion := defaultContainerCudaVersion
	existingCudaVersion, existingCudaFound := imageEnvVars["CUDA_VERSION"]
	if existingCudaFound {
		splitVersion := strings.Split(existingCudaVersion, ".")
		if len(splitVersion) >= 2 {
			major := splitVersion[0]
			minor := splitVersion[1]
			cudaVersion = fmt.Sprintf("%s.%s", major, minor)
			log.Info().Str("cuda_version", existingCudaVersion).Str("formatted_version", cudaVersion).Msg("found existing cuda version in container image")
		}
		cudaEnvVarDefaults["CUDA_HOME"] = fmt.Sprintf("/usr/local/cuda-%s", cudaVersion)
	}

	// Keep existing image values, otherwise use host values, fall back to defaults if neither exists
	for key, defaultValue := range cudaEnvVarDefaults {
		hostValue := os.Getenv(key)
		switch {
		case imageEnvVars[key] != "":
			continue
		case hostValue != "":
			imageEnvVars[key] = hostValue
		case defaultValue != "":
			imageEnvVars[key] = defaultValue
		}
	}

	mergePaths("PATH", imageEnvVars, append(defaultContainerPath, fmt.Sprintf("/usr/local/cuda-%s/bin", cudaVersion)))
	mergePaths("LD_LIBRARY_PATH", imageEnvVars, append(defaultContainerLibrary, fmt.Sprintf("/usr/local/cuda-%s/targets/x86_64-linux/lib", cudaVersion)))

	modifiedEnv := make([]string, 0, len(imageEnvVars))
	for key, value := range imageEnvVars {
		modifiedEnv = append(modifiedEnv, fmt.Sprintf("%s=%s", key, value))
	}

	return modifiedEnv
}

func mergePaths(pathName string, initEnv map[string]string, mergeIn []string) {
	if initEnv[pathName] == "" {
		initEnv[pathName] = strings.Join(mergeIn, ":")
		return
	}

	existingPath := initEnv[pathName]
	pathMembers := strings.Split(existingPath, ":")

	// Add paths to be merged in AFTER the existing paths so that the existing paths take precedence
	for _, path := range mergeIn {
		if !slices.Contains(pathMembers, path) {
			pathMembers = append(pathMembers, path)
		}
	}

	initEnv[pathName] = strings.Join(pathMembers, ":")
}

func (c *ContainerNvidiaManager) InjectMounts(mounts []specs.Mount) []specs.Mount {
	cudaPaths := []string{fmt.Sprintf("/usr/local/cuda-%s", defaultContainerCudaVersion), "/usr/local/nvidia/lib64"}

	for _, path := range cudaPaths {
		if _, err := os.Stat(path); os.IsNotExist(err) {
			continue
		}

		mounts = append(mounts, []specs.Mount{
			{
				Type:        "bind",
				Source:      path,
				Destination: path,
				Options: []string{
					"rbind",
					"rprivate",
					"nosuid",
					"nodev",
					"rw",
				},
			},
		}...)
	}

	return mounts
}
