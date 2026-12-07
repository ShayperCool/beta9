/*
 * vgpu_vulkan.c - Official Khronos Vulkan Implicit Layer (VK_LAYER_BETA9_vgpu).
 *
 * Enforces container-wide VRAM quotas and optional GPU graphics/compute
 * duty-cycle throttling across all Vulkan applications (Unity, Unreal,
 * Blender, Chromium Dawn/WebGPU, DXVK/vkd3d-proton, FFmpeg Vulkan, etc.).
 *
 * Uses named entry points (beta9_vkGetInstanceProcAddr / beta9_vkGetDeviceProcAddr)
 * via /etc/vulkan/implicit_layer.d/beta9_vgpu_layer.json so libbeta9_vgpu.so can
 * simultaneously be loaded via LD_PRELOAD without colliding with libvulkan.so.1.
 */

#include "vgpu_internal.h"

#include <inttypes.h>
#include <string.h>

/* -------------------------------------------------------------------------
 * Minimal ABI-stable Vulkan 1.0..1.4 & vk_layer.h definitions (no SDK needed)
 * ------------------------------------------------------------------------- */

typedef int32_t VkResult;
typedef uint32_t VkFlags;
typedef uint32_t VkBool32;
typedef uint64_t VkDeviceSize;
typedef int32_t VkStructureType;

typedef void *VkInstance;
typedef void *VkPhysicalDevice;
typedef void *VkDevice;
typedef void *VkQueue;
typedef uint64_t VkDeviceMemory;
typedef uint64_t VkFence;

typedef void (*PFN_vkVoidFunction)(void);

#define VK_SUCCESS 0
#define VK_ERROR_OUT_OF_HOST_MEMORY (-1)
#define VK_ERROR_OUT_OF_DEVICE_MEMORY (-2)
#define VK_ERROR_INITIALIZATION_FAILED (-3)

#define VK_MAX_MEMORY_TYPES 32U
#define VK_MAX_MEMORY_HEAPS 16U

#define VK_MEMORY_HEAP_DEVICE_LOCAL_BIT 0x00000001U
#define VK_PHYSICAL_DEVICE_TYPE_CPU 4U

#define VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO 47
#define VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO 48
#define VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR 1000074000
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT 1000237000

#define LAYER_NEGOTIATE_INTERFACE_STRUCT 1
#define VK_LAYER_LINK_INFO 0

typedef PFN_vkVoidFunction (*PFN_vkGetInstanceProcAddr)(VkInstance, const char *);
typedef PFN_vkVoidFunction (*PFN_vkGetDeviceProcAddr)(VkDevice, const char *);
typedef PFN_vkVoidFunction (*PFN_GetPhysicalDeviceProcAddr)(VkInstance, const char *);

typedef struct {
    int32_t sType;
    void *pNext;
    uint32_t loaderLayerInterfaceVersion;
    PFN_vkGetInstanceProcAddr pfnGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr pfnGetDeviceProcAddr;
    PFN_GetPhysicalDeviceProcAddr pfnGetPhysicalDeviceProcAddr;
} VkNegotiateLayerInterface;

typedef struct VkBaseOutStructure {
    VkStructureType sType;
    struct VkBaseOutStructure *pNext;
} VkBaseOutStructure;

typedef struct VkBaseInStructure {
    VkStructureType sType;
    const struct VkBaseInStructure *pNext;
} VkBaseInStructure;

typedef struct VkLayerInstanceLink {
    struct VkLayerInstanceLink *pNext;
    PFN_vkGetInstanceProcAddr pfnNextGetInstanceProcAddr;
    PFN_GetPhysicalDeviceProcAddr pfnNextGetPhysicalDeviceProcAddr;
} VkLayerInstanceLink;

typedef struct {
    VkStructureType sType;
    const void *pNext;
    int32_t function;
    union {
        VkLayerInstanceLink *pLayerInfo;
        void *other;
    } u;
} VkLayerInstanceCreateInfo;

typedef struct VkLayerDeviceLink {
    struct VkLayerDeviceLink *pNext;
    PFN_vkGetInstanceProcAddr pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr pfnNextGetDeviceProcAddr;
} VkLayerDeviceLink;

typedef struct {
    VkStructureType sType;
    const void *pNext;
    int32_t function;
    union {
        VkLayerDeviceLink *pLayerInfo;
        void *other;
    } u;
} VkLayerDeviceCreateInfo;

typedef struct {
    VkFlags propertyFlags;
    uint32_t heapIndex;
} VkMemoryType;

typedef struct {
    VkDeviceSize size;
    VkFlags flags;
} VkMemoryHeap;

typedef struct {
    uint32_t memoryTypeCount;
    VkMemoryType memoryTypes[VK_MAX_MEMORY_TYPES];
    uint32_t memoryHeapCount;
    VkMemoryHeap memoryHeaps[VK_MAX_MEMORY_HEAPS];
} VkPhysicalDeviceMemoryProperties;

typedef struct {
    VkStructureType sType;
    void *pNext;
    VkPhysicalDeviceMemoryProperties memoryProperties;
} VkPhysicalDeviceMemoryProperties2;

typedef struct {
    VkStructureType sType;
    void *pNext;
    VkDeviceSize heapBudget[VK_MAX_MEMORY_HEAPS];
    VkDeviceSize heapUsage[VK_MAX_MEMORY_HEAPS];
} VkPhysicalDeviceMemoryBudgetPropertiesEXT;

typedef struct {
    VkStructureType sType;
    const void *pNext;
    VkDeviceSize allocationSize;
    uint32_t memoryTypeIndex;
} VkMemoryAllocateInfo;

typedef struct {
    VkStructureType sType;
    const void *pNext;
    VkFlags handleType;
    int fd;
} VkImportMemoryFdInfoKHR;

/* 16-byte aligned buffer for VkPhysicalDeviceProperties (requires >= 8-byte align) */
typedef union {
    _Alignas(16) uint64_t align_pad;
    struct {
        uint32_t apiVersion;
        uint32_t driverVersion;
        uint32_t vendorID;
        uint32_t deviceID;
        uint32_t deviceType;
    } head;
    uint8_t raw[4096];
} VkPhysicalDevicePropertiesBuf;

typedef VkResult (*PFN_vkCreateInstance)(const void *, const void *, VkInstance *);
typedef void (*PFN_vkDestroyInstance)(VkInstance, const void *);
typedef void (*PFN_vkGetPhysicalDeviceProperties)(VkPhysicalDevice, void *);
typedef void (*PFN_vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties *);
typedef void (*PFN_vkGetPhysicalDeviceMemoryProperties2)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties2 *);
typedef VkResult (*PFN_vkCreateDevice)(VkPhysicalDevice, const void *, const void *, VkDevice *);
typedef void (*PFN_vkDestroyDevice)(VkDevice, const void *);
typedef VkResult (*PFN_vkAllocateMemory)(VkDevice, const VkMemoryAllocateInfo *, const void *, VkDeviceMemory *);
typedef void (*PFN_vkFreeMemory)(VkDevice, VkDeviceMemory, const void *);
typedef VkResult (*PFN_vkQueueWaitIdle)(VkQueue);
typedef VkResult (*PFN_vkQueuePresentKHR)(VkQueue, const void *);

/* -------------------------------------------------------------------------
 * Dispatch tables keyed by Vulkan loader dispatch pointer (*(void **)handle)
 * ------------------------------------------------------------------------- */

#define VK_MAX_INSTANCES 256
#define VK_MAX_DEVICES   512
#define VK_MAX_PHYSDEVS  256

typedef struct {
    bool in_use;
    void *dispatch_key;
    VkInstance instance;
    PFN_vkGetInstanceProcAddr next_gipa;
    PFN_vkDestroyInstance DestroyInstance;
    PFN_vkGetPhysicalDeviceProperties GetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties;
    PFN_vkGetPhysicalDeviceMemoryProperties2 GetPhysicalDeviceMemoryProperties2;
    PFN_vkGetPhysicalDeviceMemoryProperties2 GetPhysicalDeviceMemoryProperties2KHR;
} vk_instance_entry_t;

typedef struct {
    bool in_use;
    void *instance_key;
    VkPhysicalDevice phys_dev;
    bool is_cpu;
    uint32_t device_local_type_mask;
    uint64_t max_device_local_heap_bytes;
} vk_physdev_cache_t;

typedef struct {
    bool in_use;
    void *dispatch_key;
    VkDevice device;
    bool is_cpu;
    uint32_t device_local_type_mask;
    uint64_t max_device_local_heap_bytes;
    PFN_vkGetDeviceProcAddr next_gdpa;
    PFN_vkDestroyDevice DestroyDevice;
    PFN_vkAllocateMemory AllocateMemory;
    PFN_vkFreeMemory FreeMemory;
    PFN_vkQueueWaitIdle QueueWaitIdle;
    PFN_vkQueuePresentKHR QueuePresentKHR;
} vk_device_entry_t;

static pthread_mutex_t g_vk_lock = PTHREAD_MUTEX_INITIALIZER;
static vk_instance_entry_t g_vk_instances[VK_MAX_INSTANCES];
static vk_physdev_cache_t g_vk_physdevs[VK_MAX_PHYSDEVS];
static vk_device_entry_t g_vk_devices[VK_MAX_DEVICES];

static inline void *vk_dispatch_key(void *handle) {
    return handle ? *(void **)handle : NULL;
}

/* Combine VkDevice and non-dispatchable VkDeviceMemory to avoid multi-device collisions */
static inline uint64_t vk_mem_key(VkDevice device, VkDeviceMemory memory) {
    uint64_t h = vgpu_hash_u64((uint64_t)(uintptr_t)device) ^
                 vgpu_hash_u64((uint64_t)memory * 0x9e3779b97f4a7c15ULL);
    return h ? h : 1ULL;
}

void vgpu_vulkan_fork_prepare(void) {
    pthread_mutex_lock(&g_vk_lock);
}

void vgpu_vulkan_fork_parent(void) {
    pthread_mutex_unlock(&g_vk_lock);
}

void vgpu_vulkan_fork_child(void) {
    pthread_mutex_init(&g_vk_lock, NULL);
}

static vk_instance_entry_t *find_instance_locked(void *key) {
    for (int i = 0; i < VK_MAX_INSTANCES; i++) {
        if (g_vk_instances[i].in_use && g_vk_instances[i].dispatch_key == key) {
            return &g_vk_instances[i];
        }
    }
    return NULL;
}

static vk_device_entry_t *find_device_locked(void *key) {
    for (int i = 0; i < VK_MAX_DEVICES; i++) {
        if (g_vk_devices[i].in_use && g_vk_devices[i].dispatch_key == key) {
            return &g_vk_devices[i];
        }
    }
    return NULL;
}

static bool get_instance_entry(void *handle, vk_instance_entry_t *out) {
    void *key = vk_dispatch_key(handle);
    if (!key) return false;
    pthread_mutex_lock(&g_vk_lock);
    vk_instance_entry_t *e = find_instance_locked(key);
    bool ok = (e != NULL);
    if (ok) *out = *e;
    pthread_mutex_unlock(&g_vk_lock);
    return ok;
}

static bool get_device_entry(void *handle, vk_device_entry_t *out) {
    void *key = vk_dispatch_key(handle);
    if (!key) return false;
    pthread_mutex_lock(&g_vk_lock);
    vk_device_entry_t *e = find_device_locked(key);
    bool ok = (e != NULL);
    if (ok) *out = *e;
    pthread_mutex_unlock(&g_vk_lock);
    return ok;
}

static vk_physdev_cache_t inspect_physical_device(const vk_instance_entry_t *inst, VkPhysicalDevice phys_dev) {
    vk_physdev_cache_t info;
    memset(&info, 0, sizeof(info));
    info.instance_key = inst->dispatch_key;
    info.phys_dev = phys_dev;

    pthread_mutex_lock(&g_vk_lock);
    for (int i = 0; i < VK_MAX_PHYSDEVS; i++) {
        if (g_vk_physdevs[i].in_use && g_vk_physdevs[i].phys_dev == phys_dev &&
            g_vk_physdevs[i].instance_key == inst->dispatch_key) {
            info = g_vk_physdevs[i];
            pthread_mutex_unlock(&g_vk_lock);
            return info;
        }
    }
    pthread_mutex_unlock(&g_vk_lock);

    if (inst->GetPhysicalDeviceProperties != NULL) {
        VkPhysicalDevicePropertiesBuf props;
        memset(&props, 0, sizeof(props));
        inst->GetPhysicalDeviceProperties(phys_dev, &props);
        info.is_cpu = (props.head.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU);
    }

    if (inst->GetPhysicalDeviceMemoryProperties != NULL) {
        VkPhysicalDeviceMemoryProperties mem;
        memset(&mem, 0, sizeof(mem));
        inst->GetPhysicalDeviceMemoryProperties(phys_dev, &mem);

        uint32_t heap_count = mem.memoryHeapCount;
        if (heap_count > VK_MAX_MEMORY_HEAPS) heap_count = VK_MAX_MEMORY_HEAPS;
        for (uint32_t h = 0; h < heap_count; h++) {
            if ((mem.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
                if (mem.memoryHeaps[h].size > info.max_device_local_heap_bytes) {
                    info.max_device_local_heap_bytes = mem.memoryHeaps[h].size;
                }
            }
        }

        uint32_t type_count = mem.memoryTypeCount;
        if (type_count > VK_MAX_MEMORY_TYPES) type_count = VK_MAX_MEMORY_TYPES;
        for (uint32_t t = 0; t < type_count; t++) {
            uint32_t h = mem.memoryTypes[t].heapIndex;
            if (h < heap_count && (mem.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
                info.device_local_type_mask |= (1U << t);
            }
        }

        if (!info.is_cpu && info.max_device_local_heap_bytes > 0) {
            vgpu_set_known_real_total_memory(info.max_device_local_heap_bytes);
        }
    }

    pthread_mutex_lock(&g_vk_lock);
    int slot = -1;
    for (int i = 0; i < VK_MAX_PHYSDEVS; i++) {
        if (g_vk_physdevs[i].in_use && g_vk_physdevs[i].phys_dev == phys_dev &&
            g_vk_physdevs[i].instance_key == inst->dispatch_key) {
            slot = i;
            break;
        }
        if (!g_vk_physdevs[i].in_use && slot < 0) {
            slot = i;
        }
    }
    if (slot >= 0) {
        info.in_use = true;
        g_vk_physdevs[slot] = info;
    }
    pthread_mutex_unlock(&g_vk_lock);

    return info;
}

static void clamp_memory_properties(const vk_physdev_cache_t *pd, VkPhysicalDeviceMemoryProperties *props,
                                    VkPhysicalDeviceMemoryBudgetPropertiesEXT *budget) {
    if (!vgpu_is_enabled() || pd->is_cpu || props == NULL) {
        return;
    }

    uint64_t real_total = pd->max_device_local_heap_bytes;
    uint32_t heap_count = props->memoryHeapCount;
    if (heap_count > VK_MAX_MEMORY_HEAPS) heap_count = VK_MAX_MEMORY_HEAPS;

    for (uint32_t i = 0; i < heap_count; i++) {
        if ((props->memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0 &&
            props->memoryHeaps[i].size > real_total) {
            real_total = props->memoryHeaps[i].size;
        }
    }

    uint64_t limit = vgpu_effective_memory_limit(real_total);
    if (limit == 0) {
        return;
    }
    uint64_t used = vgpu_current_used_bytes();

    for (uint32_t i = 0; i < heap_count; i++) {
        if ((props->memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0) {
            continue;
        }
        uint64_t orig_size = props->memoryHeaps[i].size;
        bool is_primary_heap = (real_total == 0) || (orig_size >= real_total / 2ULL);
        if (props->memoryHeaps[i].size > limit) {
            props->memoryHeaps[i].size = limit;
        }
        if (budget != NULL) {
            uint64_t heap_cap = props->memoryHeaps[i].size;
            uint64_t heap_used = is_primary_heap ? used : budget->heapUsage[i];
            if (heap_used > heap_cap) {
                heap_used = heap_cap;
            }
            uint64_t vfree = heap_cap - heap_used;
            uint64_t vbudget = heap_cap;
            if (budget->heapBudget[i] > 0) {
                /* Preserve real host VRAM pressure whenever tighter than container quota */
                uint64_t real_avail = (budget->heapBudget[i] > budget->heapUsage[i])
                                          ? (budget->heapBudget[i] - budget->heapUsage[i])
                                          : 0;
                if (real_avail < vfree) {
                    vbudget = vgpu_add_sat(heap_used, real_avail);
                }
            }
            if (vbudget > heap_cap) {
                vbudget = heap_cap;
            }
            budget->heapBudget[i] = vbudget;
            budget->heapUsage[i] = (heap_used <= vbudget) ? heap_used : vbudget;
        }
    }
}

/* -------------------------------------------------------------------------
 * Intercepted Vulkan commands
 * ------------------------------------------------------------------------- */

static VkResult beta9_vkCreateInstance(const void *pCreateInfo, const void *pAllocator, VkInstance *pInstance) {
    vgpu_ensure_init();
    if (pCreateInfo == NULL || pInstance == NULL) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    VkLayerInstanceCreateInfo *chain = (VkLayerInstanceCreateInfo *)((const VkBaseInStructure *)pCreateInfo)->pNext;
    while (chain != NULL &&
           !(chain->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO && chain->function == VK_LAYER_LINK_INFO)) {
        chain = (VkLayerInstanceCreateInfo *)chain->pNext;
    }
    if (chain == NULL || chain->u.pLayerInfo == NULL) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    PFN_vkGetInstanceProcAddr next_gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

    PFN_vkCreateInstance create_fn = (PFN_vkCreateInstance)next_gipa(NULL, "vkCreateInstance");
    if (create_fn == NULL) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    VkResult res = create_fn(pCreateInfo, pAllocator, pInstance);
    if (res != VK_SUCCESS || *pInstance == NULL) {
        return res;
    }

    VkInstance inst = *pInstance;
    vk_instance_entry_t entry;
    memset(&entry, 0, sizeof(entry));
    entry.in_use = true;
    entry.dispatch_key = vk_dispatch_key(inst);
    entry.instance = inst;
    entry.next_gipa = next_gipa;
    entry.DestroyInstance = (PFN_vkDestroyInstance)next_gipa(inst, "vkDestroyInstance");
    entry.GetPhysicalDeviceProperties = (PFN_vkGetPhysicalDeviceProperties)next_gipa(inst, "vkGetPhysicalDeviceProperties");
    entry.GetPhysicalDeviceMemoryProperties = (PFN_vkGetPhysicalDeviceMemoryProperties)next_gipa(inst, "vkGetPhysicalDeviceMemoryProperties");
    entry.GetPhysicalDeviceMemoryProperties2 = (PFN_vkGetPhysicalDeviceMemoryProperties2)next_gipa(inst, "vkGetPhysicalDeviceMemoryProperties2");
    entry.GetPhysicalDeviceMemoryProperties2KHR = (PFN_vkGetPhysicalDeviceMemoryProperties2)next_gipa(inst, "vkGetPhysicalDeviceMemoryProperties2KHR");

    bool stored = false;
    pthread_mutex_lock(&g_vk_lock);
    for (int i = 0; i < VK_MAX_INSTANCES; i++) {
        if (!g_vk_instances[i].in_use || g_vk_instances[i].dispatch_key == entry.dispatch_key) {
            g_vk_instances[i] = entry;
            stored = true;
            break;
        }
    }
    pthread_mutex_unlock(&g_vk_lock);
    if (!stored) {
        if (entry.DestroyInstance != NULL) {
            entry.DestroyInstance(inst, pAllocator);
        }
        *pInstance = NULL;
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    return res;
}

static void beta9_vkDestroyInstance(VkInstance instance, const void *pAllocator) {
    if (instance == NULL) {
        return;
    }
    vk_instance_entry_t entry;
    bool ok = get_instance_entry(instance, &entry);
    /* Capture dispatch key and remove entries BEFORE destroying instance (avoids UAF & key-reuse race) */
    void *key = ok ? entry.dispatch_key : vk_dispatch_key(instance);

    pthread_mutex_lock(&g_vk_lock);
    vk_instance_entry_t *e = find_instance_locked(key);
    if (e != NULL) {
        e->in_use = false;
    }
    for (int i = 0; i < VK_MAX_PHYSDEVS; i++) {
        if (g_vk_physdevs[i].in_use && g_vk_physdevs[i].instance_key == key) {
            g_vk_physdevs[i].in_use = false;
        }
    }
    pthread_mutex_unlock(&g_vk_lock);

    if (ok && entry.DestroyInstance != NULL) {
        entry.DestroyInstance(instance, pAllocator);
    }
}

static void beta9_vkGetPhysicalDeviceMemoryProperties(VkPhysicalDevice physicalDevice,
                                                      VkPhysicalDeviceMemoryProperties *pMemoryProperties) {
    vgpu_ensure_init();
    vk_instance_entry_t inst;
    if (!get_instance_entry(physicalDevice, &inst) || inst.GetPhysicalDeviceMemoryProperties == NULL) {
        return;
    }
    inst.GetPhysicalDeviceMemoryProperties(physicalDevice, pMemoryProperties);
    vk_physdev_cache_t pd = inspect_physical_device(&inst, physicalDevice);
    clamp_memory_properties(&pd, pMemoryProperties, NULL);
}

static void beta9_vkGetPhysicalDeviceMemoryProperties2_common(VkPhysicalDevice physicalDevice,
                                                              VkPhysicalDeviceMemoryProperties2 *pMemoryProperties,
                                                              bool khr) {
    vgpu_ensure_init();
    vk_instance_entry_t inst;
    if (!get_instance_entry(physicalDevice, &inst)) {
        return;
    }
    PFN_vkGetPhysicalDeviceMemoryProperties2 fn = khr ? inst.GetPhysicalDeviceMemoryProperties2KHR
                                                      : inst.GetPhysicalDeviceMemoryProperties2;
    if (fn == NULL) {
        fn = inst.GetPhysicalDeviceMemoryProperties2 ? inst.GetPhysicalDeviceMemoryProperties2
                                                     : inst.GetPhysicalDeviceMemoryProperties2KHR;
    }
    if (fn == NULL || pMemoryProperties == NULL) {
        return;
    }
    fn(physicalDevice, pMemoryProperties);

    VkPhysicalDeviceMemoryBudgetPropertiesEXT *budget = NULL;
    VkBaseOutStructure *next = (VkBaseOutStructure *)pMemoryProperties->pNext;
    while (next != NULL) {
        if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT) {
            budget = (VkPhysicalDeviceMemoryBudgetPropertiesEXT *)next;
            break;
        }
        next = next->pNext;
    }

    vk_physdev_cache_t pd = inspect_physical_device(&inst, physicalDevice);
    clamp_memory_properties(&pd, &pMemoryProperties->memoryProperties, budget);
}

static void beta9_vkGetPhysicalDeviceMemoryProperties2(VkPhysicalDevice physicalDevice,
                                                       VkPhysicalDeviceMemoryProperties2 *pMemoryProperties) {
    beta9_vkGetPhysicalDeviceMemoryProperties2_common(physicalDevice, pMemoryProperties, false);
}

static void beta9_vkGetPhysicalDeviceMemoryProperties2KHR(VkPhysicalDevice physicalDevice,
                                                          VkPhysicalDeviceMemoryProperties2 *pMemoryProperties) {
    beta9_vkGetPhysicalDeviceMemoryProperties2_common(physicalDevice, pMemoryProperties, true);
}

static VkResult beta9_vkCreateDevice(VkPhysicalDevice physicalDevice, const void *pCreateInfo,
                                     const void *pAllocator, VkDevice *pDevice) {
    vgpu_ensure_init();
    if (pCreateInfo == NULL || pDevice == NULL) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    VkLayerDeviceCreateInfo *chain = (VkLayerDeviceCreateInfo *)((const VkBaseInStructure *)pCreateInfo)->pNext;
    while (chain != NULL &&
           !(chain->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO && chain->function == VK_LAYER_LINK_INFO)) {
        chain = (VkLayerDeviceCreateInfo *)chain->pNext;
    }
    if (chain == NULL || chain->u.pLayerInfo == NULL) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    PFN_vkGetInstanceProcAddr next_gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr next_gdpa = chain->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

    vk_instance_entry_t inst;
    vk_physdev_cache_t pd;
    memset(&inst, 0, sizeof(inst));
    memset(&pd, 0, sizeof(pd));
    bool has_inst = get_instance_entry(physicalDevice, &inst);
    if (has_inst) {
        pd = inspect_physical_device(&inst, physicalDevice);
    }

    /* Pass actual VkInstance to next_gipa per Vulkan spec for stacked layers */
    PFN_vkCreateDevice create_fn = (PFN_vkCreateDevice)next_gipa(has_inst ? inst.instance : NULL, "vkCreateDevice");
    if (create_fn == NULL && has_inst) {
        create_fn = (PFN_vkCreateDevice)next_gipa(NULL, "vkCreateDevice");
    }
    if (create_fn == NULL) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    VkResult res = create_fn(physicalDevice, pCreateInfo, pAllocator, pDevice);
    if (res != VK_SUCCESS || *pDevice == NULL) {
        return res;
    }

    VkDevice dev = *pDevice;
    vk_device_entry_t entry;
    memset(&entry, 0, sizeof(entry));
    entry.in_use = true;
    entry.dispatch_key = vk_dispatch_key(dev);
    entry.device = dev;
    entry.is_cpu = pd.is_cpu;
    entry.device_local_type_mask = pd.device_local_type_mask;
    entry.max_device_local_heap_bytes = pd.max_device_local_heap_bytes;
    entry.next_gdpa = next_gdpa;
    entry.DestroyDevice = (PFN_vkDestroyDevice)next_gdpa(dev, "vkDestroyDevice");
    entry.AllocateMemory = (PFN_vkAllocateMemory)next_gdpa(dev, "vkAllocateMemory");
    entry.FreeMemory = (PFN_vkFreeMemory)next_gdpa(dev, "vkFreeMemory");
    entry.QueueWaitIdle = (PFN_vkQueueWaitIdle)next_gdpa(dev, "vkQueueWaitIdle");
    entry.QueuePresentKHR = (PFN_vkQueuePresentKHR)next_gdpa(dev, "vkQueuePresentKHR");

    bool stored = false;
    pthread_mutex_lock(&g_vk_lock);
    for (int i = 0; i < VK_MAX_DEVICES; i++) {
        if (!g_vk_devices[i].in_use || g_vk_devices[i].dispatch_key == entry.dispatch_key) {
            g_vk_devices[i] = entry;
            stored = true;
            break;
        }
    }
    pthread_mutex_unlock(&g_vk_lock);
    if (!stored) {
        if (entry.DestroyDevice != NULL) {
            entry.DestroyDevice(dev, pAllocator);
        }
        *pDevice = NULL;
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }

    vgpu_log("vkCreateDevice: dev=%p is_cpu=%d dev_local_mask=0x%x max_heap=%" PRIu64,
             dev, pd.is_cpu ? 1 : 0, pd.device_local_type_mask, pd.max_device_local_heap_bytes);
    return res;
}

static void beta9_vkDestroyDevice(VkDevice device, const void *pAllocator) {
    if (device == NULL) {
        return;
    }
    vk_device_entry_t entry;
    bool ok = get_device_entry(device, &entry);
    /* Capture dispatch key and remove entry BEFORE destroying device (avoids UAF & key-reuse race) */
    void *key = ok ? entry.dispatch_key : vk_dispatch_key(device);

    vgpu_release_by_owner((uint64_t)(uintptr_t)device, VGPU_KIND_VULKAN);

    pthread_mutex_lock(&g_vk_lock);
    vk_device_entry_t *e = find_device_locked(key);
    if (e != NULL) {
        e->in_use = false;
    }
    pthread_mutex_unlock(&g_vk_lock);

    if (ok && entry.DestroyDevice != NULL) {
        entry.DestroyDevice(device, pAllocator);
    }
}

static bool vk_is_external_memory_import(const VkMemoryAllocateInfo *info) {
    const VkBaseInStructure *next = (const VkBaseInStructure *)info->pNext;
    while (next != NULL) {
        if (next->sType == VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR) {
            const VkImportMemoryFdInfoKHR *imp = (const VkImportMemoryFdInfoKHR *)next;
            /* Per VK_KHR_external_memory_fd spec, handleType == 0 means the struct is ignored */
            if (imp->handleType != 0 && imp->fd >= 0) {
                return true;
            }
        }
        next = next->pNext;
    }
    return false;
}

static VkResult beta9_vkAllocateMemory(VkDevice device, const VkMemoryAllocateInfo *pAllocateInfo,
                                       const void *pAllocator, VkDeviceMemory *pMemory) {
    vgpu_ensure_init();
    vk_device_entry_t entry;
    if (!get_device_entry(device, &entry) || entry.AllocateMemory == NULL) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    bool charge = false;
    uint64_t bytes = 0;
    if (vgpu_is_enabled() && !entry.is_cpu && pAllocateInfo != NULL &&
        pAllocateInfo->allocationSize > 0 && !vk_is_external_memory_import(pAllocateInfo)) {
        uint32_t mt = pAllocateInfo->memoryTypeIndex;
        if (mt < VK_MAX_MEMORY_TYPES && ((entry.device_local_type_mask & (1U << mt)) != 0)) {
            charge = true;
            bytes = (uint64_t)pAllocateInfo->allocationSize;
            if (entry.max_device_local_heap_bytes > 0) {
                vgpu_set_known_real_total_memory(entry.max_device_local_heap_bytes);
            }
            if (!vgpu_reserve_memory(bytes)) {
                return VK_ERROR_OUT_OF_DEVICE_MEMORY;
            }
        }
    }

    VkResult res = entry.AllocateMemory(device, pAllocateInfo, pAllocator, pMemory);
    if (res != VK_SUCCESS) {
        if (charge) {
            vgpu_rollback_memory(bytes);
        }
        return res;
    }
    if (charge && pMemory != NULL && *pMemory != 0) {
        if (!vgpu_record_allocation(vk_mem_key(device, *pMemory), (uint64_t)(uintptr_t)device,
                                    bytes, VGPU_KIND_VULKAN)) {
            if (entry.FreeMemory != NULL) {
                entry.FreeMemory(device, *pMemory, pAllocator);
            }
            *pMemory = 0;
            vgpu_rollback_memory(bytes);
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
    }
    return res;
}

static void beta9_vkFreeMemory(VkDevice device, VkDeviceMemory memory, const void *pAllocator) {
    vgpu_ensure_init();
    /* Remove accounting BEFORE driver free to prevent multi-threaded handle-reuse races */
    if (memory != 0) {
        (void)vgpu_release_allocation(vk_mem_key(device, memory), (uint64_t)(uintptr_t)device,
                                      VGPU_KIND_VULKAN);
    }
    vk_device_entry_t entry;
    if (get_device_entry(device, &entry) && entry.FreeMemory != NULL) {
        entry.FreeMemory(device, memory, pAllocator);
    }
}

/*
 * Only pace at vkQueuePresentKHR (frame boundary) when opt-in compute throttling
 * is enabled (sm_limit < 100). Never call vkQueueWaitIdle inside vkQueueSubmit*
 * where a timeline semaphore signaled later on the same thread would deadlock.
 */
static VkResult beta9_vkQueuePresentKHR(VkQueue queue, const void *pPresentInfo) {
    vgpu_ensure_init();
    vk_device_entry_t entry;
    if (!get_device_entry(queue, &entry) || entry.QueuePresentKHR == NULL) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    uint64_t t0 = 0;
    bool pace = vgpu_is_enabled() && !entry.is_cpu && vgpu_sm_limit_percent() < 100;
    if (pace) {
        t0 = vgpu_monotonic_ns();
    }
    VkResult res = entry.QueuePresentKHR(queue, pPresentInfo);
    if (pace && res == VK_SUCCESS) {
        if (vgpu_throttle_should_sample(4, 2, 2, VGPU_SM_SYNC_INTERVAL_NS) && entry.QueueWaitIdle != NULL) {
            entry.QueueWaitIdle(queue);
            uint64_t t1 = vgpu_monotonic_ns();
            if (t1 > t0) {
                vgpu_throttle_account_busy(t1 - t0, VGPU_GFX_MAX_SLEEP_NS);
            }
        }
    }
    return res;
}

/* -------------------------------------------------------------------------
 * Official Vulkan Layer entry points
 * ------------------------------------------------------------------------- */

VGPU_API PFN_vkVoidFunction beta9_vkGetDeviceProcAddr(VkDevice device, const char *pName) {
    if (pName == NULL) {
        return NULL;
    }
    if (strcmp(pName, "vkGetDeviceProcAddr") == 0) return (PFN_vkVoidFunction)beta9_vkGetDeviceProcAddr;

    vk_device_entry_t entry;
    bool has_dev = (device != NULL && get_device_entry(device, &entry));
    if (has_dev) {
        if (strcmp(pName, "vkDestroyDevice") == 0) return (PFN_vkVoidFunction)beta9_vkDestroyDevice;
        if (strcmp(pName, "vkAllocateMemory") == 0) return (PFN_vkVoidFunction)beta9_vkAllocateMemory;
        if (strcmp(pName, "vkFreeMemory") == 0) return (PFN_vkVoidFunction)beta9_vkFreeMemory;
        if (strcmp(pName, "vkQueuePresentKHR") == 0) {
            return entry.QueuePresentKHR ? (PFN_vkVoidFunction)beta9_vkQueuePresentKHR : NULL;
        }
        if (entry.next_gdpa != NULL) {
            return entry.next_gdpa(device, pName);
        }
    }
    return NULL;
}

VGPU_API PFN_vkVoidFunction beta9_vkGetInstanceProcAddr(VkInstance instance, const char *pName) {
    if (pName == NULL) {
        return NULL;
    }
    /* Global commands valid with instance == NULL per Vulkan spec */
    if (strcmp(pName, "vkGetInstanceProcAddr") == 0) return (PFN_vkVoidFunction)beta9_vkGetInstanceProcAddr;
    if (strcmp(pName, "vkCreateInstance") == 0) return (PFN_vkVoidFunction)beta9_vkCreateInstance;
    if (instance == NULL) {
        return NULL;
    }

    vk_instance_entry_t entry;
    bool has_inst = get_instance_entry(instance, &entry);
    if (!has_inst) {
        return NULL;
    }

    if (strcmp(pName, "vkDestroyInstance") == 0) return (PFN_vkVoidFunction)beta9_vkDestroyInstance;
    if (strcmp(pName, "vkGetPhysicalDeviceMemoryProperties") == 0) return (PFN_vkVoidFunction)beta9_vkGetPhysicalDeviceMemoryProperties;
    if (strcmp(pName, "vkGetPhysicalDeviceMemoryProperties2") == 0) {
        return entry.GetPhysicalDeviceMemoryProperties2 ? (PFN_vkVoidFunction)beta9_vkGetPhysicalDeviceMemoryProperties2 : NULL;
    }
    if (strcmp(pName, "vkGetPhysicalDeviceMemoryProperties2KHR") == 0) {
        return entry.GetPhysicalDeviceMemoryProperties2KHR ? (PFN_vkVoidFunction)beta9_vkGetPhysicalDeviceMemoryProperties2KHR : NULL;
    }
    if (strcmp(pName, "vkCreateDevice") == 0) return (PFN_vkVoidFunction)beta9_vkCreateDevice;

    /* Device-level commands queried via vkGetInstanceProcAddr */
    if (strcmp(pName, "vkGetDeviceProcAddr") == 0) return (PFN_vkVoidFunction)beta9_vkGetDeviceProcAddr;
    if (strcmp(pName, "vkDestroyDevice") == 0) return (PFN_vkVoidFunction)beta9_vkDestroyDevice;
    if (strcmp(pName, "vkAllocateMemory") == 0) return (PFN_vkVoidFunction)beta9_vkAllocateMemory;
    if (strcmp(pName, "vkFreeMemory") == 0) return (PFN_vkVoidFunction)beta9_vkFreeMemory;
    if (strcmp(pName, "vkQueuePresentKHR") == 0) {
        if (entry.next_gipa != NULL && entry.next_gipa(instance, pName) != NULL) {
            return (PFN_vkVoidFunction)beta9_vkQueuePresentKHR;
        }
        return NULL;
    }

    if (entry.next_gipa != NULL) {
        return entry.next_gipa(instance, pName);
    }
    return NULL;
}

VGPU_API VkResult vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface *pVersionStruct) {
    if (pVersionStruct == NULL || pVersionStruct->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pVersionStruct->loaderLayerInterfaceVersion > 2) {
        pVersionStruct->loaderLayerInterfaceVersion = 2;
    }
    pVersionStruct->pfnGetInstanceProcAddr = beta9_vkGetInstanceProcAddr;
    pVersionStruct->pfnGetDeviceProcAddr = beta9_vkGetDeviceProcAddr;
    pVersionStruct->pfnGetPhysicalDeviceProcAddr = NULL;
    return VK_SUCCESS;
}
