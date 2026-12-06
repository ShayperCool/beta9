/*
 * Live Vulkan + OpenGL/EGL multi-container GPU sharing test harness.
 * Uses dlopen (zero compile-time dependency on Vulkan/GL dev headers) so it runs
 * identically on host and inside minimal Ubuntu/Debian GPU containers.
 */

#define _GNU_SOURCE

#include <dlfcn.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int parse_int(const char *s) {
    int v = 0;
    for (; s && *s >= '0' && *s <= '9'; s++) {
        v = v * 10 + (*s - '0');
    }
    return v;
}

/* =========================================================================
 * Minimal Vulkan ABI declarations for testing
 * ========================================================================= */

typedef int32_t VkResult;
typedef uint32_t VkFlags;
typedef uint64_t VkDeviceSize;
typedef int32_t VkStructureType;
typedef void *VkInstance;
typedef void *VkPhysicalDevice;
typedef void *VkDevice;
typedef void *VkQueue;
typedef void *VkCommandBuffer;
typedef uint64_t VkDeviceMemory;
typedef uint64_t VkBuffer;
typedef uint64_t VkCommandPool;
typedef uint64_t VkFence;

#define VK_SUCCESS 0
#define VK_ERROR_OUT_OF_DEVICE_MEMORY (-2)
#define VK_MAX_MEMORY_TYPES 32U
#define VK_MAX_MEMORY_HEAPS 16U
#define VK_MEMORY_HEAP_DEVICE_LOCAL_BIT 0x00000001U
#define VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT 0x00000001U
#define VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU 2U
#define VK_PHYSICAL_DEVICE_TYPE_CPU 4U

#define VK_STRUCTURE_TYPE_APPLICATION_INFO 0
#define VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO 1
#define VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO 2
#define VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO 3
#define VK_STRUCTURE_TYPE_SUBMIT_INFO 4
#define VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO 5
#define VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO 12
#define VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO 39
#define VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO 40
#define VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO 42
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2 1000059006
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT 1000237000

#define VK_BUFFER_USAGE_TRANSFER_DST_BIT 0x00000002U

typedef struct {
    VkStructureType sType;
    const void *pNext;
    const char *pApplicationName;
    uint32_t applicationVersion;
    const char *pEngineName;
    uint32_t engineVersion;
    uint32_t apiVersion;
} VkApplicationInfo;

typedef struct {
    VkStructureType sType;
    const void *pNext;
    VkFlags flags;
    const VkApplicationInfo *pApplicationInfo;
    uint32_t enabledLayerCount;
    const char *const *ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char *const *ppEnabledExtensionNames;
} VkInstanceCreateInfo;

typedef struct {
    VkStructureType sType;
    const void *pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
    uint32_t queueCount;
    const float *pQueuePriorities;
} VkDeviceQueueCreateInfo;

typedef struct {
    VkStructureType sType;
    const void *pNext;
    VkFlags flags;
    uint32_t queueCreateInfoCount;
    const VkDeviceQueueCreateInfo *pQueueCreateInfos;
    uint32_t enabledLayerCount;
    const char *const *ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char *const *ppEnabledExtensionNames;
    const void *pEnabledFeatures;
} VkDeviceCreateInfo;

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
    VkFlags flags;
    VkDeviceSize size;
    VkFlags usage;
    int32_t sharingMode;
    uint32_t queueFamilyIndexCount;
    const uint32_t *pQueueFamilyIndices;
} VkBufferCreateInfo;

typedef struct {
    VkDeviceSize size;
    VkDeviceSize alignment;
    uint32_t memoryTypeBits;
} VkMemoryRequirements;

typedef struct {
    VkStructureType sType;
    const void *pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
} VkCommandPoolCreateInfo;

typedef struct {
    VkStructureType sType;
    const void *pNext;
    VkCommandPool commandPool;
    int32_t level;
    uint32_t commandBufferCount;
} VkCommandBufferAllocateInfo;

typedef struct {
    VkStructureType sType;
    const void *pNext;
    VkFlags flags;
    const void *pInheritanceInfo;
} VkCommandBufferBeginInfo;

typedef struct {
    VkStructureType sType;
    const void *pNext;
    uint32_t waitSemaphoreCount;
    const uint64_t *pWaitSemaphores;
    const VkFlags *pWaitDstStageMask;
    uint32_t commandBufferCount;
    const VkCommandBuffer *pCommandBuffers;
    uint32_t signalSemaphoreCount;
    const uint64_t *pSignalSemaphores;
} VkSubmitInfo;

typedef union {
    struct {
        uint32_t apiVersion;
        uint32_t driverVersion;
        uint32_t vendorID;
        uint32_t deviceID;
        uint32_t deviceType;
        char deviceName[256];
    } head;
    uint8_t raw[4096];
} VkPhysPropsBuf;

typedef void *(*pfn_vkGetInstanceProcAddr)(VkInstance, const char *);
typedef VkResult (*pfn_vkCreateInstance)(const VkInstanceCreateInfo *, const void *, VkInstance *);
typedef void (*pfn_vkDestroyInstance)(VkInstance, const void *);
typedef VkResult (*pfn_vkEnumeratePhysicalDevices)(VkInstance, uint32_t *, VkPhysicalDevice *);
typedef void (*pfn_vkGetPhysicalDeviceProperties)(VkPhysicalDevice, void *);
typedef void (*pfn_vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties *);
typedef void (*pfn_vkGetPhysicalDeviceMemoryProperties2)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties2 *);
typedef VkResult (*pfn_vkCreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo *, const void *, VkDevice *);
typedef void (*pfn_vkDestroyDevice)(VkDevice, const void *);
typedef VkResult (*pfn_vkAllocateMemory)(VkDevice, const VkMemoryAllocateInfo *, const void *, VkDeviceMemory *);
typedef void (*pfn_vkFreeMemory)(VkDevice, VkDeviceMemory, const void *);
typedef void (*pfn_vkGetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue *);
typedef VkResult (*pfn_vkCreateBuffer)(VkDevice, const VkBufferCreateInfo *, const void *, VkBuffer *);
typedef void (*pfn_vkDestroyBuffer)(VkDevice, VkBuffer, const void *);
typedef void (*pfn_vkGetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements *);
typedef VkResult (*pfn_vkBindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
typedef VkResult (*pfn_vkCreateCommandPool)(VkDevice, const VkCommandPoolCreateInfo *, const void *, VkCommandPool *);
typedef void (*pfn_vkDestroyCommandPool)(VkDevice, VkCommandPool, const void *);
typedef VkResult (*pfn_vkAllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo *, VkCommandBuffer *);
typedef VkResult (*pfn_vkBeginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo *);
typedef VkResult (*pfn_vkEndCommandBuffer)(VkCommandBuffer);
typedef void (*pfn_vkCmdFillBuffer)(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, uint32_t);
typedef VkResult (*pfn_vkQueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo *, VkFence);
typedef VkResult (*pfn_vkQueueWaitIdle)(VkQueue);

static int vk_pick_gpu(void *vklib, VkInstance *out_inst, VkPhysicalDevice *out_pd,
                       VkDevice *out_dev, uint32_t *out_dev_local_type,
                       pfn_vkGetInstanceProcAddr *out_gipa) {
    pfn_vkGetInstanceProcAddr gipa = (pfn_vkGetInstanceProcAddr)dlsym(vklib, "vkGetInstanceProcAddr");
    if (!gipa) {
        fprintf(stderr, "FAIL: missing vkGetInstanceProcAddr\n");
        return 1;
    }
    pfn_vkCreateInstance pCreateInstance = (pfn_vkCreateInstance)gipa(NULL, "vkCreateInstance");
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "beta9-vgpu-test",
        .apiVersion = (1U << 22) | (1U << 12), /* Vulkan 1.1 */
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance inst = NULL;
    VkResult r = pCreateInstance(&ici, NULL, &inst);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "FAIL: vkCreateInstance=%d\n", r);
        return 1;
    }

    pfn_vkEnumeratePhysicalDevices pEnum = (pfn_vkEnumeratePhysicalDevices)gipa(inst, "vkEnumeratePhysicalDevices");
    pfn_vkGetPhysicalDeviceProperties pProps = (pfn_vkGetPhysicalDeviceProperties)gipa(inst, "vkGetPhysicalDeviceProperties");
    pfn_vkGetPhysicalDeviceMemoryProperties pMemProps = (pfn_vkGetPhysicalDeviceMemoryProperties)gipa(inst, "vkGetPhysicalDeviceMemoryProperties");
    pfn_vkCreateDevice pCreateDev = (pfn_vkCreateDevice)gipa(inst, "vkCreateDevice");

    uint32_t count = 16;
    VkPhysicalDevice pds[16];
    r = pEnum(inst, &count, pds);
    if (r != VK_SUCCESS || count == 0) {
        fprintf(stderr, "FAIL: vkEnumeratePhysicalDevices r=%d count=%u\n", r, count);
        return 1;
    }

    VkPhysicalDevice chosen = NULL;
    for (uint32_t i = 0; i < count; i++) {
        VkPhysPropsBuf pb;
        memset(&pb, 0, sizeof(pb));
        pProps(pds[i], &pb);
        if (pb.head.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU) {
            chosen = pds[i];
            printf("[vulkan] physical device: %s (vendor=0x%x type=%u)\n",
                   pb.head.deviceName, pb.head.vendorID, pb.head.deviceType);
            break;
        }
    }
    if (!chosen) {
        fprintf(stderr, "FAIL: no hardware Vulkan GPU found\n");
        return 1;
    }

    VkPhysicalDeviceMemoryProperties mp;
    memset(&mp, 0, sizeof(mp));
    pMemProps(chosen, &mp);

    uint32_t dev_local_type = UINT32_MAX;
    uint64_t best_heap_size = 0;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        uint32_t hi = mp.memoryTypes[i].heapIndex;
        if ((mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
            (mp.memoryHeaps[hi].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
            mp.memoryHeaps[hi].size > best_heap_size) {
            best_heap_size = mp.memoryHeaps[hi].size;
            dev_local_type = i;
        }
    }
    if (dev_local_type == UINT32_MAX) {
        fprintf(stderr, "FAIL: no DEVICE_LOCAL memory type\n");
        return 1;
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
    };
    VkDevice dev = NULL;
    r = pCreateDev(chosen, &dci, NULL, &dev);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "FAIL: vkCreateDevice=%d\n", r);
        return 1;
    }

    *out_inst = inst;
    *out_pd = chosen;
    *out_dev = dev;
    *out_dev_local_type = dev_local_type;
    *out_gipa = gipa;
    return 0;
}

static int run_vulkan_test(int id, int hold_ms, uint64_t alloc_mb) {
    void *vklib = dlopen("libvulkan.so.1", RTLD_NOW);
    if (!vklib) {
        fprintf(stderr, "FAIL: dlopen libvulkan.so.1: %s\n", dlerror());
        return 1;
    }
    VkInstance inst = NULL;
    VkPhysicalDevice pd = NULL;
    VkDevice dev = NULL;
    uint32_t mem_type = 0;
    pfn_vkGetInstanceProcAddr gipa = NULL;
    if (vk_pick_gpu(vklib, &inst, &pd, &dev, &mem_type, &gipa) != 0) {
        return 1;
    }

    pfn_vkGetPhysicalDeviceMemoryProperties2 pMemProps2 =
        (pfn_vkGetPhysicalDeviceMemoryProperties2)gipa(inst, "vkGetPhysicalDeviceMemoryProperties2");
    pfn_vkAllocateMemory pAlloc = (pfn_vkAllocateMemory)gipa(inst, "vkAllocateMemory");
    pfn_vkFreeMemory pFree = (pfn_vkFreeMemory)gipa(inst, "vkFreeMemory");
    pfn_vkDestroyDevice pDestroyDev = (pfn_vkDestroyDevice)gipa(inst, "vkDestroyDevice");
    pfn_vkDestroyInstance pDestroyInst = (pfn_vkDestroyInstance)gipa(inst, "vkDestroyInstance");

    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget;
    memset(&budget, 0, sizeof(budget));
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 mp2;
    memset(&mp2, 0, sizeof(mp2));
    mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    mp2.pNext = &budget;
    pMemProps2(pd, &mp2);

    uint64_t heap0_mb = mp2.memoryProperties.memoryHeaps[0].size / (1024ULL * 1024ULL);
    uint64_t budget0_mb = budget.heapBudget[0] / (1024ULL * 1024ULL);
    printf("[vk-%d] heap0 size=%" PRIu64 " MiB, budget=%" PRIu64 " MiB, usage=%" PRIu64 " MiB\n",
           id, heap0_mb, budget0_mb, (uint64_t)(budget.heapUsage[0] / (1024ULL * 1024ULL)));

    if (heap0_mb > 2200) {
        fprintf(stderr, "FAIL: [vk-%d] expected virtualized Vulkan heap <= 2200 MiB, got %" PRIu64 " MiB\n", id, heap0_mb);
        return 1;
    }

    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = alloc_mb * 1024ULL * 1024ULL,
        .memoryTypeIndex = mem_type,
    };
    VkDeviceMemory mem1 = 0;
    VkResult r = pAlloc(dev, &mai, NULL, &mem1);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "FAIL: [vk-%d] vkAllocateMemory(%" PRIu64 " MiB) failed r=%d\n", id, alloc_mb, r);
        return 1;
    }

    /* Check updated EXT budget usage */
    memset(&budget, 0, sizeof(budget));
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    pMemProps2(pd, &mp2);
    printf("[vk-%d] after %" PRIu64 " MiB alloc: EXT usage=%" PRIu64 " MiB / budget=%" PRIu64 " MiB\n",
           id, alloc_mb, (uint64_t)(budget.heapUsage[0] / (1024ULL * 1024ULL)),
           (uint64_t)(budget.heapBudget[0] / (1024ULL * 1024ULL)));

    /* Attempt over-quota allocation -> MUST return VK_ERROR_OUT_OF_DEVICE_MEMORY (-2) */
    VkMemoryAllocateInfo mai_oom = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = 1500ULL * 1024ULL * 1024ULL,
        .memoryTypeIndex = mem_type,
    };
    VkDeviceMemory mem_oom = 0;
    r = pAlloc(dev, &mai_oom, NULL, &mem_oom);
    if (r != VK_ERROR_OUT_OF_DEVICE_MEMORY) {
        fprintf(stderr, "FAIL: [vk-%d] expected VK_ERROR_OUT_OF_DEVICE_MEMORY (-2), got %d\n", id, r);
        return 1;
    }
    printf("[vk-%d] over-quota 1500 MiB cleanly denied with VK_ERROR_OUT_OF_DEVICE_MEMORY\n", id);

    if (hold_ms > 0) {
        usleep((useconds_t)hold_ms * 1000U);
    }

    pFree(dev, mem1, NULL);

    /* Re-allocate after free to verify accounting returned cleanly */
    VkMemoryAllocateInfo mai2 = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = 1400ULL * 1024ULL * 1024ULL,
        .memoryTypeIndex = mem_type,
    };
    VkDeviceMemory mem2 = 0;
    r = pAlloc(dev, &mai2, NULL, &mem2);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "FAIL: [vk-%d] re-alloc 1400 MiB after free failed r=%d\n", id, r);
        return 1;
    }
    /* Deliberately skip pFree(mem2) to verify vkDestroyDevice reclaims tracked allocations */
    pDestroyDev(dev, NULL);
    pDestroyInst(inst, NULL);
    printf("[vk-%d] PASS\n", id);
    return 0;
}

static int run_vulkan_bench(int submits) {
    void *vklib = dlopen("libvulkan.so.1", RTLD_NOW);
    if (!vklib) return 1;
    VkInstance inst = NULL;
    VkPhysicalDevice pd = NULL;
    VkDevice dev = NULL;
    uint32_t mem_type = 0;
    pfn_vkGetInstanceProcAddr gipa = NULL;
    if (vk_pick_gpu(vklib, &inst, &pd, &dev, &mem_type, &gipa) != 0) return 1;

    pfn_vkGetDeviceQueue pGetQueue = (pfn_vkGetDeviceQueue)gipa(inst, "vkGetDeviceQueue");
    pfn_vkCreateBuffer pCreateBuf = (pfn_vkCreateBuffer)gipa(inst, "vkCreateBuffer");
    pfn_vkDestroyBuffer pDestroyBuf = (pfn_vkDestroyBuffer)gipa(inst, "vkDestroyBuffer");
    pfn_vkGetBufferMemoryRequirements pGetBufReq = (pfn_vkGetBufferMemoryRequirements)gipa(inst, "vkGetBufferMemoryRequirements");
    pfn_vkBindBufferMemory pBindBuf = (pfn_vkBindBufferMemory)gipa(inst, "vkBindBufferMemory");
    pfn_vkAllocateMemory pAlloc = (pfn_vkAllocateMemory)gipa(inst, "vkAllocateMemory");
    pfn_vkFreeMemory pFree = (pfn_vkFreeMemory)gipa(inst, "vkFreeMemory");
    pfn_vkCreateCommandPool pCreatePool = (pfn_vkCreateCommandPool)gipa(inst, "vkCreateCommandPool");
    pfn_vkDestroyCommandPool pDestroyPool = (pfn_vkDestroyCommandPool)gipa(inst, "vkDestroyCommandPool");
    pfn_vkAllocateCommandBuffers pAllocCB = (pfn_vkAllocateCommandBuffers)gipa(inst, "vkAllocateCommandBuffers");
    pfn_vkBeginCommandBuffer pBeginCB = (pfn_vkBeginCommandBuffer)gipa(inst, "vkBeginCommandBuffer");
    pfn_vkEndCommandBuffer pEndCB = (pfn_vkEndCommandBuffer)gipa(inst, "vkEndCommandBuffer");
    pfn_vkCmdFillBuffer pFillBuf = (pfn_vkCmdFillBuffer)gipa(inst, "vkCmdFillBuffer");
    pfn_vkQueueSubmit pSubmit = (pfn_vkQueueSubmit)gipa(inst, "vkQueueSubmit");
    pfn_vkQueueWaitIdle pWaitIdle = (pfn_vkQueueWaitIdle)gipa(inst, "vkQueueWaitIdle");
    pfn_vkDestroyDevice pDestroyDev = (pfn_vkDestroyDevice)gipa(inst, "vkDestroyDevice");
    pfn_vkDestroyInstance pDestroyInst = (pfn_vkDestroyInstance)gipa(inst, "vkDestroyInstance");

    VkQueue q = NULL;
    pGetQueue(dev, 0, 0, &q);

    VkDeviceSize buf_size = 256ULL * 1024ULL * 1024ULL; /* 256 MiB */
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = buf_size,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    };
    VkBuffer buf = 0;
    if (pCreateBuf(dev, &bci, NULL, &buf) != VK_SUCCESS) return 1;
    VkMemoryRequirements mr;
    pGetBufReq(dev, buf, &mr);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = mem_type,
    };
    VkDeviceMemory mem = 0;
    if (pAlloc(dev, &mai, NULL, &mem) != VK_SUCCESS) return 1;
    if (pBindBuf(dev, buf, mem, 0) != VK_SUCCESS) return 1;

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = 0,
    };
    VkCommandPool pool = 0;
    if (pCreatePool(dev, &cpci, NULL, &pool) != VK_SUCCESS) return 1;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = 0,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cb = NULL;
    if (pAllocCB(dev, &cbai, &cb) != VK_SUCCESS) return 1;
    VkCommandBufferBeginInfo cbbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    pBeginCB(cb, &cbbi);
    for (int k = 0; k < 8; k++) {
        pFillBuf(cb, buf, 0, buf_size, (uint32_t)(0xCAFE0000U + k));
    }
    pEndCB(cb);

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cb,
    };

    /* Warmup */
    pSubmit(q, 1, &si, 0);
    pWaitIdle(q);

    double t0 = now_sec();
    for (int i = 0; i < submits; i++) {
        if (pSubmit(q, 1, &si, 0) != VK_SUCCESS) return 1;
    }
    pWaitIdle(q);
    double dt = now_sec() - t0;
    printf("VK_ELAPSED_MS=%.1f\n", dt * 1000.0);

    pDestroyPool(dev, pool, NULL);
    pDestroyBuf(dev, buf, NULL);
    pFree(dev, mem, NULL);
    pDestroyDev(dev, NULL);
    pDestroyInst(inst, NULL);
    return 0;
}

/* =========================================================================
 * Minimal Headless EGL + OpenGL ABI declarations for testing
 * ========================================================================= */

typedef void *EGLDisplay;
typedef void *EGLConfig;
typedef void *EGLContext;
typedef void *EGLSurface;
typedef void *EGLDeviceEXT;
typedef int32_t EGLint;
typedef unsigned int EGLenum;
typedef unsigned int EGLBoolean;

typedef unsigned int GLenum;
typedef int GLint;
typedef unsigned int GLuint;
typedef int GLsizei;
typedef ptrdiff_t GLsizeiptr;

#define EGL_NO_DISPLAY ((EGLDisplay)0)
#define EGL_NO_CONTEXT ((EGLContext)0)
#define EGL_NO_SURFACE ((EGLSurface)0)
#define EGL_NONE 0x3038
#define EGL_SURFACE_TYPE 0x3033
#define EGL_PBUFFER_BIT 0x0001
#define EGL_RENDERABLE_TYPE 0x3040
#define EGL_OPENGL_BIT 0x0008
#define EGL_OPENGL_API 0x30A2
#define EGL_PLATFORM_DEVICE_EXT 0x313F

#define GL_NO_ERROR 0x0000U
#define GL_OUT_OF_MEMORY 0x0505U
#define GL_VENDOR 0x1F00U
#define GL_RENDERER 0x1F01U
#define GL_VERSION 0x1F02U
#define GL_ARRAY_BUFFER 0x8892U
#define GL_STATIC_DRAW 0x88E4U
#define GL_TEXTURE_2D 0x0DE1U
#define GL_RGBA8 0x8058U
#define GL_RGBA 0x1908U
#define GL_UNSIGNED_BYTE 0x1401U
#define GL_RENDERBUFFER 0x8D41U
#define GL_GPU_MEMORY_INFO_DEDICATED_VIDMEM_NVX 0x9047U
#define GL_GPU_MEMORY_INFO_CURRENT_AVAILABLE_VIDMEM_NVX 0x9049U

typedef void *(*pfn_eglGetProcAddress)(const char *);
typedef EGLBoolean (*pfn_eglQueryDevicesEXT)(EGLint, EGLDeviceEXT *, EGLint *);
typedef EGLDisplay (*pfn_eglGetPlatformDisplayEXT)(EGLenum, void *, const EGLint *);
typedef EGLBoolean (*pfn_eglInitialize)(EGLDisplay, EGLint *, EGLint *);
typedef EGLBoolean (*pfn_eglChooseConfig)(EGLDisplay, const EGLint *, EGLConfig *, EGLint, EGLint *);
typedef EGLBoolean (*pfn_eglBindAPI)(EGLenum);
typedef EGLContext (*pfn_eglCreateContext)(EGLDisplay, EGLConfig, EGLContext, const EGLint *);
typedef EGLBoolean (*pfn_eglMakeCurrent)(EGLDisplay, EGLSurface, EGLSurface, EGLContext);
typedef EGLBoolean (*pfn_eglDestroyContext)(EGLDisplay, EGLContext);
typedef EGLBoolean (*pfn_eglTerminate)(EGLDisplay);

typedef const unsigned char *(*pfn_glGetString)(GLenum);
typedef GLenum (*pfn_glGetError)(void);
typedef void (*pfn_glGetIntegerv)(GLenum, GLint *);
typedef void (*pfn_glGenBuffers)(GLsizei, GLuint *);
typedef void (*pfn_glBindBuffer)(GLenum, GLuint);
typedef void (*pfn_glBufferData)(GLenum, GLsizeiptr, const void *, GLenum);
typedef void (*pfn_glDeleteBuffers)(GLsizei, const GLuint *);
typedef void (*pfn_glGenTextures)(GLsizei, GLuint *);
typedef void (*pfn_glBindTexture)(GLenum, GLuint);
typedef void (*pfn_glTexImage2D)(GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, const void *);
typedef void (*pfn_glDeleteTextures)(GLsizei, const GLuint *);
typedef void (*pfn_glGenRenderbuffers)(GLsizei, GLuint *);
typedef void (*pfn_glBindRenderbuffer)(GLenum, GLuint);
typedef void (*pfn_glRenderbufferStorage)(GLenum, GLenum, GLsizei, GLsizei);
typedef void (*pfn_glDeleteRenderbuffers)(GLsizei, const GLuint *);
typedef void (*pfn_glFinish)(void);

static int run_gl_test(int id, int hold_ms) {
    void *egllib = dlopen("libEGL.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!egllib) {
        fprintf(stderr, "FAIL: dlopen libEGL.so.1: %s\n", dlerror());
        return 1;
    }
    void *gllib = dlopen("libOpenGL.so.0", RTLD_NOW | RTLD_GLOBAL);
    if (!gllib) gllib = dlopen("libGL.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!gllib) {
        fprintf(stderr, "FAIL: dlopen libOpenGL/libGL: %s\n", dlerror());
        return 1;
    }

    pfn_eglGetProcAddress pEglGPA = (pfn_eglGetProcAddress)dlsym(egllib, "eglGetProcAddress");
    pfn_eglInitialize pEglInit = (pfn_eglInitialize)dlsym(egllib, "eglInitialize");
    pfn_eglChooseConfig pEglChoose = (pfn_eglChooseConfig)dlsym(egllib, "eglChooseConfig");
    pfn_eglBindAPI pEglBindAPI = (pfn_eglBindAPI)dlsym(egllib, "eglBindAPI");
    pfn_eglCreateContext pEglCreateCtx = (pfn_eglCreateContext)dlsym(egllib, "eglCreateContext");
    pfn_eglMakeCurrent pEglMakeCurrent = (pfn_eglMakeCurrent)dlsym(egllib, "eglMakeCurrent");
    pfn_eglDestroyContext pEglDestroyCtx = (pfn_eglDestroyContext)dlsym(egllib, "eglDestroyContext");
    pfn_eglTerminate pEglTerm = (pfn_eglTerminate)dlsym(egllib, "eglTerminate");

    pfn_eglQueryDevicesEXT pQueryDevs = (pfn_eglQueryDevicesEXT)pEglGPA("eglQueryDevicesEXT");
    pfn_eglGetPlatformDisplayEXT pGetPlatDpy = (pfn_eglGetPlatformDisplayEXT)pEglGPA("eglGetPlatformDisplayEXT");
    if (!pQueryDevs || !pGetPlatDpy) {
        fprintf(stderr, "FAIL: missing EGL_EXT_device_enumeration/platform_device\n");
        return 1;
    }

    EGLDeviceEXT devs[8];
    EGLint num_devs = 0;
    if (!pQueryDevs(8, devs, &num_devs) || num_devs == 0) {
        fprintf(stderr, "FAIL: eglQueryDevicesEXT returned 0 devices\n");
        return 1;
    }

    EGLDisplay dpy = EGL_NO_DISPLAY;
    EGLContext ctx = EGL_NO_CONTEXT;
    pfn_glGetString pGlGetString = (pfn_glGetString)dlsym(gllib, "glGetString");

    for (EGLint i = 0; i < num_devs; i++) {
        EGLDisplay cand = pGetPlatDpy(EGL_PLATFORM_DEVICE_EXT, devs[i], NULL);
        if (cand == EGL_NO_DISPLAY) continue;
        EGLint maj = 0, min = 0;
        if (!pEglInit(cand, &maj, &min)) continue;
        pEglBindAPI(EGL_OPENGL_API);
        EGLint cfg_attr[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE};
        EGLConfig cfg = NULL;
        EGLint ncfg = 0;
        if (!pEglChoose(cand, cfg_attr, &cfg, 1, &ncfg) || ncfg == 0) {
            pEglTerm(cand);
            continue;
        }
        EGLContext c = pEglCreateCtx(cand, cfg, EGL_NO_CONTEXT, NULL);
        if (c == EGL_NO_CONTEXT || !pEglMakeCurrent(cand, EGL_NO_SURFACE, EGL_NO_SURFACE, c)) {
            if (c != EGL_NO_CONTEXT) pEglDestroyCtx(cand, c);
            pEglTerm(cand);
            continue;
        }
        const char *renderer = (const char *)pGlGetString(GL_RENDERER);
        if (renderer && strstr(renderer, "NVIDIA")) {
            dpy = cand;
            ctx = c;
            printf("[gl-%d] EGL headless OpenGL renderer: %s\n", id, renderer);
            break;
        }
        pEglMakeCurrent(cand, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        pEglDestroyCtx(cand, c);
        pEglTerm(cand);
    }

    if (dpy == EGL_NO_DISPLAY) {
        fprintf(stderr, "FAIL: [gl-%d] could not create NVIDIA EGL OpenGL context\n", id);
        return 1;
    }

    pfn_glGetError pGlGetError = (pfn_glGetError)dlsym(gllib, "glGetError");
    pfn_glGetIntegerv pGlGetIntegerv = (pfn_glGetIntegerv)dlsym(gllib, "glGetIntegerv");
    pfn_glGenBuffers pGlGenBuffers = (pfn_glGenBuffers)pEglGPA("glGenBuffers");
    pfn_glBindBuffer pGlBindBuffer = (pfn_glBindBuffer)pEglGPA("glBindBuffer");
    pfn_glBufferData pGlBufferData = (pfn_glBufferData)pEglGPA("glBufferData");
    pfn_glDeleteBuffers pGlDeleteBuffers = (pfn_glDeleteBuffers)pEglGPA("glDeleteBuffers");
    pfn_glGenTextures pGlGenTextures = (pfn_glGenTextures)dlsym(gllib, "glGenTextures");
    pfn_glBindTexture pGlBindTexture = (pfn_glBindTexture)dlsym(gllib, "glBindTexture");
    pfn_glTexImage2D pGlTexImage2D = (pfn_glTexImage2D)dlsym(gllib, "glTexImage2D");
    pfn_glDeleteTextures pGlDeleteTextures = (pfn_glDeleteTextures)dlsym(gllib, "glDeleteTextures");
    pfn_glGenRenderbuffers pGlGenRB = (pfn_glGenRenderbuffers)pEglGPA("glGenRenderbuffers");
    pfn_glBindRenderbuffer pGlBindRB = (pfn_glBindRenderbuffer)pEglGPA("glBindRenderbuffer");
    pfn_glRenderbufferStorage pGlRBStorage = (pfn_glRenderbufferStorage)pEglGPA("glRenderbufferStorage");
    pfn_glDeleteRenderbuffers pGlDeleteRB = (pfn_glDeleteRenderbuffers)pEglGPA("glDeleteRenderbuffers");
    pfn_glFinish pGlFinish = (pfn_glFinish)dlsym(gllib, "glFinish");

    GLint total_kb = 0, avail_kb = 0;
    pGlGetIntegerv(GL_GPU_MEMORY_INFO_DEDICATED_VIDMEM_NVX, &total_kb);
    pGlGetIntegerv(GL_GPU_MEMORY_INFO_CURRENT_AVAILABLE_VIDMEM_NVX, &avail_kb);
    printf("[gl-%d] NVX dedicated=%d MiB, available=%d MiB\n", id, total_kb / 1024, avail_kb / 1024);
    if (total_kb <= 0 || total_kb > 2200 * 1024) {
        fprintf(stderr, "FAIL: [gl-%d] expected virtualized GL NVX dedicated <= 2200 MiB, got %d MiB\n", id, total_kb / 1024);
        return 1;
    }

    /* Clear any prior error */
    while (pGlGetError() != GL_NO_ERROR) {}

    /* 1. Allocate 512 MiB VBO */
    GLuint buf = 0;
    pGlGenBuffers(1, &buf);
    pGlBindBuffer(GL_ARRAY_BUFFER, buf);
    pGlBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(512ULL * 1024ULL * 1024ULL), NULL, GL_STATIC_DRAW);
    GLenum err = pGlGetError();
    if (err != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: [gl-%d] 512 MiB glBufferData err=0x%x\n", id, err);
        return 1;
    }

    /* 2. Allocate 512 MiB RGBA8 texture (16384 x 8192 x 4 bytes = 512 MiB) */
    GLuint tex = 0;
    pGlGenTextures(1, &tex);
    pGlBindTexture(GL_TEXTURE_2D, tex);
    pGlTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 16384, 8192, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    err = pGlGetError();
    if (err != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: [gl-%d] 512 MiB glTexImage2D err=0x%x\n", id, err);
        return 1;
    }

    /* 3. Allocate 256 MiB Renderbuffer (8192 x 8192 x 4 bytes = 256 MiB) */
    GLuint rb = 0;
    pGlGenRB(1, &rb);
    pGlBindRB(GL_RENDERBUFFER, rb);
    pGlRBStorage(GL_RENDERBUFFER, GL_RGBA8, 8192, 8192);
    err = pGlGetError();
    if (err != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: [gl-%d] 256 MiB glRenderbufferStorage err=0x%x\n", id, err);
        return 1;
    }

    GLint avail_after_kb = 0;
    pGlGetIntegerv(GL_GPU_MEMORY_INFO_CURRENT_AVAILABLE_VIDMEM_NVX, &avail_after_kb);
    printf("[gl-%d] after 1280 MiB GL allocs (VBO+Tex+RB): NVX available=%d MiB\n", id, avail_after_kb / 1024);

    /* 4. Exceed 2047 MiB quota with a 1024 MiB buffer -> MUST return GL_OUT_OF_MEMORY (0x0505)! */
    GLuint buf2 = 0;
    pGlGenBuffers(1, &buf2);
    pGlBindBuffer(GL_ARRAY_BUFFER, buf2);
    pGlBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(1024ULL * 1024ULL * 1024ULL), NULL, GL_STATIC_DRAW);
    err = pGlGetError();
    if (err != GL_OUT_OF_MEMORY) {
        fprintf(stderr, "FAIL: [gl-%d] expected GL_OUT_OF_MEMORY (0x505), got 0x%x\n", id, err);
        return 1;
    }
    printf("[gl-%d] over-quota 1024 MiB GL buffer cleanly denied with GL_OUT_OF_MEMORY\n", id);

    pGlFinish();
    if (hold_ms > 0) {
        usleep((useconds_t)hold_ms * 1000U);
    }

    /* 5. Free and verify quota returns */
    pGlDeleteBuffers(1, &buf);
    pGlDeleteBuffers(1, &buf2);
    pGlDeleteTextures(1, &tex);
    pGlDeleteRB(1, &rb);

    GLuint buf3 = 0;
    pGlGenBuffers(1, &buf3);
    pGlBindBuffer(GL_ARRAY_BUFFER, buf3);
    pGlBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(1200ULL * 1024ULL * 1024ULL), NULL, GL_STATIC_DRAW);
    err = pGlGetError();
    if (err != GL_NO_ERROR) {
        fprintf(stderr, "FAIL: [gl-%d] re-alloc 1200 MiB after delete failed err=0x%x\n", id, err);
        return 1;
    }
    pGlDeleteBuffers(1, &buf3);

    pEglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    pEglDestroyCtx(dpy, ctx);
    pEglTerm(dpy);
    printf("[gl-%d] PASS\n", id);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <vulkan|vk-bench|gl> [args...]\n", argv[0]);
        return 2;
    }
    if (strcmp(argv[1], "vulkan") == 0) {
        int id = (argc >= 3) ? parse_int(argv[2]) : 0;
        int hold = (argc >= 4) ? parse_int(argv[3]) : 0;
        uint64_t mb = (argc >= 5) ? (uint64_t)parse_int(argv[4]) : 1024ULL;
        return run_vulkan_test(id, hold, mb);
    }
    if (strcmp(argv[1], "vk-bench") == 0) {
        int n = (argc >= 3) ? parse_int(argv[2]) : 30;
        return run_vulkan_bench(n);
    }
    if (strcmp(argv[1], "gl") == 0) {
        int id = (argc >= 3) ? parse_int(argv[2]) : 0;
        int hold = (argc >= 4) ? parse_int(argv[3]) : 0;
        return run_gl_test(id, hold);
    }
    fprintf(stderr, "unknown mode: %s\n", argv[1]);
    return 2;
}
