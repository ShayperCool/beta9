/*
 * vgpu_cuda.c - CUDA Driver API & NVML interception sharing the unified
 * container-wide VRAM and optional compute quota state with Vulkan and OpenGL.
 */

#include "vgpu_internal.h"

#include <dlfcn.h>
#include <string.h>

typedef int CUresult;
typedef int CUdevice;
typedef uint64_t CUdeviceptr;
typedef uint64_t CUmemGenericAllocationHandle;
typedef void *CUcontext;
typedef void *CUstream;
typedef void *CUfunction;
typedef void *CUarray;
typedef void *CUmipmappedArray;
typedef void *CUmemoryPool;

#define CUDA_SUCCESS               0
#define CUDA_ERROR_OUT_OF_MEMORY   2
#define CUDA_ERROR_NOT_INITIALIZED 3

#define CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT       16
#define CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM  (1ULL << 1)
#define CU_STREAM_CAPTURE_STATUS_NONE                  0

#define CU_AD_FORMAT_UNSIGNED_INT8   0x01
#define CU_AD_FORMAT_UNSIGNED_INT16  0x02
#define CU_AD_FORMAT_UNSIGNED_INT32  0x03
#define CU_AD_FORMAT_SIGNED_INT8     0x08
#define CU_AD_FORMAT_SIGNED_INT16    0x09
#define CU_AD_FORMAT_SIGNED_INT32    0x0a
#define CU_AD_FORMAT_HALF            0x10
#define CU_AD_FORMAT_FLOAT           0x20
#define CU_AD_FORMAT_NV12            0xb0
#define CU_AD_FORMAT_UNORM_INT8X1    0xc0
#define CU_AD_FORMAT_UNORM_INT8X2    0xc1
#define CU_AD_FORMAT_UNORM_INT8X4    0xc2
#define CU_AD_FORMAT_UNORM_INT16X1   0xc3
#define CU_AD_FORMAT_UNORM_INT16X2   0xc4
#define CU_AD_FORMAT_UNORM_INT16X4   0xc5
#define CU_AD_FORMAT_SNORM_INT8X1    0xc6
#define CU_AD_FORMAT_SNORM_INT8X2    0xc7
#define CU_AD_FORMAT_SNORM_INT8X4    0xc8
#define CU_AD_FORMAT_SNORM_INT16X1   0xc9
#define CU_AD_FORMAT_SNORM_INT16X2   0xca
#define CU_AD_FORMAT_SNORM_INT16X4   0xcb

typedef struct {
    size_t Width;
    size_t Height;
    int Format;
    unsigned int NumChannels;
} CUDA_ARRAY_DESCRIPTOR;

typedef struct {
    size_t Width;
    size_t Height;
    size_t Depth;
    int Format;
    unsigned int NumChannels;
    unsigned int Flags;
} CUDA_ARRAY3D_DESCRIPTOR;

typedef struct {
    unsigned int gridDimX;
    unsigned int gridDimY;
    unsigned int gridDimZ;
    unsigned int blockDimX;
    unsigned int blockDimY;
    unsigned int blockDimZ;
    unsigned int sharedMemBytes;
    CUstream hStream;
    void *attrs;
    unsigned int numAttrs;
} CUlaunchConfig;

typedef int nvmlReturn_t;
typedef void *nvmlDevice_t;
#define NVML_SUCCESS 0

typedef struct {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
} nvmlMemory_t;

typedef struct {
    unsigned int version;
    unsigned long long total;
    unsigned long long reserved;
    unsigned long long free;
    unsigned long long used;
} nvmlMemory_v2_t;

typedef CUresult (*pfn_cuGetProcAddress)(const char *, void **, int, uint64_t);
typedef CUresult (*pfn_cuGetProcAddress_v2)(const char *, void **, int, uint64_t, int *);
typedef CUresult (*pfn_cuMemAlloc)(CUdeviceptr *, size_t);
typedef CUresult (*pfn_cuMemAllocPitch)(CUdeviceptr *, size_t *, size_t, size_t, unsigned int);
typedef CUresult (*pfn_cuMemAllocManaged)(CUdeviceptr *, size_t, unsigned int);
typedef CUresult (*pfn_cuMemAllocAsync)(CUdeviceptr *, size_t, CUstream);
typedef CUresult (*pfn_cuMemAllocFromPoolAsync)(CUdeviceptr *, size_t, CUmemoryPool, CUstream);
typedef CUresult (*pfn_cuMemCreate)(CUmemGenericAllocationHandle *, size_t, const void *, unsigned long long);
typedef CUresult (*pfn_cuMemRelease)(CUmemGenericAllocationHandle);
typedef CUresult (*pfn_cuMemMap)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
typedef CUresult (*pfn_cuMemUnmap)(CUdeviceptr, size_t);
typedef CUresult (*pfn_cuMemRetainAllocationHandle)(CUmemGenericAllocationHandle *, void *);
typedef CUresult (*pfn_cuMemFree)(CUdeviceptr);
typedef CUresult (*pfn_cuMemFreeAsync)(CUdeviceptr, CUstream);
typedef CUresult (*pfn_cuArrayCreate)(CUarray *, const CUDA_ARRAY_DESCRIPTOR *);
typedef CUresult (*pfn_cuArray3DCreate)(CUarray *, const CUDA_ARRAY3D_DESCRIPTOR *);
typedef CUresult (*pfn_cuArrayDestroy)(CUarray);
typedef CUresult (*pfn_cuMipmappedArrayCreate)(CUmipmappedArray *, const CUDA_ARRAY3D_DESCRIPTOR *, unsigned int);
typedef CUresult (*pfn_cuMipmappedArrayDestroy)(CUmipmappedArray);
typedef CUresult (*pfn_cuMemGetInfo)(size_t *, size_t *);
typedef CUresult (*pfn_cuDeviceTotalMem)(size_t *, CUdevice);
typedef CUresult (*pfn_cuDeviceGetAttribute)(int *, int, CUdevice);
typedef CUresult (*pfn_cuCtxGetDevice)(CUdevice *);
typedef CUresult (*pfn_cuCtxGetCurrent)(CUcontext *);
typedef CUresult (*pfn_cuCtxDestroy)(CUcontext);
typedef CUresult (*pfn_cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice);
typedef CUresult (*pfn_cuDevicePrimaryCtxReset)(CUdevice);
typedef CUresult (*pfn_cuStreamSynchronize)(CUstream);
typedef CUresult (*pfn_cuStreamIsCapturing)(CUstream, int *);
typedef CUresult (*pfn_cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                                       unsigned int, unsigned int, unsigned int,
                                       unsigned int, CUstream, void **, void **);
typedef CUresult (*pfn_cuLaunchCooperativeKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                                                  unsigned int, unsigned int, unsigned int,
                                                  unsigned int, CUstream, void **);
typedef CUresult (*pfn_cuLaunchKernelEx)(const CUlaunchConfig *, CUfunction, void **, void **);
typedef nvmlReturn_t (*pfn_nvmlDeviceGetMemoryInfo)(nvmlDevice_t, nvmlMemory_t *);
typedef nvmlReturn_t (*pfn_nvmlDeviceGetMemoryInfo_v2)(nvmlDevice_t, nvmlMemory_v2_t *);

#define CUDA_LOAD_FN(var) __atomic_load_n(&(var), __ATOMIC_ACQUIRE)
#define CUDA_STORE_FN(var, val)                                         \
    do {                                                                \
        void *v__ = (void *)(val);                                      \
        if (v__ != NULL && !vgpu_is_self_addr(v__)) {                   \
            __atomic_store_n(&(var), (val), __ATOMIC_RELEASE);          \
        }                                                               \
    } while (0)

static pthread_mutex_t g_cuda_resolve_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_vmm_lock = PTHREAD_MUTEX_INITIALIZER;
static void *g_libcuda_handle = NULL;
static void *g_libnvml_handle = NULL;
static int g_cached_sm_count = 0;

/*
 * CUDA VMM handle & VA mapping tracking keyed by a unique monotonic alloc_id
 * (never the raw driver handle, which CUDA reuses immediately after cuMemRelease
 * while VA mappings still keep physical pages alive).
 */
#define VMM_MAX_HANDLES 65536
#define VMM_MAX_MAPS    65536
#define CUDA_MAX_DEVS   64
#define CUDA_MAX_CTXS   1024

typedef struct {
    bool in_use;
    CUcontext ctx;
    uint64_t owner_id;
} cuda_ctx_entry_t;

typedef struct {
    bool in_use;
    uint64_t alloc_id;
    CUmemGenericAllocationHandle handle; /* 0 once handle_refs == 0 */
    uint64_t size;
    uint32_t handle_refs;
    uint32_t map_refs;
} vmm_handle_entry_t;

typedef struct {
    bool in_use;
    CUdeviceptr va;
    uint64_t size;
    uint64_t alloc_id;
    uint64_t map_seq;
} vmm_map_entry_t;

static vmm_handle_entry_t g_vmm_handles[VMM_MAX_HANDLES];
static vmm_map_entry_t g_vmm_maps[VMM_MAX_MAPS];
static cuda_ctx_entry_t g_cuda_ctxs[CUDA_MAX_CTXS];
static uint64_t g_next_vmm_alloc_id = 1;
static uint64_t g_next_vmm_map_seq = 1;
static uint64_t g_next_cuda_ctx_owner_id = 1;
static uint64_t g_primary_ctx_by_dev[CUDA_MAX_DEVS];

static pfn_cuGetProcAddress g_real_cuGetProcAddress = NULL;
static pfn_cuGetProcAddress_v2 g_real_cuGetProcAddress_v2 = NULL;
static pfn_cuMemAlloc g_real_cuMemAlloc_v2 = NULL;
static pfn_cuMemAllocPitch g_real_cuMemAllocPitch_v2 = NULL;
static pfn_cuMemAllocManaged g_real_cuMemAllocManaged = NULL;
static pfn_cuMemAllocAsync g_real_cuMemAllocAsync = NULL;
static pfn_cuMemAllocAsync g_real_cuMemAllocAsync_ptsz = NULL;
static pfn_cuMemAllocFromPoolAsync g_real_cuMemAllocFromPoolAsync = NULL;
static pfn_cuMemAllocFromPoolAsync g_real_cuMemAllocFromPoolAsync_ptsz = NULL;
static pfn_cuMemCreate g_real_cuMemCreate = NULL;
static pfn_cuMemRelease g_real_cuMemRelease = NULL;
static pfn_cuMemMap g_real_cuMemMap = NULL;
static pfn_cuMemUnmap g_real_cuMemUnmap = NULL;
static pfn_cuMemRetainAllocationHandle g_real_cuMemRetainAllocationHandle = NULL;
static pfn_cuMemFree g_real_cuMemFree_v2 = NULL;
static pfn_cuMemFreeAsync g_real_cuMemFreeAsync = NULL;
static pfn_cuMemFreeAsync g_real_cuMemFreeAsync_ptsz = NULL;
static pfn_cuArrayCreate g_real_cuArrayCreate_v2 = NULL;
static pfn_cuArray3DCreate g_real_cuArray3DCreate_v2 = NULL;
static pfn_cuArrayDestroy g_real_cuArrayDestroy = NULL;
static pfn_cuMipmappedArrayCreate g_real_cuMipmappedArrayCreate = NULL;
static pfn_cuMipmappedArrayDestroy g_real_cuMipmappedArrayDestroy = NULL;
static pfn_cuMemGetInfo g_real_cuMemGetInfo_v2 = NULL;
static pfn_cuDeviceTotalMem g_real_cuDeviceTotalMem_v2 = NULL;
static pfn_cuDeviceGetAttribute g_real_cuDeviceGetAttribute = NULL;
static pfn_cuCtxGetDevice g_real_cuCtxGetDevice = NULL;
static pfn_cuCtxGetCurrent g_real_cuCtxGetCurrent = NULL;
static pfn_cuCtxDestroy g_real_cuCtxDestroy_v2 = NULL;
static pfn_cuDevicePrimaryCtxRetain g_real_cuDevicePrimaryCtxRetain = NULL;
static pfn_cuDevicePrimaryCtxReset g_real_cuDevicePrimaryCtxReset_v2 = NULL;
static pfn_cuStreamSynchronize g_real_cuStreamSynchronize = NULL;
static pfn_cuStreamSynchronize g_real_cuStreamSynchronize_ptsz = NULL;
static pfn_cuStreamIsCapturing g_real_cuStreamIsCapturing = NULL;
static pfn_cuStreamIsCapturing g_real_cuStreamIsCapturing_ptsz = NULL;
static pfn_cuLaunchKernel g_real_cuLaunchKernel = NULL;
static pfn_cuLaunchKernel g_real_cuLaunchKernel_ptsz = NULL;
static pfn_cuLaunchCooperativeKernel g_real_cuLaunchCooperativeKernel = NULL;
static pfn_cuLaunchCooperativeKernel g_real_cuLaunchCooperativeKernel_ptsz = NULL;
static pfn_cuLaunchKernelEx g_real_cuLaunchKernelEx = NULL;
static pfn_cuLaunchKernelEx g_real_cuLaunchKernelEx_ptsz = NULL;
static pfn_nvmlDeviceGetMemoryInfo g_real_nvmlDeviceGetMemoryInfo = NULL;
static pfn_nvmlDeviceGetMemoryInfo_v2 g_real_nvmlDeviceGetMemoryInfo_v2 = NULL;

void vgpu_cuda_fork_prepare(void) {
    pthread_mutex_lock(&g_cuda_resolve_lock);
    pthread_mutex_lock(&g_vmm_lock);
}

void vgpu_cuda_fork_parent(void) {
    pthread_mutex_unlock(&g_vmm_lock);
    pthread_mutex_unlock(&g_cuda_resolve_lock);
}

void vgpu_cuda_fork_child(void) {
    pthread_mutex_init(&g_vmm_lock, NULL);
    pthread_mutex_init(&g_cuda_resolve_lock, NULL);
    memset(g_vmm_handles, 0, sizeof(g_vmm_handles));
    memset(g_vmm_maps, 0, sizeof(g_vmm_maps));
    memset(g_cuda_ctxs, 0, sizeof(g_cuda_ctxs));
    memset(g_primary_ctx_by_dev, 0, sizeof(g_primary_ctx_by_dev));
    g_next_vmm_map_seq = 1;
    g_next_cuda_ctx_owner_id = 1;
}

static void *resolve_cuda_symbol_flags(const char *name, bool noload_only) {
    void *sym = vgpu_raw_dlsym(RTLD_NEXT, name);
    if (sym != NULL && !vgpu_is_self_addr(sym)) {
        return sym;
    }
    bool close_h = false;
    pthread_mutex_lock(&g_cuda_resolve_lock);
    void *h = g_libcuda_handle;
    if (h == NULL) {
        int mode = RTLD_LAZY | RTLD_LOCAL | (noload_only ? RTLD_NOLOAD : 0);
        h = dlopen("libcuda.so.1", mode);
        if (h == NULL) {
            h = dlopen("libcuda.so", mode);
        }
        if (h != NULL) {
            if (noload_only) {
                close_h = true;
            } else {
                g_libcuda_handle = h;
            }
        }
    }
    pthread_mutex_unlock(&g_cuda_resolve_lock);
    if (h != NULL) {
        sym = vgpu_raw_dlsym(h, name);
        if (close_h) {
            dlclose(h);
        }
        if (sym != NULL && !vgpu_is_self_addr(sym)) {
            return sym;
        }
    }
    return NULL;
}

static void *resolve_cuda_symbol(const char *name) {
    return resolve_cuda_symbol_flags(name, false);
}

static void *resolve_nvml_symbol(const char *name) {
    void *sym = vgpu_raw_dlsym(RTLD_NEXT, name);
    if (sym != NULL && !vgpu_is_self_addr(sym)) {
        return sym;
    }
    pthread_mutex_lock(&g_cuda_resolve_lock);
    if (g_libnvml_handle == NULL) {
        g_libnvml_handle = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (g_libnvml_handle == NULL) {
            g_libnvml_handle = dlopen("libnvidia-ml.so", RTLD_LAZY | RTLD_LOCAL);
        }
    }
    void *h = g_libnvml_handle;
    pthread_mutex_unlock(&g_cuda_resolve_lock);
    if (h != NULL) {
        sym = vgpu_raw_dlsym(h, name);
        if (sym != NULL && !vgpu_is_self_addr(sym)) {
            return sym;
        }
    }
    return NULL;
}

#define ENSURE_CUDA_FN(var, type, sym)                                  \
    ({                                                                  \
        type fn__ = CUDA_LOAD_FN(var);                                  \
        if (fn__ == NULL) {                                             \
            fn__ = (type)resolve_cuda_symbol(sym);                      \
            if (fn__ != NULL) {                                         \
                CUDA_STORE_FN(var, fn__);                               \
            }                                                           \
        }                                                               \
        fn__;                                                           \
    })

/*
 * Only probe CUDA via RTLD_NOLOAD so pure OpenGL/Vulkan/CPU processes never
 * forcibly dlopen libcuda.so.1 (which would also break Python/PyTorch fork safety).
 */
uint64_t vgpu_cuda_query_real_total_memory(void) {
    size_t total = 0, free_b = 0;
    pfn_cuMemGetInfo get_info = CUDA_LOAD_FN(g_real_cuMemGetInfo_v2);
    if (get_info == NULL) {
        get_info = (pfn_cuMemGetInfo)resolve_cuda_symbol_flags("cuMemGetInfo_v2", true);
    }
    if (get_info != NULL && get_info(&free_b, &total) == CUDA_SUCCESS && total > 0) {
        return (uint64_t)total;
    }
    pfn_cuDeviceTotalMem total_mem = CUDA_LOAD_FN(g_real_cuDeviceTotalMem_v2);
    if (total_mem == NULL) {
        total_mem = (pfn_cuDeviceTotalMem)resolve_cuda_symbol_flags("cuDeviceTotalMem_v2", true);
    }
    if (total_mem != NULL && total_mem(&total, 0) == CUDA_SUCCESS && total > 0) {
        return (uint64_t)total;
    }
    return 0;
}

/*
 * Map each live CUcontext pointer to a unique monotonic owner_id so destroying
 * a context after fn() returns can never release allocations made on a newly
 * created context that reused the same CUcontext pointer.
 */
static uint64_t cuda_ctx_owner_id(CUcontext ctx) {
    if (ctx == NULL) {
        return 0;
    }
    uint64_t id = 0;
    pthread_mutex_lock(&g_vmm_lock);
    int free_slot = -1;
    for (int i = 0; i < CUDA_MAX_CTXS; i++) {
        if (g_cuda_ctxs[i].in_use && g_cuda_ctxs[i].ctx == ctx) {
            id = g_cuda_ctxs[i].owner_id;
            break;
        }
        if (!g_cuda_ctxs[i].in_use && free_slot < 0) {
            free_slot = i;
        }
    }
    if (id == 0 && free_slot >= 0) {
        id = g_next_cuda_ctx_owner_id++;
        if (id == 0) {
            id = g_next_cuda_ctx_owner_id++;
        }
        g_cuda_ctxs[free_slot].in_use = true;
        g_cuda_ctxs[free_slot].ctx = ctx;
        g_cuda_ctxs[free_slot].owner_id = id;
    }
    pthread_mutex_unlock(&g_vmm_lock);
    return id;
}

static uint64_t cuda_detach_ctx_owner(CUcontext ctx) {
    if (ctx == NULL) {
        return 0;
    }
    uint64_t id = 0;
    pthread_mutex_lock(&g_vmm_lock);
    for (int i = 0; i < CUDA_MAX_CTXS; i++) {
        if (g_cuda_ctxs[i].in_use && g_cuda_ctxs[i].ctx == ctx) {
            id = g_cuda_ctxs[i].owner_id;
            g_cuda_ctxs[i].in_use = false;
            g_cuda_ctxs[i].ctx = NULL;
            g_cuda_ctxs[i].owner_id = 0;
            break;
        }
    }
    pthread_mutex_unlock(&g_vmm_lock);
    return id;
}

static void cuda_restore_ctx_owner(CUcontext ctx, uint64_t owner_id) {
    if (ctx == NULL || owner_id == 0) {
        return;
    }
    pthread_mutex_lock(&g_vmm_lock);
    for (int i = 0; i < CUDA_MAX_CTXS; i++) {
        if (!g_cuda_ctxs[i].in_use) {
            g_cuda_ctxs[i].in_use = true;
            g_cuda_ctxs[i].ctx = ctx;
            g_cuda_ctxs[i].owner_id = owner_id;
            break;
        }
    }
    pthread_mutex_unlock(&g_vmm_lock);
}

static uint64_t current_cuda_ctx_owner(void) {
    pfn_cuCtxGetCurrent fn = CUDA_LOAD_FN(g_real_cuCtxGetCurrent);
    if (fn == NULL) {
        fn = (pfn_cuCtxGetCurrent)resolve_cuda_symbol_flags("cuCtxGetCurrent", true);
        if (fn != NULL) {
            CUDA_STORE_FN(g_real_cuCtxGetCurrent, fn);
        }
    }
    if (fn == NULL) {
        return 0;
    }
    CUcontext ctx = NULL;
    if (fn(&ctx) == CUDA_SUCCESS && ctx != NULL) {
        return cuda_ctx_owner_id(ctx);
    }
    return 0;
}

static size_t array_format_element_size(int format) {
    switch (format) {
        case CU_AD_FORMAT_UNSIGNED_INT8:
        case CU_AD_FORMAT_SIGNED_INT8:
        case CU_AD_FORMAT_UNORM_INT8X1:
        case CU_AD_FORMAT_SNORM_INT8X1:
        case CU_AD_FORMAT_NV12:
            return 1;
        case CU_AD_FORMAT_UNSIGNED_INT16:
        case CU_AD_FORMAT_SIGNED_INT16:
        case CU_AD_FORMAT_HALF:
        case CU_AD_FORMAT_UNORM_INT8X2:
        case CU_AD_FORMAT_SNORM_INT8X2:
        case CU_AD_FORMAT_UNORM_INT16X1:
        case CU_AD_FORMAT_SNORM_INT16X1:
            return 2;
        case CU_AD_FORMAT_UNSIGNED_INT32:
        case CU_AD_FORMAT_SIGNED_INT32:
        case CU_AD_FORMAT_FLOAT:
        case CU_AD_FORMAT_UNORM_INT8X4:
        case CU_AD_FORMAT_SNORM_INT8X4:
        case CU_AD_FORMAT_UNORM_INT16X2:
        case CU_AD_FORMAT_SNORM_INT16X2:
            return 4;
        case CU_AD_FORMAT_UNORM_INT16X4:
        case CU_AD_FORMAT_SNORM_INT16X4:
            return 8;
        default:
            return 4;
    }
}

static uint64_t array2d_size_bytes(const CUDA_ARRAY_DESCRIPTOR *desc) {
    if (!desc) return 0;
    uint64_t w = desc->Width ? (uint64_t)desc->Width : 1ULL;
    uint64_t h = desc->Height ? (uint64_t)desc->Height : 1ULL;
    uint64_t ch = desc->NumChannels ? (uint64_t)desc->NumChannels : 1ULL;
    uint64_t elem = (uint64_t)array_format_element_size(desc->Format);
    return vgpu_mul_sat(vgpu_mul_sat(w, h), vgpu_mul_sat(ch, elem));
}

static uint64_t array3d_size_bytes(const CUDA_ARRAY3D_DESCRIPTOR *desc) {
    if (!desc) return 0;
    uint64_t w = desc->Width ? (uint64_t)desc->Width : 1ULL;
    uint64_t h = desc->Height ? (uint64_t)desc->Height : 1ULL;
    uint64_t d = desc->Depth ? (uint64_t)desc->Depth : 1ULL;
    uint64_t ch = desc->NumChannels ? (uint64_t)desc->NumChannels : 1ULL;
    uint64_t elem = (uint64_t)array_format_element_size(desc->Format);
    return vgpu_mul_sat(vgpu_mul_sat(vgpu_mul_sat(w, h), d), vgpu_mul_sat(ch, elem));
}

static int query_device_sm_count(void) {
    int sm = __atomic_load_n(&g_cached_sm_count, __ATOMIC_ACQUIRE);
    if (sm > 0) return sm;
    pfn_cuDeviceGetAttribute get_attr = ENSURE_CUDA_FN(g_real_cuDeviceGetAttribute, pfn_cuDeviceGetAttribute, "cuDeviceGetAttribute");
    pfn_cuCtxGetDevice ctx_dev = ENSURE_CUDA_FN(g_real_cuCtxGetDevice, pfn_cuCtxGetDevice, "cuCtxGetDevice");
    CUdevice dev = 0;
    if (ctx_dev != NULL) {
        ctx_dev(&dev);
    }
    if (get_attr != NULL &&
        get_attr(&sm, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) == CUDA_SUCCESS &&
        sm > 0) {
        __atomic_store_n(&g_cached_sm_count, sm, __ATOMIC_RELEASE);
        return sm;
    }
    return 32;
}

static bool cuda_stream_is_capturing(CUstream stream, bool ptsz) {
    pfn_cuStreamIsCapturing fn = ptsz
        ? ENSURE_CUDA_FN(g_real_cuStreamIsCapturing_ptsz, pfn_cuStreamIsCapturing, "cuStreamIsCapturing_ptsz")
        : ENSURE_CUDA_FN(g_real_cuStreamIsCapturing, pfn_cuStreamIsCapturing, "cuStreamIsCapturing");
    if (fn == NULL && ptsz) {
        fn = ENSURE_CUDA_FN(g_real_cuStreamIsCapturing, pfn_cuStreamIsCapturing, "cuStreamIsCapturing");
    }
    if (fn == NULL) {
        return false;
    }
    int status = CU_STREAM_CAPTURE_STATUS_NONE;
    if (fn(stream, &status) == CUDA_SUCCESS && status != CU_STREAM_CAPTURE_STATUS_NONE) {
        return true;
    }
    return false;
}

static void cuda_throttle_post_launch(unsigned int gx, unsigned int gy, unsigned int gz, CUstream stream, bool ptsz) {
    if (!vgpu_is_enabled() || vgpu_sm_limit_percent() >= 100) {
        return;
    }
    /* Never call cuStreamSynchronize while capturing a CUDA Graph (torch.compile / vLLM) */
    if (cuda_stream_is_capturing(stream, ptsz)) {
        return;
    }
    uint64_t blocks = vgpu_mul_sat(vgpu_mul_sat((uint64_t)(gx ? gx : 1), (uint64_t)(gy ? gy : 1)),
                                   (uint64_t)(gz ? gz : 1));
    int sm_count = query_device_sm_count();
    if (!vgpu_throttle_should_sample(blocks, (uint64_t)sm_count * 4ULL, 8ULL, VGPU_SM_SYNC_INTERVAL_NS)) {
        return;
    }
    pfn_cuStreamSynchronize sync_fn = ptsz
        ? ENSURE_CUDA_FN(g_real_cuStreamSynchronize_ptsz, pfn_cuStreamSynchronize, "cuStreamSynchronize_ptsz")
        : ENSURE_CUDA_FN(g_real_cuStreamSynchronize, pfn_cuStreamSynchronize, "cuStreamSynchronize");
    if (sync_fn == NULL && ptsz) {
        sync_fn = ENSURE_CUDA_FN(g_real_cuStreamSynchronize, pfn_cuStreamSynchronize, "cuStreamSynchronize");
    }
    if (sync_fn == NULL) {
        return;
    }
    uint64_t t0 = vgpu_monotonic_ns();
    sync_fn(stream);
    uint64_t t1 = vgpu_monotonic_ns();
    if (t1 > t0) {
        vgpu_throttle_account_busy(t1 - t0, VGPU_SM_MAX_SLEEP_NS);
    }
}

/* VMM refcount helpers (keyed by unique alloc_id, never reused driver handles) */

static uint64_t vmm_next_alloc_id(void) {
    uint64_t id = __atomic_fetch_add(&g_next_vmm_alloc_id, 1ULL, __ATOMIC_RELAXED);
    return id ? id : __atomic_fetch_add(&g_next_vmm_alloc_id, 1ULL, __ATOMIC_RELAXED);
}

static bool vmm_register_handle(uint64_t alloc_id, CUmemGenericAllocationHandle handle, uint64_t size) {
    pthread_mutex_lock(&g_vmm_lock);
    int free_slot = -1;
    for (int i = 0; i < VMM_MAX_HANDLES; i++) {
        if (!g_vmm_handles[i].in_use && free_slot < 0) {
            free_slot = i;
            break;
        }
    }
    if (free_slot >= 0) {
        g_vmm_handles[free_slot].in_use = true;
        g_vmm_handles[free_slot].alloc_id = alloc_id;
        g_vmm_handles[free_slot].handle = handle;
        g_vmm_handles[free_slot].size = size;
        g_vmm_handles[free_slot].handle_refs = 1;
        g_vmm_handles[free_slot].map_refs = 0;
        pthread_mutex_unlock(&g_vmm_lock);
        return true;
    }
    pthread_mutex_unlock(&g_vmm_lock);
    return false;
}

static void vmm_unregister_handle(uint64_t alloc_id) {
    pthread_mutex_lock(&g_vmm_lock);
    for (int i = 0; i < VMM_MAX_HANDLES; i++) {
        if (g_vmm_handles[i].in_use && g_vmm_handles[i].alloc_id == alloc_id) {
            g_vmm_handles[i].in_use = false;
            g_vmm_handles[i].handle = 0;
            g_vmm_handles[i].handle_refs = 0;
            g_vmm_handles[i].map_refs = 0;
            break;
        }
    }
    pthread_mutex_unlock(&g_vmm_lock);
}

static void vmm_retain_handle_from_addr(void *addr, CUmemGenericAllocationHandle handle) {
    uint64_t a = (uint64_t)(uintptr_t)addr;
    pthread_mutex_lock(&g_vmm_lock);
    uint64_t alloc_id = 0;
    for (int i = 0; i < VMM_MAX_MAPS; i++) {
        if (!g_vmm_maps[i].in_use) continue;
        uint64_t m_start = (uint64_t)g_vmm_maps[i].va;
        uint64_t m_end = vgpu_add_sat(m_start, g_vmm_maps[i].size);
        if (a >= m_start && a < m_end) {
            alloc_id = g_vmm_maps[i].alloc_id;
            break;
        }
    }
    if (alloc_id != 0) {
        for (int i = 0; i < VMM_MAX_HANDLES; i++) {
            if (g_vmm_handles[i].in_use && g_vmm_handles[i].alloc_id == alloc_id) {
                g_vmm_handles[i].handle = handle;
                g_vmm_handles[i].handle_refs++;
                break;
            }
        }
    }
    pthread_mutex_unlock(&g_vmm_lock);
}

/*
 * Detach one handle ref BEFORE calling driver cuMemRelease to avoid handle-reuse
 * races. Clears e->handle immediately once handle_refs reaches 0 so any reused
 * handle ID from a subsequent cuMemCreate can never collide with mapped pages.
 */
static bool vmm_detach_handle_ref(CUmemGenericAllocationHandle handle, vmm_handle_entry_t *saved_out, bool *freed_all_out) {
    *freed_all_out = false;
    pthread_mutex_lock(&g_vmm_lock);
    for (int i = 0; i < VMM_MAX_HANDLES; i++) {
        if (g_vmm_handles[i].in_use && g_vmm_handles[i].handle == handle && g_vmm_handles[i].handle_refs > 0) {
            *saved_out = g_vmm_handles[i];
            g_vmm_handles[i].handle_refs--;
            if (g_vmm_handles[i].handle_refs == 0) {
                g_vmm_handles[i].handle = 0;
                if (g_vmm_handles[i].map_refs == 0) {
                    g_vmm_handles[i].in_use = false;
                    *freed_all_out = true;
                }
            }
            pthread_mutex_unlock(&g_vmm_lock);
            return true;
        }
    }
    pthread_mutex_unlock(&g_vmm_lock);
    return false;
}

static void vmm_restore_handle_ref(const vmm_handle_entry_t *saved, bool was_freed_all) {
    pthread_mutex_lock(&g_vmm_lock);
    if (!was_freed_all) {
        for (int i = 0; i < VMM_MAX_HANDLES; i++) {
            if (g_vmm_handles[i].in_use && g_vmm_handles[i].alloc_id == saved->alloc_id) {
                g_vmm_handles[i].handle = saved->handle;
                g_vmm_handles[i].handle_refs++;
                pthread_mutex_unlock(&g_vmm_lock);
                return;
            }
        }
    }
    for (int i = 0; i < VMM_MAX_HANDLES; i++) {
        if (!g_vmm_handles[i].in_use) {
            g_vmm_handles[i] = *saved;
            g_vmm_handles[i].in_use = true;
            break;
        }
    }
    pthread_mutex_unlock(&g_vmm_lock);
}

static bool vmm_record_map(CUdeviceptr va, uint64_t size, CUmemGenericAllocationHandle handle) {
    pthread_mutex_lock(&g_vmm_lock);
    /* Locate active handle first: untracked handles (e.g. IPC imports) pass through */
    int handle_slot = -1;
    for (int i = 0; i < VMM_MAX_HANDLES; i++) {
        if (g_vmm_handles[i].in_use && g_vmm_handles[i].handle == handle && g_vmm_handles[i].handle_refs > 0) {
            handle_slot = i;
            break;
        }
    }
    if (handle_slot < 0) {
        pthread_mutex_unlock(&g_vmm_lock);
        return true;
    }
    int map_slot = -1;
    for (int i = 0; i < VMM_MAX_MAPS; i++) {
        if (!g_vmm_maps[i].in_use) {
            map_slot = i;
            break;
        }
    }
    if (map_slot < 0) {
        /* Fail closed: refusing to map prevents silent quota bypass on cuMemRelease */
        pthread_mutex_unlock(&g_vmm_lock);
        return false;
    }
    g_vmm_handles[handle_slot].map_refs++;
    g_vmm_maps[map_slot].in_use = true;
    g_vmm_maps[map_slot].va = va;
    g_vmm_maps[map_slot].size = size;
    g_vmm_maps[map_slot].alloc_id = g_vmm_handles[handle_slot].alloc_id;
    g_vmm_maps[map_slot].map_seq = __atomic_add_fetch(&g_next_vmm_map_seq, 1, __ATOMIC_ACQ_REL);
    pthread_mutex_unlock(&g_vmm_lock);
    return true;
}

/*
 * Drain all overlapping VMM mappings created at or before cutoff_seq in
 * 64-entry batches so unmapping huge PyTorch expandable_segments (>64 2MB
 * chunks) never truncates or leaks quota. Partial unmaps trim/split entries
 * rather than dropping the remaining live VA mapping, and cutoff_seq prevents
 * touching a concurrent cuMemMap reusing the freed VA after cuMemUnmap succeeds.
 */
static void vmm_unmap_range(CUdeviceptr va, uint64_t size, uint64_t cutoff_seq) {
    if (size == 0) {
        return;
    }
    uint64_t start = (uint64_t)va;
    uint64_t end = vgpu_add_sat(start, size);

    for (;;) {
        uint64_t to_release[64];
        size_t release_count = 0;
        bool more = false;

        pthread_mutex_lock(&g_vmm_lock);
        for (int i = 0; i < VMM_MAX_MAPS; i++) {
            if (!g_vmm_maps[i].in_use || g_vmm_maps[i].map_seq > cutoff_seq) continue;
            uint64_t m_start = (uint64_t)g_vmm_maps[i].va;
            uint64_t m_end = vgpu_add_sat(m_start, g_vmm_maps[i].size);
            if (m_start >= end || m_end <= start) continue;

            if (start <= m_start && end >= m_end) {
                /* Full coverage of this mapping entry */
                if (release_count == 64) {
                    more = true;
                    break;
                }
                uint64_t alloc_id = g_vmm_maps[i].alloc_id;
                g_vmm_maps[i].in_use = false;
                for (int j = 0; j < VMM_MAX_HANDLES; j++) {
                    if (g_vmm_handles[j].in_use && g_vmm_handles[j].alloc_id == alloc_id) {
                        if (g_vmm_handles[j].map_refs > 0) {
                            g_vmm_handles[j].map_refs--;
                        }
                        if (g_vmm_handles[j].handle_refs == 0 && g_vmm_handles[j].map_refs == 0) {
                            g_vmm_handles[j].in_use = false;
                            to_release[release_count++] = alloc_id;
                        }
                        break;
                    }
                }
            } else if (start <= m_start && end < m_end) {
                /* Left trim: [end, m_end) remains mapped */
                g_vmm_maps[i].va = (CUdeviceptr)end;
                g_vmm_maps[i].size = m_end - end;
            } else if (start > m_start && end >= m_end) {
                /* Right trim: [m_start, start) remains mapped */
                g_vmm_maps[i].size = start - m_start;
            } else {
                /* Middle punch-out: split into [m_start, start) and [end, m_end) */
                int split_slot = -1;
                for (int k = 0; k < VMM_MAX_MAPS; k++) {
                    if (!g_vmm_maps[k].in_use) {
                        split_slot = k;
                        break;
                    }
                }
                if (split_slot >= 0) {
                    uint64_t alloc_id = g_vmm_maps[i].alloc_id;
                    uint64_t orig_seq = g_vmm_maps[i].map_seq;
                    g_vmm_maps[i].size = start - m_start;
                    g_vmm_maps[split_slot].in_use = true;
                    g_vmm_maps[split_slot].va = (CUdeviceptr)end;
                    g_vmm_maps[split_slot].size = m_end - end;
                    g_vmm_maps[split_slot].alloc_id = alloc_id;
                    g_vmm_maps[split_slot].map_seq = orig_seq;
                    for (int j = 0; j < VMM_MAX_HANDLES; j++) {
                        if (g_vmm_handles[j].in_use && g_vmm_handles[j].alloc_id == alloc_id) {
                            g_vmm_handles[j].map_refs++;
                            break;
                        }
                    }
                }
            }
        }
        pthread_mutex_unlock(&g_vmm_lock);

        for (size_t k = 0; k < release_count; k++) {
            (void)vgpu_release_allocation(to_release[k], 0, VGPU_KIND_CUDA_VMM);
        }
        if (!more) {
            break;
        }
    }
}

/* -------------------------------------------------------------------------
 * Internal static CUDA Driver API & NVML hook implementations
 * ------------------------------------------------------------------------- */

static CUresult beta9_cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize) {
    vgpu_ensure_init();
    pfn_cuMemAlloc fn = ENSURE_CUDA_FN(g_real_cuMemAlloc_v2, pfn_cuMemAlloc, "cuMemAlloc_v2");
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    if (!vgpu_reserve_memory(bytesize)) return CUDA_ERROR_OUT_OF_MEMORY;
    CUresult res = fn(dptr, bytesize);
    if (res != CUDA_SUCCESS) {
        vgpu_rollback_memory(bytesize);
        return res;
    }
    if (dptr != NULL && *dptr != 0) {
        if (!vgpu_record_allocation((uint64_t)(*dptr), current_cuda_ctx_owner(), bytesize, VGPU_KIND_CUDA_DEVPTR)) {
            pfn_cuMemFree free_fn = ENSURE_CUDA_FN(g_real_cuMemFree_v2, pfn_cuMemFree, "cuMemFree_v2");
            if (free_fn != NULL) free_fn(*dptr);
            *dptr = 0;
            vgpu_rollback_memory(bytesize);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
    }
    return res;
}

static CUresult beta9_cuMemAllocPitch_v2(CUdeviceptr *dptr, size_t *pPitch, size_t WidthInBytes, size_t Height, unsigned int ElementSizeBytes) {
    vgpu_ensure_init();
    pfn_cuMemAllocPitch fn = ENSURE_CUDA_FN(g_real_cuMemAllocPitch_v2, pfn_cuMemAllocPitch, "cuMemAllocPitch_v2");
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    uint64_t est = vgpu_mul_sat((uint64_t)WidthInBytes, (uint64_t)Height);
    if (!vgpu_reserve_memory(est)) return CUDA_ERROR_OUT_OF_MEMORY;
    CUresult res = fn(dptr, pPitch, WidthInBytes, Height, ElementSizeBytes);
    if (res != CUDA_SUCCESS) {
        vgpu_rollback_memory(est);
        return res;
    }
    uint64_t actual = est;
    if (pPitch != NULL) {
        uint64_t pitched = vgpu_mul_sat((uint64_t)(*pPitch), (uint64_t)Height);
        if (pitched > est) {
            actual = pitched;
            uint64_t extra = actual - est;
            if (!vgpu_reserve_memory(extra)) {
                pfn_cuMemFree free_fn = ENSURE_CUDA_FN(g_real_cuMemFree_v2, pfn_cuMemFree, "cuMemFree_v2");
                if (dptr != NULL && free_fn != NULL) {
                    free_fn(*dptr);
                    *dptr = 0;
                }
                vgpu_rollback_memory(est);
                return CUDA_ERROR_OUT_OF_MEMORY;
            }
        }
    }
    if (dptr != NULL && *dptr != 0) {
        if (!vgpu_record_allocation((uint64_t)(*dptr), current_cuda_ctx_owner(), actual, VGPU_KIND_CUDA_DEVPTR)) {
            pfn_cuMemFree free_fn = ENSURE_CUDA_FN(g_real_cuMemFree_v2, pfn_cuMemFree, "cuMemFree_v2");
            if (free_fn != NULL) free_fn(*dptr);
            *dptr = 0;
            vgpu_rollback_memory(actual);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
    }
    return res;
}

static CUresult beta9_cuMemAllocManaged(CUdeviceptr *dptr, size_t bytesize, unsigned int flags) {
    vgpu_ensure_init();
    pfn_cuMemAllocManaged fn = ENSURE_CUDA_FN(g_real_cuMemAllocManaged, pfn_cuMemAllocManaged, "cuMemAllocManaged");
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    if (!vgpu_reserve_memory(bytesize)) return CUDA_ERROR_OUT_OF_MEMORY;
    CUresult res = fn(dptr, bytesize, flags);
    if (res != CUDA_SUCCESS) {
        vgpu_rollback_memory(bytesize);
        return res;
    }
    if (dptr != NULL && *dptr != 0) {
        if (!vgpu_record_allocation((uint64_t)(*dptr), current_cuda_ctx_owner(), bytesize, VGPU_KIND_CUDA_DEVPTR)) {
            pfn_cuMemFree free_fn = ENSURE_CUDA_FN(g_real_cuMemFree_v2, pfn_cuMemFree, "cuMemFree_v2");
            if (free_fn != NULL) free_fn(*dptr);
            *dptr = 0;
            vgpu_rollback_memory(bytesize);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
    }
    return res;
}

static CUresult mem_alloc_async_common(pfn_cuMemAllocAsync *real_fn_slot, const char *sym, CUdeviceptr *dptr, size_t bytesize, CUstream hStream) {
    vgpu_ensure_init();
    pfn_cuMemAllocAsync fn = CUDA_LOAD_FN(*real_fn_slot);
    if (fn == NULL) {
        fn = (pfn_cuMemAllocAsync)resolve_cuda_symbol(sym);
        if (fn != NULL) CUDA_STORE_FN(*real_fn_slot, fn);
    }
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    if (!vgpu_reserve_memory(bytesize)) return CUDA_ERROR_OUT_OF_MEMORY;
    CUresult res = fn(dptr, bytesize, hStream);
    if (res != CUDA_SUCCESS) {
        vgpu_rollback_memory(bytesize);
        return res;
    }
    if (dptr != NULL && *dptr != 0) {
        if (!vgpu_record_allocation((uint64_t)(*dptr), current_cuda_ctx_owner(), bytesize, VGPU_KIND_CUDA_DEVPTR)) {
            pfn_cuMemFreeAsync free_fn = ENSURE_CUDA_FN(g_real_cuMemFreeAsync, pfn_cuMemFreeAsync, "cuMemFreeAsync");
            if (free_fn != NULL) free_fn(*dptr, hStream);
            *dptr = 0;
            vgpu_rollback_memory(bytesize);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
    }
    return res;
}

static CUresult beta9_cuMemAllocAsync(CUdeviceptr *dptr, size_t bytesize, CUstream hStream) {
    return mem_alloc_async_common(&g_real_cuMemAllocAsync, "cuMemAllocAsync", dptr, bytesize, hStream);
}

static CUresult beta9_cuMemAllocAsync_ptsz(CUdeviceptr *dptr, size_t bytesize, CUstream hStream) {
    return mem_alloc_async_common(&g_real_cuMemAllocAsync_ptsz, "cuMemAllocAsync_ptsz", dptr, bytesize, hStream);
}

static CUresult mem_alloc_pool_async_common(pfn_cuMemAllocFromPoolAsync *real_fn_slot, const char *sym, CUdeviceptr *dptr, size_t bytesize, CUmemoryPool pool, CUstream hStream) {
    vgpu_ensure_init();
    pfn_cuMemAllocFromPoolAsync fn = CUDA_LOAD_FN(*real_fn_slot);
    if (fn == NULL) {
        fn = (pfn_cuMemAllocFromPoolAsync)resolve_cuda_symbol(sym);
        if (fn != NULL) CUDA_STORE_FN(*real_fn_slot, fn);
    }
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    if (!vgpu_reserve_memory(bytesize)) return CUDA_ERROR_OUT_OF_MEMORY;
    CUresult res = fn(dptr, bytesize, pool, hStream);
    if (res != CUDA_SUCCESS) {
        vgpu_rollback_memory(bytesize);
        return res;
    }
    if (dptr != NULL && *dptr != 0) {
        if (!vgpu_record_allocation((uint64_t)(*dptr), current_cuda_ctx_owner(), bytesize, VGPU_KIND_CUDA_DEVPTR)) {
            pfn_cuMemFreeAsync free_fn = ENSURE_CUDA_FN(g_real_cuMemFreeAsync, pfn_cuMemFreeAsync, "cuMemFreeAsync");
            if (free_fn != NULL) free_fn(*dptr, hStream);
            *dptr = 0;
            vgpu_rollback_memory(bytesize);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
    }
    return res;
}

static CUresult beta9_cuMemAllocFromPoolAsync(CUdeviceptr *dptr, size_t bytesize, CUmemoryPool pool, CUstream hStream) {
    return mem_alloc_pool_async_common(&g_real_cuMemAllocFromPoolAsync, "cuMemAllocFromPoolAsync", dptr, bytesize, pool, hStream);
}

static CUresult beta9_cuMemAllocFromPoolAsync_ptsz(CUdeviceptr *dptr, size_t bytesize, CUmemoryPool pool, CUstream hStream) {
    return mem_alloc_pool_async_common(&g_real_cuMemAllocFromPoolAsync_ptsz, "cuMemAllocFromPoolAsync_ptsz", dptr, bytesize, pool, hStream);
}

static CUresult beta9_cuMemCreate(CUmemGenericAllocationHandle *handle, size_t size, const void *prop, unsigned long long flags) {
    vgpu_ensure_init();
    pfn_cuMemCreate fn = ENSURE_CUDA_FN(g_real_cuMemCreate, pfn_cuMemCreate, "cuMemCreate");
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    if (!vgpu_is_enabled()) {
        return fn(handle, size, prop, flags);
    }
    if (!vgpu_reserve_memory(size)) return CUDA_ERROR_OUT_OF_MEMORY;
    CUresult res = fn(handle, size, prop, flags);
    if (res != CUDA_SUCCESS) {
        vgpu_rollback_memory(size);
        return res;
    }
    if (handle != NULL && *handle != 0) {
        uint64_t alloc_id = vmm_next_alloc_id();
        if (!vmm_register_handle(alloc_id, *handle, size)) {
            pfn_cuMemRelease rel_fn = ENSURE_CUDA_FN(g_real_cuMemRelease, pfn_cuMemRelease, "cuMemRelease");
            if (rel_fn != NULL) rel_fn(*handle);
            *handle = 0;
            vgpu_rollback_memory(size);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        if (!vgpu_record_allocation(alloc_id, 0, size, VGPU_KIND_CUDA_VMM)) {
            vmm_unregister_handle(alloc_id);
            pfn_cuMemRelease rel_fn = ENSURE_CUDA_FN(g_real_cuMemRelease, pfn_cuMemRelease, "cuMemRelease");
            if (rel_fn != NULL) rel_fn(*handle);
            *handle = 0;
            vgpu_rollback_memory(size);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
    }
    return res;
}

static CUresult beta9_cuMemMap(CUdeviceptr ptr, size_t size, size_t offset, CUmemGenericAllocationHandle handle, unsigned long long flags) {
    vgpu_ensure_init();
    pfn_cuMemMap fn = ENSURE_CUDA_FN(g_real_cuMemMap, pfn_cuMemMap, "cuMemMap");
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    CUresult res = fn(ptr, size, offset, handle, flags);
    if (res == CUDA_SUCCESS && handle != 0 && vgpu_is_enabled()) {
        if (!vmm_record_map(ptr, size, handle)) {
            pfn_cuMemUnmap unmap_fn = ENSURE_CUDA_FN(g_real_cuMemUnmap, pfn_cuMemUnmap, "cuMemUnmap");
            if (unmap_fn != NULL) unmap_fn(ptr, size);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
    }
    return res;
}

static CUresult beta9_cuMemUnmap(CUdeviceptr ptr, size_t size) {
    vgpu_ensure_init();
    pfn_cuMemUnmap fn = ENSURE_CUDA_FN(g_real_cuMemUnmap, pfn_cuMemUnmap, "cuMemUnmap");
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    if (!vgpu_is_enabled() || size == 0) {
        return fn(ptr, size);
    }
    /*
     * Snapshot map_seq before calling the driver, then release mappings/quota
     * ONLY on CUDA_SUCCESS so invalid calls (e.g. cuMemUnmap(0, UINT64_MAX))
     * cannot wipe tracked VMM VRAM and concurrent cuMemMap reusing the VA
     * after fn() gets a higher map_seq and is untouched.
     */
    uint64_t cutoff_seq = __atomic_load_n(&g_next_vmm_map_seq, __ATOMIC_ACQUIRE);
    CUresult res = fn(ptr, size);
    if (res == CUDA_SUCCESS) {
        vmm_unmap_range(ptr, size, cutoff_seq);
    }
    return res;
}

static CUresult beta9_cuMemRetainAllocationHandle(CUmemGenericAllocationHandle *handle, void *addr) {
    vgpu_ensure_init();
    pfn_cuMemRetainAllocationHandle fn = ENSURE_CUDA_FN(g_real_cuMemRetainAllocationHandle, pfn_cuMemRetainAllocationHandle, "cuMemRetainAllocationHandle");
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    CUresult res = fn(handle, addr);
    if (res == CUDA_SUCCESS && handle != NULL && *handle != 0 && vgpu_is_enabled()) {
        vmm_retain_handle_from_addr(addr, *handle);
    }
    return res;
}

static CUresult beta9_cuMemRelease(CUmemGenericAllocationHandle handle) {
    vgpu_ensure_init();
    pfn_cuMemRelease fn = ENSURE_CUDA_FN(g_real_cuMemRelease, pfn_cuMemRelease, "cuMemRelease");
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    if (!vgpu_is_enabled()) {
        return fn(handle);
    }
    vmm_handle_entry_t saved;
    memset(&saved, 0, sizeof(saved));
    bool freed_all = false;
    bool detached = (handle != 0) ? vmm_detach_handle_ref(handle, &saved, &freed_all) : false;
    uint64_t released = 0;
    if (detached && freed_all) {
        released = vgpu_release_allocation(saved.alloc_id, 0, VGPU_KIND_CUDA_VMM);
    }
    CUresult res = fn(handle);
    if (res != CUDA_SUCCESS && detached) {
        vmm_restore_handle_ref(&saved, freed_all);
        if (freed_all && released > 0) {
            vgpu_restore_allocation(saved.alloc_id, 0, released, VGPU_KIND_CUDA_VMM);
        }
    }
    return res;
}

static CUresult beta9_cuMemFree_v2(CUdeviceptr dptr) {
    vgpu_ensure_init();
    pfn_cuMemFree fn = ENSURE_CUDA_FN(g_real_cuMemFree_v2, pfn_cuMemFree, "cuMemFree_v2");
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    /* Remove entry BEFORE driver free to avoid handle-reuse race across threads */
    uint64_t orig_owner = 0;
    uint64_t released = vgpu_release_allocation_ex((uint64_t)dptr, 0, VGPU_KIND_CUDA_DEVPTR, &orig_owner);
    CUresult res = fn(dptr);
    if (res != CUDA_SUCCESS && released > 0) {
        vgpu_restore_allocation((uint64_t)dptr, orig_owner, released, VGPU_KIND_CUDA_DEVPTR);
    }
    return res;
}

static CUresult mem_free_async_common(pfn_cuMemFreeAsync *real_fn_slot, const char *sym, CUdeviceptr dptr, CUstream hStream) {
    vgpu_ensure_init();
    pfn_cuMemFreeAsync fn = CUDA_LOAD_FN(*real_fn_slot);
    if (fn == NULL) {
        fn = (pfn_cuMemFreeAsync)resolve_cuda_symbol(sym);
        if (fn != NULL) CUDA_STORE_FN(*real_fn_slot, fn);
    }
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    uint64_t orig_owner = 0;
    uint64_t released = vgpu_release_allocation_ex((uint64_t)dptr, 0, VGPU_KIND_CUDA_DEVPTR, &orig_owner);
    CUresult res = fn(dptr, hStream);
    if (res != CUDA_SUCCESS && released > 0) {
        vgpu_restore_allocation((uint64_t)dptr, orig_owner, released, VGPU_KIND_CUDA_DEVPTR);
    }
    return res;
}

static CUresult beta9_cuMemFreeAsync(CUdeviceptr dptr, CUstream hStream) {
    return mem_free_async_common(&g_real_cuMemFreeAsync, "cuMemFreeAsync", dptr, hStream);
}

static CUresult beta9_cuMemFreeAsync_ptsz(CUdeviceptr dptr, CUstream hStream) {
    return mem_free_async_common(&g_real_cuMemFreeAsync_ptsz, "cuMemFreeAsync_ptsz", dptr, hStream);
}

static CUresult beta9_cuArrayCreate_v2(CUarray *pHandle, const CUDA_ARRAY_DESCRIPTOR *pAllocateArray) {
    vgpu_ensure_init();
    pfn_cuArrayCreate fn = ENSURE_CUDA_FN(g_real_cuArrayCreate_v2, pfn_cuArrayCreate, "cuArrayCreate_v2");
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    uint64_t bytes = array2d_size_bytes(pAllocateArray);
    if (!vgpu_reserve_memory(bytes)) return CUDA_ERROR_OUT_OF_MEMORY;
    CUresult res = fn(pHandle, pAllocateArray);
    if (res != CUDA_SUCCESS) {
        vgpu_rollback_memory(bytes);
        return res;
    }
    if (pHandle != NULL && *pHandle != NULL) {
        if (!vgpu_record_allocation((uint64_t)(uintptr_t)(*pHandle), current_cuda_ctx_owner(), bytes, VGPU_KIND_CUDA_ARRAY)) {
            pfn_cuArrayDestroy destroy_fn = ENSURE_CUDA_FN(g_real_cuArrayDestroy, pfn_cuArrayDestroy, "cuArrayDestroy");
            if (destroy_fn != NULL) destroy_fn(*pHandle);
            *pHandle = NULL;
            vgpu_rollback_memory(bytes);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
    }
    return res;
}

static CUresult beta9_cuArray3DCreate_v2(CUarray *pHandle, const CUDA_ARRAY3D_DESCRIPTOR *pAllocateArray) {
    vgpu_ensure_init();
    pfn_cuArray3DCreate fn = ENSURE_CUDA_FN(g_real_cuArray3DCreate_v2, pfn_cuArray3DCreate, "cuArray3DCreate_v2");
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    uint64_t bytes = array3d_size_bytes(pAllocateArray);
    if (!vgpu_reserve_memory(bytes)) return CUDA_ERROR_OUT_OF_MEMORY;
    CUresult res = fn(pHandle, pAllocateArray);
    if (res != CUDA_SUCCESS) {
        vgpu_rollback_memory(bytes);
        return res;
    }
    if (pHandle != NULL && *pHandle != NULL) {
        if (!vgpu_record_allocation((uint64_t)(uintptr_t)(*pHandle), current_cuda_ctx_owner(), bytes, VGPU_KIND_CUDA_ARRAY)) {
            pfn_cuArrayDestroy destroy_fn = ENSURE_CUDA_FN(g_real_cuArrayDestroy, pfn_cuArrayDestroy, "cuArrayDestroy");
            if (destroy_fn != NULL) destroy_fn(*pHandle);
            *pHandle = NULL;
            vgpu_rollback_memory(bytes);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
    }
    return res;
}

static CUresult beta9_cuArrayDestroy(CUarray hArray) {
    vgpu_ensure_init();
    pfn_cuArrayDestroy fn = ENSURE_CUDA_FN(g_real_cuArrayDestroy, pfn_cuArrayDestroy, "cuArrayDestroy");
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    uint64_t orig_owner = 0;
    uint64_t released = vgpu_release_allocation_ex((uint64_t)(uintptr_t)hArray, 0, VGPU_KIND_CUDA_ARRAY, &orig_owner);
    CUresult res = fn(hArray);
    if (res != CUDA_SUCCESS && released > 0) {
        vgpu_restore_allocation((uint64_t)(uintptr_t)hArray, orig_owner, released, VGPU_KIND_CUDA_ARRAY);
    }
    return res;
}

static CUresult beta9_cuMipmappedArrayCreate(CUmipmappedArray *pHandle, const CUDA_ARRAY3D_DESCRIPTOR *pMipmappedArrayDesc, unsigned int numMipmapLevels) {
    vgpu_ensure_init();
    pfn_cuMipmappedArrayCreate fn = ENSURE_CUDA_FN(g_real_cuMipmappedArrayCreate, pfn_cuMipmappedArrayCreate, "cuMipmappedArrayCreate");
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    uint64_t base = array3d_size_bytes(pMipmappedArrayDesc);
    uint64_t bytes = (numMipmapLevels > 1) ? vgpu_add_sat(base, base / 3ULL) : base;
    if (!vgpu_reserve_memory(bytes)) return CUDA_ERROR_OUT_OF_MEMORY;
    CUresult res = fn(pHandle, pMipmappedArrayDesc, numMipmapLevels);
    if (res != CUDA_SUCCESS) {
        vgpu_rollback_memory(bytes);
        return res;
    }
    if (pHandle != NULL && *pHandle != NULL) {
        if (!vgpu_record_allocation((uint64_t)(uintptr_t)(*pHandle), current_cuda_ctx_owner(), bytes, VGPU_KIND_CUDA_MIPARRAY)) {
            pfn_cuMipmappedArrayDestroy destroy_fn = ENSURE_CUDA_FN(g_real_cuMipmappedArrayDestroy, pfn_cuMipmappedArrayDestroy, "cuMipmappedArrayDestroy");
            if (destroy_fn != NULL) destroy_fn(*pHandle);
            *pHandle = NULL;
            vgpu_rollback_memory(bytes);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
    }
    return res;
}

static CUresult beta9_cuMipmappedArrayDestroy(CUmipmappedArray hMipmappedArray) {
    vgpu_ensure_init();
    pfn_cuMipmappedArrayDestroy fn = ENSURE_CUDA_FN(g_real_cuMipmappedArrayDestroy, pfn_cuMipmappedArrayDestroy, "cuMipmappedArrayDestroy");
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    uint64_t orig_owner = 0;
    uint64_t released = vgpu_release_allocation_ex((uint64_t)(uintptr_t)hMipmappedArray, 0, VGPU_KIND_CUDA_MIPARRAY, &orig_owner);
    CUresult res = fn(hMipmappedArray);
    if (res != CUDA_SUCCESS && released > 0) {
        vgpu_restore_allocation((uint64_t)(uintptr_t)hMipmappedArray, orig_owner, released, VGPU_KIND_CUDA_MIPARRAY);
    }
    return res;
}

static void release_cuda_ctx_allocations(uint64_t ctx_owner) {
    if (ctx_owner == 0) {
        return;
    }
    vgpu_release_by_owner(ctx_owner, VGPU_KIND_CUDA_DEVPTR);
    vgpu_release_by_owner(ctx_owner, VGPU_KIND_CUDA_ARRAY);
    vgpu_release_by_owner(ctx_owner, VGPU_KIND_CUDA_MIPARRAY);
}

static CUresult beta9_cuCtxDestroy_v2(CUcontext ctx) {
    vgpu_ensure_init();
    pfn_cuCtxDestroy fn = ENSURE_CUDA_FN(g_real_cuCtxDestroy_v2, pfn_cuCtxDestroy, "cuCtxDestroy_v2");
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    uint64_t owner_id = (ctx != NULL && vgpu_is_enabled()) ? cuda_detach_ctx_owner(ctx) : 0;
    CUresult res = fn(ctx);
    if (owner_id != 0) {
        if (res == CUDA_SUCCESS) {
            release_cuda_ctx_allocations(owner_id);
        } else {
            cuda_restore_ctx_owner(ctx, owner_id);
        }
    }
    return res;
}

static CUresult beta9_cuDevicePrimaryCtxRetain(CUcontext *pctx, CUdevice dev) {
    vgpu_ensure_init();
    pfn_cuDevicePrimaryCtxRetain fn = ENSURE_CUDA_FN(g_real_cuDevicePrimaryCtxRetain, pfn_cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    CUresult res = fn(pctx, dev);
    if (res == CUDA_SUCCESS && pctx != NULL && *pctx != NULL && dev >= 0 && dev < CUDA_MAX_DEVS) {
        (void)cuda_ctx_owner_id(*pctx);
        __atomic_store_n(&g_primary_ctx_by_dev[dev], (uint64_t)(uintptr_t)(*pctx), __ATOMIC_RELEASE);
    }
    return res;
}

static CUresult beta9_cuDevicePrimaryCtxReset_v2(CUdevice dev) {
    vgpu_ensure_init();
    pfn_cuDevicePrimaryCtxReset fn = ENSURE_CUDA_FN(g_real_cuDevicePrimaryCtxReset_v2, pfn_cuDevicePrimaryCtxReset, "cuDevicePrimaryCtxReset_v2");
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    uint64_t target_ctx = 0;
    uint64_t owner_id = 0;
    if (dev >= 0 && dev < CUDA_MAX_DEVS && vgpu_is_enabled()) {
        target_ctx = __atomic_load_n(&g_primary_ctx_by_dev[dev], __ATOMIC_ACQUIRE);
        if (target_ctx != 0) {
            owner_id = cuda_detach_ctx_owner((CUcontext)(uintptr_t)target_ctx);
        }
    }
    CUresult res = fn(dev);
    if (res == CUDA_SUCCESS) {
        if (target_ctx != 0) {
            uint64_t expected = target_ctx;
            (void)__atomic_compare_exchange_n(&g_primary_ctx_by_dev[dev], &expected, 0ULL,
                                              false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
        }
        if (owner_id != 0) {
            release_cuda_ctx_allocations(owner_id);
        }
    } else if (owner_id != 0) {
        cuda_restore_ctx_owner((CUcontext)(uintptr_t)target_ctx, owner_id);
    }
    return res;
}

static CUresult beta9_cuMemGetInfo_v2(size_t *free_mem, size_t *total_mem) {
    vgpu_ensure_init();
    pfn_cuMemGetInfo fn = ENSURE_CUDA_FN(g_real_cuMemGetInfo_v2, pfn_cuMemGetInfo, "cuMemGetInfo_v2");
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    size_t real_free = 0, real_total = 0;
    CUresult res = fn(&real_free, &real_total);
    if (res != CUDA_SUCCESS) return res;
    if (!vgpu_is_enabled()) {
        if (free_mem) *free_mem = real_free;
        if (total_mem) *total_mem = real_total;
        return CUDA_SUCCESS;
    }
    uint64_t limit = vgpu_effective_memory_limit((uint64_t)real_total);
    uint64_t used = vgpu_current_used_bytes();
    uint64_t vfree = (limit > used) ? (limit - used) : 0;
    if (vfree > (uint64_t)real_free) vfree = (uint64_t)real_free;
    if (free_mem) *free_mem = (size_t)vfree;
    if (total_mem) *total_mem = (size_t)limit;
    return CUDA_SUCCESS;
}

static CUresult beta9_cuDeviceTotalMem_v2(size_t *bytes, CUdevice dev) {
    vgpu_ensure_init();
    pfn_cuDeviceTotalMem fn = ENSURE_CUDA_FN(g_real_cuDeviceTotalMem_v2, pfn_cuDeviceTotalMem, "cuDeviceTotalMem_v2");
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    size_t real_total = 0;
    CUresult res = fn(&real_total, dev);
    if (res != CUDA_SUCCESS) return res;
    if (!vgpu_is_enabled()) {
        if (bytes) *bytes = real_total;
        return CUDA_SUCCESS;
    }
    if (bytes) *bytes = (size_t)vgpu_effective_memory_limit((uint64_t)real_total);
    return CUDA_SUCCESS;
}

static CUresult beta9_cuLaunchKernel(CUfunction f,
                                     unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                     unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                     unsigned int sharedMemBytes, CUstream hStream, void **kernelParams, void **extra) {
    vgpu_ensure_init();
    pfn_cuLaunchKernel fn = ENSURE_CUDA_FN(g_real_cuLaunchKernel, pfn_cuLaunchKernel, "cuLaunchKernel");
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    CUresult res = fn(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
                      sharedMemBytes, hStream, kernelParams, extra);
    if (res == CUDA_SUCCESS) cuda_throttle_post_launch(gridDimX, gridDimY, gridDimZ, hStream, false);
    return res;
}

static CUresult beta9_cuLaunchKernel_ptsz(CUfunction f,
                                          unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                          unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                          unsigned int sharedMemBytes, CUstream hStream, void **kernelParams, void **extra) {
    vgpu_ensure_init();
    pfn_cuLaunchKernel fn = ENSURE_CUDA_FN(g_real_cuLaunchKernel_ptsz, pfn_cuLaunchKernel, "cuLaunchKernel_ptsz");
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    CUresult res = fn(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
                      sharedMemBytes, hStream, kernelParams, extra);
    if (res == CUDA_SUCCESS) cuda_throttle_post_launch(gridDimX, gridDimY, gridDimZ, hStream, true);
    return res;
}

static CUresult beta9_cuLaunchCooperativeKernel(CUfunction f,
                                                unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                                unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                                unsigned int sharedMemBytes, CUstream hStream, void **kernelParams) {
    vgpu_ensure_init();
    pfn_cuLaunchCooperativeKernel fn = ENSURE_CUDA_FN(g_real_cuLaunchCooperativeKernel, pfn_cuLaunchCooperativeKernel, "cuLaunchCooperativeKernel");
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    CUresult res = fn(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
                      sharedMemBytes, hStream, kernelParams);
    if (res == CUDA_SUCCESS) cuda_throttle_post_launch(gridDimX, gridDimY, gridDimZ, hStream, false);
    return res;
}

static CUresult beta9_cuLaunchCooperativeKernel_ptsz(CUfunction f,
                                                     unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                                     unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                                     unsigned int sharedMemBytes, CUstream hStream, void **kernelParams) {
    vgpu_ensure_init();
    pfn_cuLaunchCooperativeKernel fn = ENSURE_CUDA_FN(g_real_cuLaunchCooperativeKernel_ptsz, pfn_cuLaunchCooperativeKernel, "cuLaunchCooperativeKernel_ptsz");
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    CUresult res = fn(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
                      sharedMemBytes, hStream, kernelParams);
    if (res == CUDA_SUCCESS) cuda_throttle_post_launch(gridDimX, gridDimY, gridDimZ, hStream, true);
    return res;
}

static CUresult beta9_cuLaunchKernelEx(const CUlaunchConfig *config, CUfunction f, void **kernelParams, void **extra) {
    vgpu_ensure_init();
    pfn_cuLaunchKernelEx fn = ENSURE_CUDA_FN(g_real_cuLaunchKernelEx, pfn_cuLaunchKernelEx, "cuLaunchKernelEx");
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    CUresult res = fn(config, f, kernelParams, extra);
    if (res == CUDA_SUCCESS && config != NULL) cuda_throttle_post_launch(config->gridDimX, config->gridDimY, config->gridDimZ, config->hStream, false);
    return res;
}

static CUresult beta9_cuLaunchKernelEx_ptsz(const CUlaunchConfig *config, CUfunction f, void **kernelParams, void **extra) {
    vgpu_ensure_init();
    pfn_cuLaunchKernelEx fn = ENSURE_CUDA_FN(g_real_cuLaunchKernelEx_ptsz, pfn_cuLaunchKernelEx, "cuLaunchKernelEx_ptsz");
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    CUresult res = fn(config, f, kernelParams, extra);
    if (res == CUDA_SUCCESS && config != NULL) cuda_throttle_post_launch(config->gridDimX, config->gridDimY, config->gridDimZ, config->hStream, true);
    return res;
}

/* NVML interceptors */

static nvmlReturn_t beta9_nvmlDeviceGetMemoryInfo(nvmlDevice_t device, nvmlMemory_t *memory) {
    vgpu_ensure_init();
    pfn_nvmlDeviceGetMemoryInfo fn = CUDA_LOAD_FN(g_real_nvmlDeviceGetMemoryInfo);
    if (fn == NULL) {
        fn = (pfn_nvmlDeviceGetMemoryInfo)resolve_nvml_symbol("nvmlDeviceGetMemoryInfo");
        if (fn != NULL) CUDA_STORE_FN(g_real_nvmlDeviceGetMemoryInfo, fn);
    }
    if (fn == NULL) return 1;
    nvmlReturn_t res = fn(device, memory);
    if (res != NVML_SUCCESS || memory == NULL || !vgpu_is_enabled()) return res;
    uint64_t limit = vgpu_effective_memory_limit((uint64_t)memory->total);
    uint64_t used = vgpu_current_used_bytes();
    if (used > limit) used = limit;
    uint64_t vfree = limit - used;
    if (vfree > (uint64_t)memory->free) vfree = (uint64_t)memory->free;
    /* Maintain NVML v1 invariant: total == used + free */
    memory->total = limit;
    memory->free = vfree;
    memory->used = limit - vfree;
    return NVML_SUCCESS;
}

static nvmlReturn_t beta9_nvmlDeviceGetMemoryInfo_v2(nvmlDevice_t device, nvmlMemory_v2_t *memory) {
    vgpu_ensure_init();
    pfn_nvmlDeviceGetMemoryInfo_v2 fn = CUDA_LOAD_FN(g_real_nvmlDeviceGetMemoryInfo_v2);
    if (fn == NULL) {
        fn = (pfn_nvmlDeviceGetMemoryInfo_v2)resolve_nvml_symbol("nvmlDeviceGetMemoryInfo_v2");
        if (fn != NULL) CUDA_STORE_FN(g_real_nvmlDeviceGetMemoryInfo_v2, fn);
    }
    if (fn == NULL) return 1;
    nvmlReturn_t res = fn(device, memory);
    if (res != NVML_SUCCESS || memory == NULL || !vgpu_is_enabled()) return res;
    uint64_t limit = vgpu_effective_memory_limit((uint64_t)memory->total);
    uint64_t used = vgpu_current_used_bytes();
    if (used > limit) used = limit;
    uint64_t vfree = limit - used;
    if (vfree > (uint64_t)memory->free) vfree = (uint64_t)memory->free;
    uint64_t deficit = (limit - vfree > used) ? (limit - vfree - used) : 0;
    /* Maintain NVML v2 invariant: total == used + free + reserved */
    memory->total = limit;
    memory->used = used;
    memory->free = vfree;
    memory->reserved = deficit;
    return NVML_SUCCESS;
}

static CUresult beta9_cuGetProcAddress(const char *symbol, void **pfn, int cudaVersion, uint64_t flags);
static CUresult beta9_cuGetProcAddress_v2(const char *symbol, void **pfn, int cudaVersion, uint64_t flags, int *symbolStatus);

#define SAVE_CUDA_REAL_AND_RETURN(field, type, hook_fn)          \
    do {                                                         \
        if (real_fn != NULL && !vgpu_is_self_addr(real_fn)) {    \
            if (CUDA_LOAD_FN(field) == NULL) {                   \
                CUDA_STORE_FN(field, (type)real_fn);             \
            }                                                    \
        }                                                        \
        return (void *)(hook_fn);                                \
    } while (0)

void *vgpu_lookup_cuda_nvml_hook(const char *symbol, int cudaVersion, uint64_t flags, void *real_fn, bool from_dlsym) {
    if (symbol == NULL) return NULL;
    bool ptsz = (flags & CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM) != 0;
    /*
     * Unsuffixed v1 symbols resolved via dlsym() from libcuda.so.1 have 32-bit
     * ABI and must NEVER be aliased to _v2 64-bit pointers. Only treat
     * unsuffixed names as v2 when resolved through cuGetProcAddress* with
     * cudaVersion >= 3020.
     */
    bool modern_unsuffixed = (!from_dlsym && cudaVersion >= 3020);

    if (strcmp(symbol, "cuGetProcAddress") == 0) {
        if (!from_dlsym && cudaVersion >= 12000) {
            SAVE_CUDA_REAL_AND_RETURN(g_real_cuGetProcAddress_v2, pfn_cuGetProcAddress_v2, beta9_cuGetProcAddress_v2);
        }
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuGetProcAddress, pfn_cuGetProcAddress, beta9_cuGetProcAddress);
    }
    if (strcmp(symbol, "cuGetProcAddress_v2") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuGetProcAddress_v2, pfn_cuGetProcAddress_v2, beta9_cuGetProcAddress_v2);
    }
    if (strcmp(symbol, "cuMemAlloc_v2") == 0 || (modern_unsuffixed && strcmp(symbol, "cuMemAlloc") == 0)) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemAlloc_v2, pfn_cuMemAlloc, beta9_cuMemAlloc_v2);
    }
    if (strcmp(symbol, "cuMemAllocPitch_v2") == 0 || (modern_unsuffixed && strcmp(symbol, "cuMemAllocPitch") == 0)) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemAllocPitch_v2, pfn_cuMemAllocPitch, beta9_cuMemAllocPitch_v2);
    }
    if (strcmp(symbol, "cuMemAllocManaged") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemAllocManaged, pfn_cuMemAllocManaged, beta9_cuMemAllocManaged);
    }
    if (strcmp(symbol, "cuMemAllocAsync") == 0) {
        if (ptsz) { SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemAllocAsync_ptsz, pfn_cuMemAllocAsync, beta9_cuMemAllocAsync_ptsz); }
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemAllocAsync, pfn_cuMemAllocAsync, beta9_cuMemAllocAsync);
    }
    if (strcmp(symbol, "cuMemAllocAsync_ptsz") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemAllocAsync_ptsz, pfn_cuMemAllocAsync, beta9_cuMemAllocAsync_ptsz);
    }
    if (strcmp(symbol, "cuMemAllocFromPoolAsync") == 0) {
        if (ptsz) { SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemAllocFromPoolAsync_ptsz, pfn_cuMemAllocFromPoolAsync, beta9_cuMemAllocFromPoolAsync_ptsz); }
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemAllocFromPoolAsync, pfn_cuMemAllocFromPoolAsync, beta9_cuMemAllocFromPoolAsync);
    }
    if (strcmp(symbol, "cuMemAllocFromPoolAsync_ptsz") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemAllocFromPoolAsync_ptsz, pfn_cuMemAllocFromPoolAsync, beta9_cuMemAllocFromPoolAsync_ptsz);
    }
    if (strcmp(symbol, "cuMemCreate") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemCreate, pfn_cuMemCreate, beta9_cuMemCreate);
    }
    if (strcmp(symbol, "cuMemMap") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemMap, pfn_cuMemMap, beta9_cuMemMap);
    }
    if (strcmp(symbol, "cuMemUnmap") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemUnmap, pfn_cuMemUnmap, beta9_cuMemUnmap);
    }
    if (strcmp(symbol, "cuMemRetainAllocationHandle") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemRetainAllocationHandle, pfn_cuMemRetainAllocationHandle, beta9_cuMemRetainAllocationHandle);
    }
    if (strcmp(symbol, "cuMemRelease") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemRelease, pfn_cuMemRelease, beta9_cuMemRelease);
    }
    if (strcmp(symbol, "cuMemFree_v2") == 0 || (modern_unsuffixed && strcmp(symbol, "cuMemFree") == 0)) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemFree_v2, pfn_cuMemFree, beta9_cuMemFree_v2);
    }
    if (strcmp(symbol, "cuMemFreeAsync") == 0) {
        if (ptsz) { SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemFreeAsync_ptsz, pfn_cuMemFreeAsync, beta9_cuMemFreeAsync_ptsz); }
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemFreeAsync, pfn_cuMemFreeAsync, beta9_cuMemFreeAsync);
    }
    if (strcmp(symbol, "cuMemFreeAsync_ptsz") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemFreeAsync_ptsz, pfn_cuMemFreeAsync, beta9_cuMemFreeAsync_ptsz);
    }
    if (strcmp(symbol, "cuArrayCreate_v2") == 0 || (modern_unsuffixed && strcmp(symbol, "cuArrayCreate") == 0)) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuArrayCreate_v2, pfn_cuArrayCreate, beta9_cuArrayCreate_v2);
    }
    if (strcmp(symbol, "cuArray3DCreate_v2") == 0 || (modern_unsuffixed && strcmp(symbol, "cuArray3DCreate") == 0)) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuArray3DCreate_v2, pfn_cuArray3DCreate, beta9_cuArray3DCreate_v2);
    }
    if (strcmp(symbol, "cuArrayDestroy") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuArrayDestroy, pfn_cuArrayDestroy, beta9_cuArrayDestroy);
    }
    if (strcmp(symbol, "cuMipmappedArrayCreate") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMipmappedArrayCreate, pfn_cuMipmappedArrayCreate, beta9_cuMipmappedArrayCreate);
    }
    if (strcmp(symbol, "cuMipmappedArrayDestroy") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMipmappedArrayDestroy, pfn_cuMipmappedArrayDestroy, beta9_cuMipmappedArrayDestroy);
    }
    if (strcmp(symbol, "cuCtxDestroy_v2") == 0 || (!from_dlsym && cudaVersion >= 4000 && strcmp(symbol, "cuCtxDestroy") == 0)) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuCtxDestroy_v2, pfn_cuCtxDestroy, beta9_cuCtxDestroy_v2);
    }
    if (strcmp(symbol, "cuDevicePrimaryCtxRetain") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuDevicePrimaryCtxRetain, pfn_cuDevicePrimaryCtxRetain, beta9_cuDevicePrimaryCtxRetain);
    }
    if (strcmp(symbol, "cuDevicePrimaryCtxReset_v2") == 0 || (!from_dlsym && cudaVersion >= 11000 && strcmp(symbol, "cuDevicePrimaryCtxReset") == 0)) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuDevicePrimaryCtxReset_v2, pfn_cuDevicePrimaryCtxReset, beta9_cuDevicePrimaryCtxReset_v2);
    }
    if (strcmp(symbol, "cuMemGetInfo_v2") == 0 || (modern_unsuffixed && strcmp(symbol, "cuMemGetInfo") == 0)) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemGetInfo_v2, pfn_cuMemGetInfo, beta9_cuMemGetInfo_v2);
    }
    if (strcmp(symbol, "cuDeviceTotalMem_v2") == 0 || (modern_unsuffixed && strcmp(symbol, "cuDeviceTotalMem") == 0)) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuDeviceTotalMem_v2, pfn_cuDeviceTotalMem, beta9_cuDeviceTotalMem_v2);
    }
    if (strcmp(symbol, "cuLaunchKernel") == 0) {
        if (ptsz) { SAVE_CUDA_REAL_AND_RETURN(g_real_cuLaunchKernel_ptsz, pfn_cuLaunchKernel, beta9_cuLaunchKernel_ptsz); }
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuLaunchKernel, pfn_cuLaunchKernel, beta9_cuLaunchKernel);
    }
    if (strcmp(symbol, "cuLaunchKernel_ptsz") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuLaunchKernel_ptsz, pfn_cuLaunchKernel, beta9_cuLaunchKernel_ptsz);
    }
    if (strcmp(symbol, "cuLaunchCooperativeKernel") == 0) {
        if (ptsz) { SAVE_CUDA_REAL_AND_RETURN(g_real_cuLaunchCooperativeKernel_ptsz, pfn_cuLaunchCooperativeKernel, beta9_cuLaunchCooperativeKernel_ptsz); }
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuLaunchCooperativeKernel, pfn_cuLaunchCooperativeKernel, beta9_cuLaunchCooperativeKernel);
    }
    if (strcmp(symbol, "cuLaunchCooperativeKernel_ptsz") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuLaunchCooperativeKernel_ptsz, pfn_cuLaunchCooperativeKernel, beta9_cuLaunchCooperativeKernel_ptsz);
    }
    if (strcmp(symbol, "cuLaunchKernelEx") == 0) {
        if (ptsz) { SAVE_CUDA_REAL_AND_RETURN(g_real_cuLaunchKernelEx_ptsz, pfn_cuLaunchKernelEx, beta9_cuLaunchKernelEx_ptsz); }
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuLaunchKernelEx, pfn_cuLaunchKernelEx, beta9_cuLaunchKernelEx);
    }
    if (strcmp(symbol, "cuLaunchKernelEx_ptsz") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuLaunchKernelEx_ptsz, pfn_cuLaunchKernelEx, beta9_cuLaunchKernelEx_ptsz);
    }
    if (strcmp(symbol, "nvmlDeviceGetMemoryInfo") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_nvmlDeviceGetMemoryInfo, pfn_nvmlDeviceGetMemoryInfo, beta9_nvmlDeviceGetMemoryInfo);
    }
    if (strcmp(symbol, "nvmlDeviceGetMemoryInfo_v2") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_nvmlDeviceGetMemoryInfo_v2, pfn_nvmlDeviceGetMemoryInfo_v2, beta9_nvmlDeviceGetMemoryInfo_v2);
    }
    return NULL;
}
#undef SAVE_CUDA_REAL_AND_RETURN

static CUresult beta9_cuGetProcAddress(const char *symbol, void **pfn, int cudaVersion, uint64_t flags) {
    vgpu_ensure_init();
    pfn_cuGetProcAddress fn = ENSURE_CUDA_FN(g_real_cuGetProcAddress, pfn_cuGetProcAddress, "cuGetProcAddress");
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    CUresult res = fn(symbol, pfn, cudaVersion, flags);
    if (res == CUDA_SUCCESS && vgpu_is_enabled() && pfn != NULL && *pfn != NULL && symbol != NULL) {
        void *hook = vgpu_lookup_cuda_nvml_hook(symbol, cudaVersion, flags, *pfn, false);
        if (hook != NULL) *pfn = hook;
    }
    return res;
}

static CUresult beta9_cuGetProcAddress_v2(const char *symbol, void **pfn, int cudaVersion, uint64_t flags, int *symbolStatus) {
    vgpu_ensure_init();
    pfn_cuGetProcAddress_v2 fn = ENSURE_CUDA_FN(g_real_cuGetProcAddress_v2, pfn_cuGetProcAddress_v2, "cuGetProcAddress_v2");
    if (fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    CUresult res = fn(symbol, pfn, cudaVersion, flags, symbolStatus);
    if (res == CUDA_SUCCESS && vgpu_is_enabled() && pfn != NULL && *pfn != NULL && symbol != NULL) {
        void *hook = vgpu_lookup_cuda_nvml_hook(symbol, cudaVersion, flags, *pfn, false);
        if (hook != NULL) *pfn = hook;
    }
    return res;
}

/* -------------------------------------------------------------------------
 * Exported LD_PRELOAD entry points (thin wrappers to internal static hooks)
 * ------------------------------------------------------------------------- */

VGPU_API CUresult cuGetProcAddress(const char *symbol, void **pfn, int cudaVersion, uint64_t flags) {
    return beta9_cuGetProcAddress(symbol, pfn, cudaVersion, flags);
}
VGPU_API CUresult cuGetProcAddress_v2(const char *symbol, void **pfn, int cudaVersion, uint64_t flags, int *symbolStatus) {
    return beta9_cuGetProcAddress_v2(symbol, pfn, cudaVersion, flags, symbolStatus);
}
VGPU_API CUresult cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize) {
    return beta9_cuMemAlloc_v2(dptr, bytesize);
}
VGPU_API CUresult cuMemAllocPitch_v2(CUdeviceptr *dptr, size_t *pPitch, size_t WidthInBytes, size_t Height, unsigned int ElementSizeBytes) {
    return beta9_cuMemAllocPitch_v2(dptr, pPitch, WidthInBytes, Height, ElementSizeBytes);
}
VGPU_API CUresult cuMemAllocManaged(CUdeviceptr *dptr, size_t bytesize, unsigned int flags) {
    return beta9_cuMemAllocManaged(dptr, bytesize, flags);
}
VGPU_API CUresult cuMemAllocAsync(CUdeviceptr *dptr, size_t bytesize, CUstream hStream) {
    return beta9_cuMemAllocAsync(dptr, bytesize, hStream);
}
VGPU_API CUresult cuMemAllocAsync_ptsz(CUdeviceptr *dptr, size_t bytesize, CUstream hStream) {
    return beta9_cuMemAllocAsync_ptsz(dptr, bytesize, hStream);
}
VGPU_API CUresult cuMemAllocFromPoolAsync(CUdeviceptr *dptr, size_t bytesize, CUmemoryPool pool, CUstream hStream) {
    return beta9_cuMemAllocFromPoolAsync(dptr, bytesize, pool, hStream);
}
VGPU_API CUresult cuMemAllocFromPoolAsync_ptsz(CUdeviceptr *dptr, size_t bytesize, CUmemoryPool pool, CUstream hStream) {
    return beta9_cuMemAllocFromPoolAsync_ptsz(dptr, bytesize, pool, hStream);
}
VGPU_API CUresult cuMemCreate(CUmemGenericAllocationHandle *handle, size_t size, const void *prop, unsigned long long flags) {
    return beta9_cuMemCreate(handle, size, prop, flags);
}
VGPU_API CUresult cuMemMap(CUdeviceptr ptr, size_t size, size_t offset, CUmemGenericAllocationHandle handle, unsigned long long flags) {
    return beta9_cuMemMap(ptr, size, offset, handle, flags);
}
VGPU_API CUresult cuMemUnmap(CUdeviceptr ptr, size_t size) {
    return beta9_cuMemUnmap(ptr, size);
}
VGPU_API CUresult cuMemRetainAllocationHandle(CUmemGenericAllocationHandle *handle, void *addr) {
    return beta9_cuMemRetainAllocationHandle(handle, addr);
}
VGPU_API CUresult cuMemRelease(CUmemGenericAllocationHandle handle) {
    return beta9_cuMemRelease(handle);
}
VGPU_API CUresult cuMemFree_v2(CUdeviceptr dptr) {
    return beta9_cuMemFree_v2(dptr);
}
VGPU_API CUresult cuMemFreeAsync(CUdeviceptr dptr, CUstream hStream) {
    return beta9_cuMemFreeAsync(dptr, hStream);
}
VGPU_API CUresult cuMemFreeAsync_ptsz(CUdeviceptr dptr, CUstream hStream) {
    return beta9_cuMemFreeAsync_ptsz(dptr, hStream);
}
VGPU_API CUresult cuArrayCreate_v2(CUarray *pHandle, const CUDA_ARRAY_DESCRIPTOR *pAllocateArray) {
    return beta9_cuArrayCreate_v2(pHandle, pAllocateArray);
}
VGPU_API CUresult cuArray3DCreate_v2(CUarray *pHandle, const CUDA_ARRAY3D_DESCRIPTOR *pAllocateArray) {
    return beta9_cuArray3DCreate_v2(pHandle, pAllocateArray);
}
VGPU_API CUresult cuArrayDestroy(CUarray hArray) {
    return beta9_cuArrayDestroy(hArray);
}
VGPU_API CUresult cuMipmappedArrayCreate(CUmipmappedArray *pHandle, const CUDA_ARRAY3D_DESCRIPTOR *pMipmappedArrayDesc, unsigned int numMipmapLevels) {
    return beta9_cuMipmappedArrayCreate(pHandle, pMipmappedArrayDesc, numMipmapLevels);
}
VGPU_API CUresult cuMipmappedArrayDestroy(CUmipmappedArray hMipmappedArray) {
    return beta9_cuMipmappedArrayDestroy(hMipmappedArray);
}
VGPU_API CUresult cuCtxDestroy_v2(CUcontext ctx) {
    return beta9_cuCtxDestroy_v2(ctx);
}
VGPU_API CUresult cuDevicePrimaryCtxRetain(CUcontext *pctx, CUdevice dev) {
    return beta9_cuDevicePrimaryCtxRetain(pctx, dev);
}
VGPU_API CUresult cuDevicePrimaryCtxReset_v2(CUdevice dev) {
    return beta9_cuDevicePrimaryCtxReset_v2(dev);
}
VGPU_API CUresult cuMemGetInfo_v2(size_t *free_mem, size_t *total_mem) {
    return beta9_cuMemGetInfo_v2(free_mem, total_mem);
}
VGPU_API CUresult cuDeviceTotalMem_v2(size_t *bytes, CUdevice dev) {
    return beta9_cuDeviceTotalMem_v2(bytes, dev);
}
VGPU_API CUresult cuLaunchKernel(CUfunction f,
                                 unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                 unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                 unsigned int sharedMemBytes, CUstream hStream, void **kernelParams, void **extra) {
    return beta9_cuLaunchKernel(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
                                sharedMemBytes, hStream, kernelParams, extra);
}
VGPU_API CUresult cuLaunchKernel_ptsz(CUfunction f,
                                      unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                      unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                      unsigned int sharedMemBytes, CUstream hStream, void **kernelParams, void **extra) {
    return beta9_cuLaunchKernel_ptsz(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
                                     sharedMemBytes, hStream, kernelParams, extra);
}
VGPU_API CUresult cuLaunchCooperativeKernel(CUfunction f,
                                            unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                            unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                            unsigned int sharedMemBytes, CUstream hStream, void **kernelParams) {
    return beta9_cuLaunchCooperativeKernel(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
                                           sharedMemBytes, hStream, kernelParams);
}
VGPU_API CUresult cuLaunchCooperativeKernel_ptsz(CUfunction f,
                                                 unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                                 unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                                 unsigned int sharedMemBytes, CUstream hStream, void **kernelParams) {
    return beta9_cuLaunchCooperativeKernel_ptsz(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
                                                sharedMemBytes, hStream, kernelParams);
}
VGPU_API CUresult cuLaunchKernelEx(const CUlaunchConfig *config, CUfunction f, void **kernelParams, void **extra) {
    return beta9_cuLaunchKernelEx(config, f, kernelParams, extra);
}
VGPU_API CUresult cuLaunchKernelEx_ptsz(const CUlaunchConfig *config, CUfunction f, void **kernelParams, void **extra) {
    return beta9_cuLaunchKernelEx_ptsz(config, f, kernelParams, extra);
}
VGPU_API nvmlReturn_t nvmlDeviceGetMemoryInfo(nvmlDevice_t device, nvmlMemory_t *memory) {
    return beta9_nvmlDeviceGetMemoryInfo(device, memory);
}
VGPU_API nvmlReturn_t nvmlDeviceGetMemoryInfo_v2(nvmlDevice_t device, nvmlMemory_v2_t *memory) {
    return beta9_nvmlDeviceGetMemoryInfo_v2(device, memory);
}
