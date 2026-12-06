/*
 * vgpu_cuda.c - CUDA Driver API & NVML interception sharing the unified
 * container-wide VRAM and compute quota state with Vulkan and OpenGL/EGL/GLX.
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
typedef CUresult (*pfn_cuStreamSynchronize)(CUstream);
typedef CUresult (*pfn_cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                                       unsigned int, unsigned int, unsigned int,
                                       unsigned int, CUstream, void **, void **);
typedef CUresult (*pfn_cuLaunchCooperativeKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                                                  unsigned int, unsigned int, unsigned int,
                                                  unsigned int, CUstream, void **);
typedef CUresult (*pfn_cuLaunchKernelEx)(const CUlaunchConfig *, CUfunction, void **, void **);
typedef nvmlReturn_t (*pfn_nvmlDeviceGetMemoryInfo)(nvmlDevice_t, nvmlMemory_t *);
typedef nvmlReturn_t (*pfn_nvmlDeviceGetMemoryInfo_v2)(nvmlDevice_t, nvmlMemory_v2_t *);

static pthread_mutex_t g_cuda_resolve_lock = PTHREAD_MUTEX_INITIALIZER;
static void *g_libcuda_handle = NULL;
static void *g_libnvml_handle = NULL;
static int g_cached_sm_count = 0;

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
static pfn_cuStreamSynchronize g_real_cuStreamSynchronize = NULL;
static pfn_cuLaunchKernel g_real_cuLaunchKernel = NULL;
static pfn_cuLaunchKernel g_real_cuLaunchKernel_ptsz = NULL;
static pfn_cuLaunchCooperativeKernel g_real_cuLaunchCooperativeKernel = NULL;
static pfn_cuLaunchCooperativeKernel g_real_cuLaunchCooperativeKernel_ptsz = NULL;
static pfn_cuLaunchKernelEx g_real_cuLaunchKernelEx = NULL;
static pfn_cuLaunchKernelEx g_real_cuLaunchKernelEx_ptsz = NULL;
static pfn_nvmlDeviceGetMemoryInfo g_real_nvmlDeviceGetMemoryInfo = NULL;
static pfn_nvmlDeviceGetMemoryInfo_v2 g_real_nvmlDeviceGetMemoryInfo_v2 = NULL;

void vgpu_cuda_after_fork(void) {
    pthread_mutex_init(&g_cuda_resolve_lock, NULL);
}

static void *resolve_cuda_symbol(const char *name) {
    void *sym = vgpu_raw_dlsym(RTLD_NEXT, name);
    if (sym != NULL) {
        return sym;
    }
    pthread_mutex_lock(&g_cuda_resolve_lock);
    if (g_libcuda_handle == NULL) {
        g_libcuda_handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (g_libcuda_handle == NULL) {
            g_libcuda_handle = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
        }
    }
    void *h = g_libcuda_handle;
    pthread_mutex_unlock(&g_cuda_resolve_lock);
    if (h != NULL) {
        sym = vgpu_raw_dlsym(h, name);
    }
    return sym;
}

static void *resolve_nvml_symbol(const char *name) {
    void *sym = vgpu_raw_dlsym(RTLD_NEXT, name);
    if (sym != NULL) {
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
    }
    return sym;
}

uint64_t vgpu_cuda_query_real_total_memory(void) {
    size_t total = 0, free_b = 0;
    if (g_real_cuMemGetInfo_v2 == NULL) {
        g_real_cuMemGetInfo_v2 = (pfn_cuMemGetInfo)resolve_cuda_symbol("cuMemGetInfo_v2");
        if (g_real_cuMemGetInfo_v2 == NULL) {
            g_real_cuMemGetInfo_v2 = (pfn_cuMemGetInfo)resolve_cuda_symbol("cuMemGetInfo");
        }
    }
    if (g_real_cuMemGetInfo_v2 != NULL && g_real_cuMemGetInfo_v2(&free_b, &total) == CUDA_SUCCESS && total > 0) {
        return (uint64_t)total;
    }
    if (g_real_cuDeviceTotalMem_v2 == NULL) {
        g_real_cuDeviceTotalMem_v2 = (pfn_cuDeviceTotalMem)resolve_cuda_symbol("cuDeviceTotalMem_v2");
        if (g_real_cuDeviceTotalMem_v2 == NULL) {
            g_real_cuDeviceTotalMem_v2 = (pfn_cuDeviceTotalMem)resolve_cuda_symbol("cuDeviceTotalMem");
        }
    }
    if (g_real_cuDeviceTotalMem_v2 != NULL && g_real_cuDeviceTotalMem_v2(&total, 0) == CUDA_SUCCESS && total > 0) {
        return (uint64_t)total;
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
    uint64_t w = desc->Width ? desc->Width : 1;
    uint64_t h = desc->Height ? desc->Height : 1;
    uint64_t ch = desc->NumChannels ? desc->NumChannels : 1;
    return w * h * ch * array_format_element_size(desc->Format);
}

static uint64_t array3d_size_bytes(const CUDA_ARRAY3D_DESCRIPTOR *desc) {
    if (!desc) return 0;
    uint64_t w = desc->Width ? desc->Width : 1;
    uint64_t h = desc->Height ? desc->Height : 1;
    uint64_t d = desc->Depth ? desc->Depth : 1;
    uint64_t ch = desc->NumChannels ? desc->NumChannels : 1;
    return w * h * d * ch * array_format_element_size(desc->Format);
}

static int query_device_sm_count(void) {
    int sm = __atomic_load_n(&g_cached_sm_count, __ATOMIC_ACQUIRE);
    if (sm > 0) return sm;
    if (g_real_cuDeviceGetAttribute == NULL) {
        g_real_cuDeviceGetAttribute = (pfn_cuDeviceGetAttribute)resolve_cuda_symbol("cuDeviceGetAttribute");
    }
    if (g_real_cuCtxGetDevice == NULL) {
        g_real_cuCtxGetDevice = (pfn_cuCtxGetDevice)resolve_cuda_symbol("cuCtxGetDevice");
    }
    CUdevice dev = 0;
    if (g_real_cuCtxGetDevice != NULL) {
        g_real_cuCtxGetDevice(&dev);
    }
    if (g_real_cuDeviceGetAttribute != NULL &&
        g_real_cuDeviceGetAttribute(&sm, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) == CUDA_SUCCESS &&
        sm > 0) {
        __atomic_store_n(&g_cached_sm_count, sm, __ATOMIC_RELEASE);
        return sm;
    }
    return 32;
}

static void cuda_throttle_post_launch(unsigned int gx, unsigned int gy, unsigned int gz, CUstream stream) {
    if (!vgpu_is_enabled() || vgpu_sm_limit_percent() >= 100) {
        return;
    }
    uint64_t blocks = (uint64_t)(gx ? gx : 1) * (uint64_t)(gy ? gy : 1) * (uint64_t)(gz ? gz : 1);
    int sm_count = query_device_sm_count();
    if (!vgpu_throttle_should_sample(blocks, (uint64_t)sm_count * 4ULL, 8ULL, VGPU_SM_SYNC_INTERVAL_NS)) {
        return;
    }
    if (g_real_cuStreamSynchronize == NULL) {
        g_real_cuStreamSynchronize = (pfn_cuStreamSynchronize)resolve_cuda_symbol("cuStreamSynchronize");
    }
    if (g_real_cuStreamSynchronize == NULL) {
        return;
    }
    uint64_t t0 = vgpu_monotonic_ns();
    g_real_cuStreamSynchronize(stream);
    uint64_t t1 = vgpu_monotonic_ns();
    if (t1 > t0) {
        vgpu_throttle_account_busy(t1 - t0, VGPU_SM_MAX_SLEEP_NS);
    }
}

/* CUDA Driver API interceptors */

CUresult cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize) {
    vgpu_ensure_init();
    if (g_real_cuMemAlloc_v2 == NULL) {
        g_real_cuMemAlloc_v2 = (pfn_cuMemAlloc)resolve_cuda_symbol("cuMemAlloc_v2");
        if (g_real_cuMemAlloc_v2 == NULL) g_real_cuMemAlloc_v2 = (pfn_cuMemAlloc)resolve_cuda_symbol("cuMemAlloc");
    }
    if (g_real_cuMemAlloc_v2 == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    if (!vgpu_reserve_memory(bytesize)) return CUDA_ERROR_OUT_OF_MEMORY;
    CUresult res = g_real_cuMemAlloc_v2(dptr, bytesize);
    if (res != CUDA_SUCCESS) {
        vgpu_rollback_memory(bytesize);
        return res;
    }
    if (dptr != NULL) vgpu_record_allocation((uint64_t)(*dptr), 0, bytesize, VGPU_KIND_CUDA_DEVPTR);
    return res;
}

CUresult cuMemAlloc(CUdeviceptr *dptr, size_t bytesize) { return cuMemAlloc_v2(dptr, bytesize); }

CUresult cuMemAllocPitch_v2(CUdeviceptr *dptr, size_t *pPitch, size_t WidthInBytes, size_t Height, unsigned int ElementSizeBytes) {
    vgpu_ensure_init();
    if (g_real_cuMemAllocPitch_v2 == NULL) {
        g_real_cuMemAllocPitch_v2 = (pfn_cuMemAllocPitch)resolve_cuda_symbol("cuMemAllocPitch_v2");
        if (g_real_cuMemAllocPitch_v2 == NULL) g_real_cuMemAllocPitch_v2 = (pfn_cuMemAllocPitch)resolve_cuda_symbol("cuMemAllocPitch");
    }
    if (g_real_cuMemAllocPitch_v2 == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    uint64_t est = (uint64_t)WidthInBytes * (uint64_t)Height;
    if (!vgpu_reserve_memory(est)) return CUDA_ERROR_OUT_OF_MEMORY;
    CUresult res = g_real_cuMemAllocPitch_v2(dptr, pPitch, WidthInBytes, Height, ElementSizeBytes);
    if (res != CUDA_SUCCESS) {
        vgpu_rollback_memory(est);
        return res;
    }
    uint64_t actual = est;
    if (pPitch != NULL && (*pPitch) * Height > est) {
        actual = (uint64_t)(*pPitch) * (uint64_t)Height;
        uint64_t extra = actual - est;
        if (!vgpu_reserve_memory(extra)) {
            if (dptr != NULL && g_real_cuMemFree_v2 != NULL) g_real_cuMemFree_v2(*dptr);
            vgpu_rollback_memory(est);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
    }
    if (dptr != NULL) vgpu_record_allocation((uint64_t)(*dptr), 0, actual, VGPU_KIND_CUDA_DEVPTR);
    return res;
}

CUresult cuMemAllocPitch(CUdeviceptr *dptr, size_t *pPitch, size_t WidthInBytes, size_t Height, unsigned int ElementSizeBytes) {
    return cuMemAllocPitch_v2(dptr, pPitch, WidthInBytes, Height, ElementSizeBytes);
}

CUresult cuMemAllocManaged(CUdeviceptr *dptr, size_t bytesize, unsigned int flags) {
    vgpu_ensure_init();
    if (g_real_cuMemAllocManaged == NULL) g_real_cuMemAllocManaged = (pfn_cuMemAllocManaged)resolve_cuda_symbol("cuMemAllocManaged");
    if (g_real_cuMemAllocManaged == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    if (!vgpu_reserve_memory(bytesize)) return CUDA_ERROR_OUT_OF_MEMORY;
    CUresult res = g_real_cuMemAllocManaged(dptr, bytesize, flags);
    if (res != CUDA_SUCCESS) {
        vgpu_rollback_memory(bytesize);
        return res;
    }
    if (dptr != NULL) vgpu_record_allocation((uint64_t)(*dptr), 0, bytesize, VGPU_KIND_CUDA_DEVPTR);
    return res;
}

static CUresult mem_alloc_async_common(pfn_cuMemAllocAsync *real_fn, const char *sym, CUdeviceptr *dptr, size_t bytesize, CUstream hStream) {
    vgpu_ensure_init();
    if (*real_fn == NULL) *real_fn = (pfn_cuMemAllocAsync)resolve_cuda_symbol(sym);
    if (*real_fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    if (!vgpu_reserve_memory(bytesize)) return CUDA_ERROR_OUT_OF_MEMORY;
    CUresult res = (*real_fn)(dptr, bytesize, hStream);
    if (res != CUDA_SUCCESS) {
        vgpu_rollback_memory(bytesize);
        return res;
    }
    if (dptr != NULL) vgpu_record_allocation((uint64_t)(*dptr), 0, bytesize, VGPU_KIND_CUDA_DEVPTR);
    return res;
}

CUresult cuMemAllocAsync(CUdeviceptr *dptr, size_t bytesize, CUstream hStream) {
    return mem_alloc_async_common(&g_real_cuMemAllocAsync, "cuMemAllocAsync", dptr, bytesize, hStream);
}

CUresult cuMemAllocAsync_ptsz(CUdeviceptr *dptr, size_t bytesize, CUstream hStream) {
    return mem_alloc_async_common(&g_real_cuMemAllocAsync_ptsz, "cuMemAllocAsync_ptsz", dptr, bytesize, hStream);
}

static CUresult mem_alloc_pool_async_common(pfn_cuMemAllocFromPoolAsync *real_fn, const char *sym, CUdeviceptr *dptr, size_t bytesize, CUmemoryPool pool, CUstream hStream) {
    vgpu_ensure_init();
    if (*real_fn == NULL) *real_fn = (pfn_cuMemAllocFromPoolAsync)resolve_cuda_symbol(sym);
    if (*real_fn == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    if (!vgpu_reserve_memory(bytesize)) return CUDA_ERROR_OUT_OF_MEMORY;
    CUresult res = (*real_fn)(dptr, bytesize, pool, hStream);
    if (res != CUDA_SUCCESS) {
        vgpu_rollback_memory(bytesize);
        return res;
    }
    if (dptr != NULL) vgpu_record_allocation((uint64_t)(*dptr), 0, bytesize, VGPU_KIND_CUDA_DEVPTR);
    return res;
}

CUresult cuMemAllocFromPoolAsync(CUdeviceptr *dptr, size_t bytesize, CUmemoryPool pool, CUstream hStream) {
    return mem_alloc_pool_async_common(&g_real_cuMemAllocFromPoolAsync, "cuMemAllocFromPoolAsync", dptr, bytesize, pool, hStream);
}

CUresult cuMemAllocFromPoolAsync_ptsz(CUdeviceptr *dptr, size_t bytesize, CUmemoryPool pool, CUstream hStream) {
    return mem_alloc_pool_async_common(&g_real_cuMemAllocFromPoolAsync_ptsz, "cuMemAllocFromPoolAsync_ptsz", dptr, bytesize, pool, hStream);
}

CUresult cuMemCreate(CUmemGenericAllocationHandle *handle, size_t size, const void *prop, unsigned long long flags) {
    vgpu_ensure_init();
    if (g_real_cuMemCreate == NULL) g_real_cuMemCreate = (pfn_cuMemCreate)resolve_cuda_symbol("cuMemCreate");
    if (g_real_cuMemCreate == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    if (!vgpu_reserve_memory(size)) return CUDA_ERROR_OUT_OF_MEMORY;
    CUresult res = g_real_cuMemCreate(handle, size, prop, flags);
    if (res != CUDA_SUCCESS) {
        vgpu_rollback_memory(size);
        return res;
    }
    if (handle != NULL) vgpu_record_allocation((uint64_t)(*handle), 0, size, VGPU_KIND_CUDA_VMM);
    return res;
}

CUresult cuMemRelease(CUmemGenericAllocationHandle handle) {
    vgpu_ensure_init();
    if (g_real_cuMemRelease == NULL) g_real_cuMemRelease = (pfn_cuMemRelease)resolve_cuda_symbol("cuMemRelease");
    if (g_real_cuMemRelease == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    CUresult res = g_real_cuMemRelease(handle);
    if (res == CUDA_SUCCESS) vgpu_release_allocation((uint64_t)handle, VGPU_KIND_CUDA_VMM);
    return res;
}

CUresult cuMemFree_v2(CUdeviceptr dptr) {
    vgpu_ensure_init();
    if (g_real_cuMemFree_v2 == NULL) {
        g_real_cuMemFree_v2 = (pfn_cuMemFree)resolve_cuda_symbol("cuMemFree_v2");
        if (g_real_cuMemFree_v2 == NULL) g_real_cuMemFree_v2 = (pfn_cuMemFree)resolve_cuda_symbol("cuMemFree");
    }
    if (g_real_cuMemFree_v2 == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    CUresult res = g_real_cuMemFree_v2(dptr);
    if (res == CUDA_SUCCESS) vgpu_release_allocation((uint64_t)dptr, VGPU_KIND_CUDA_DEVPTR);
    return res;
}

CUresult cuMemFree(CUdeviceptr dptr) { return cuMemFree_v2(dptr); }

CUresult cuMemFreeAsync(CUdeviceptr dptr, CUstream hStream) {
    vgpu_ensure_init();
    if (g_real_cuMemFreeAsync == NULL) g_real_cuMemFreeAsync = (pfn_cuMemFreeAsync)resolve_cuda_symbol("cuMemFreeAsync");
    if (g_real_cuMemFreeAsync == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    CUresult res = g_real_cuMemFreeAsync(dptr, hStream);
    if (res == CUDA_SUCCESS) vgpu_release_allocation((uint64_t)dptr, VGPU_KIND_CUDA_DEVPTR);
    return res;
}

CUresult cuMemFreeAsync_ptsz(CUdeviceptr dptr, CUstream hStream) {
    vgpu_ensure_init();
    if (g_real_cuMemFreeAsync_ptsz == NULL) g_real_cuMemFreeAsync_ptsz = (pfn_cuMemFreeAsync)resolve_cuda_symbol("cuMemFreeAsync_ptsz");
    if (g_real_cuMemFreeAsync_ptsz == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    CUresult res = g_real_cuMemFreeAsync_ptsz(dptr, hStream);
    if (res == CUDA_SUCCESS) vgpu_release_allocation((uint64_t)dptr, VGPU_KIND_CUDA_DEVPTR);
    return res;
}

CUresult cuArrayCreate_v2(CUarray *pHandle, const CUDA_ARRAY_DESCRIPTOR *pAllocateArray) {
    vgpu_ensure_init();
    if (g_real_cuArrayCreate_v2 == NULL) {
        g_real_cuArrayCreate_v2 = (pfn_cuArrayCreate)resolve_cuda_symbol("cuArrayCreate_v2");
        if (g_real_cuArrayCreate_v2 == NULL) g_real_cuArrayCreate_v2 = (pfn_cuArrayCreate)resolve_cuda_symbol("cuArrayCreate");
    }
    if (g_real_cuArrayCreate_v2 == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    uint64_t bytes = array2d_size_bytes(pAllocateArray);
    if (!vgpu_reserve_memory(bytes)) return CUDA_ERROR_OUT_OF_MEMORY;
    CUresult res = g_real_cuArrayCreate_v2(pHandle, pAllocateArray);
    if (res != CUDA_SUCCESS) {
        vgpu_rollback_memory(bytes);
        return res;
    }
    if (pHandle != NULL) vgpu_record_allocation((uint64_t)(uintptr_t)(*pHandle), 0, bytes, VGPU_KIND_CUDA_ARRAY);
    return res;
}

CUresult cuArrayCreate(CUarray *pHandle, const CUDA_ARRAY_DESCRIPTOR *pAllocateArray) {
    return cuArrayCreate_v2(pHandle, pAllocateArray);
}

CUresult cuArray3DCreate_v2(CUarray *pHandle, const CUDA_ARRAY3D_DESCRIPTOR *pAllocateArray) {
    vgpu_ensure_init();
    if (g_real_cuArray3DCreate_v2 == NULL) {
        g_real_cuArray3DCreate_v2 = (pfn_cuArray3DCreate)resolve_cuda_symbol("cuArray3DCreate_v2");
        if (g_real_cuArray3DCreate_v2 == NULL) g_real_cuArray3DCreate_v2 = (pfn_cuArray3DCreate)resolve_cuda_symbol("cuArray3DCreate");
    }
    if (g_real_cuArray3DCreate_v2 == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    uint64_t bytes = array3d_size_bytes(pAllocateArray);
    if (!vgpu_reserve_memory(bytes)) return CUDA_ERROR_OUT_OF_MEMORY;
    CUresult res = g_real_cuArray3DCreate_v2(pHandle, pAllocateArray);
    if (res != CUDA_SUCCESS) {
        vgpu_rollback_memory(bytes);
        return res;
    }
    if (pHandle != NULL) vgpu_record_allocation((uint64_t)(uintptr_t)(*pHandle), 0, bytes, VGPU_KIND_CUDA_ARRAY);
    return res;
}

CUresult cuArray3DCreate(CUarray *pHandle, const CUDA_ARRAY3D_DESCRIPTOR *pAllocateArray) {
    return cuArray3DCreate_v2(pHandle, pAllocateArray);
}

CUresult cuArrayDestroy(CUarray hArray) {
    vgpu_ensure_init();
    if (g_real_cuArrayDestroy == NULL) g_real_cuArrayDestroy = (pfn_cuArrayDestroy)resolve_cuda_symbol("cuArrayDestroy");
    if (g_real_cuArrayDestroy == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    CUresult res = g_real_cuArrayDestroy(hArray);
    if (res == CUDA_SUCCESS) vgpu_release_allocation((uint64_t)(uintptr_t)hArray, VGPU_KIND_CUDA_ARRAY);
    return res;
}

CUresult cuMipmappedArrayCreate(CUmipmappedArray *pHandle, const CUDA_ARRAY3D_DESCRIPTOR *pMipmappedArrayDesc, unsigned int numMipmapLevels) {
    vgpu_ensure_init();
    if (g_real_cuMipmappedArrayCreate == NULL) g_real_cuMipmappedArrayCreate = (pfn_cuMipmappedArrayCreate)resolve_cuda_symbol("cuMipmappedArrayCreate");
    if (g_real_cuMipmappedArrayCreate == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    uint64_t base = array3d_size_bytes(pMipmappedArrayDesc);
    uint64_t bytes = (numMipmapLevels > 1) ? (base + base / 3ULL) : base;
    if (!vgpu_reserve_memory(bytes)) return CUDA_ERROR_OUT_OF_MEMORY;
    CUresult res = g_real_cuMipmappedArrayCreate(pHandle, pMipmappedArrayDesc, numMipmapLevels);
    if (res != CUDA_SUCCESS) {
        vgpu_rollback_memory(bytes);
        return res;
    }
    if (pHandle != NULL) vgpu_record_allocation((uint64_t)(uintptr_t)(*pHandle), 0, bytes, VGPU_KIND_CUDA_MIPARRAY);
    return res;
}

CUresult cuMipmappedArrayDestroy(CUmipmappedArray hMipmappedArray) {
    vgpu_ensure_init();
    if (g_real_cuMipmappedArrayDestroy == NULL) g_real_cuMipmappedArrayDestroy = (pfn_cuMipmappedArrayDestroy)resolve_cuda_symbol("cuMipmappedArrayDestroy");
    if (g_real_cuMipmappedArrayDestroy == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    CUresult res = g_real_cuMipmappedArrayDestroy(hMipmappedArray);
    if (res == CUDA_SUCCESS) vgpu_release_allocation((uint64_t)(uintptr_t)hMipmappedArray, VGPU_KIND_CUDA_MIPARRAY);
    return res;
}

CUresult cuMemGetInfo_v2(size_t *free_mem, size_t *total_mem) {
    vgpu_ensure_init();
    if (g_real_cuMemGetInfo_v2 == NULL) {
        g_real_cuMemGetInfo_v2 = (pfn_cuMemGetInfo)resolve_cuda_symbol("cuMemGetInfo_v2");
        if (g_real_cuMemGetInfo_v2 == NULL) g_real_cuMemGetInfo_v2 = (pfn_cuMemGetInfo)resolve_cuda_symbol("cuMemGetInfo");
    }
    if (g_real_cuMemGetInfo_v2 == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    size_t real_free = 0, real_total = 0;
    CUresult res = g_real_cuMemGetInfo_v2(&real_free, &real_total);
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

CUresult cuMemGetInfo(size_t *free_mem, size_t *total_mem) { return cuMemGetInfo_v2(free_mem, total_mem); }

CUresult cuDeviceTotalMem_v2(size_t *bytes, CUdevice dev) {
    vgpu_ensure_init();
    if (g_real_cuDeviceTotalMem_v2 == NULL) {
        g_real_cuDeviceTotalMem_v2 = (pfn_cuDeviceTotalMem)resolve_cuda_symbol("cuDeviceTotalMem_v2");
        if (g_real_cuDeviceTotalMem_v2 == NULL) g_real_cuDeviceTotalMem_v2 = (pfn_cuDeviceTotalMem)resolve_cuda_symbol("cuDeviceTotalMem");
    }
    if (g_real_cuDeviceTotalMem_v2 == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    size_t real_total = 0;
    CUresult res = g_real_cuDeviceTotalMem_v2(&real_total, dev);
    if (res != CUDA_SUCCESS) return res;
    if (!vgpu_is_enabled()) {
        if (bytes) *bytes = real_total;
        return CUDA_SUCCESS;
    }
    if (bytes) *bytes = (size_t)vgpu_effective_memory_limit((uint64_t)real_total);
    return CUDA_SUCCESS;
}

CUresult cuDeviceTotalMem(size_t *bytes, CUdevice dev) { return cuDeviceTotalMem_v2(bytes, dev); }

CUresult cuLaunchKernel(CUfunction f,
                        unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                        unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                        unsigned int sharedMemBytes, CUstream hStream, void **kernelParams, void **extra) {
    vgpu_ensure_init();
    if (g_real_cuLaunchKernel == NULL) g_real_cuLaunchKernel = (pfn_cuLaunchKernel)resolve_cuda_symbol("cuLaunchKernel");
    if (g_real_cuLaunchKernel == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    CUresult res = g_real_cuLaunchKernel(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
                                         sharedMemBytes, hStream, kernelParams, extra);
    if (res == CUDA_SUCCESS) cuda_throttle_post_launch(gridDimX, gridDimY, gridDimZ, hStream);
    return res;
}

CUresult cuLaunchKernel_ptsz(CUfunction f,
                             unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                             unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                             unsigned int sharedMemBytes, CUstream hStream, void **kernelParams, void **extra) {
    vgpu_ensure_init();
    if (g_real_cuLaunchKernel_ptsz == NULL) g_real_cuLaunchKernel_ptsz = (pfn_cuLaunchKernel)resolve_cuda_symbol("cuLaunchKernel_ptsz");
    if (g_real_cuLaunchKernel_ptsz == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    CUresult res = g_real_cuLaunchKernel_ptsz(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
                                              sharedMemBytes, hStream, kernelParams, extra);
    if (res == CUDA_SUCCESS) cuda_throttle_post_launch(gridDimX, gridDimY, gridDimZ, hStream);
    return res;
}

CUresult cuLaunchCooperativeKernel(CUfunction f,
                                   unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                   unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                   unsigned int sharedMemBytes, CUstream hStream, void **kernelParams) {
    vgpu_ensure_init();
    if (g_real_cuLaunchCooperativeKernel == NULL) g_real_cuLaunchCooperativeKernel = (pfn_cuLaunchCooperativeKernel)resolve_cuda_symbol("cuLaunchCooperativeKernel");
    if (g_real_cuLaunchCooperativeKernel == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    CUresult res = g_real_cuLaunchCooperativeKernel(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
                                                    sharedMemBytes, hStream, kernelParams);
    if (res == CUDA_SUCCESS) cuda_throttle_post_launch(gridDimX, gridDimY, gridDimZ, hStream);
    return res;
}

CUresult cuLaunchCooperativeKernel_ptsz(CUfunction f,
                                        unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                        unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                        unsigned int sharedMemBytes, CUstream hStream, void **kernelParams) {
    vgpu_ensure_init();
    if (g_real_cuLaunchCooperativeKernel_ptsz == NULL) g_real_cuLaunchCooperativeKernel_ptsz = (pfn_cuLaunchCooperativeKernel)resolve_cuda_symbol("cuLaunchCooperativeKernel_ptsz");
    if (g_real_cuLaunchCooperativeKernel_ptsz == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    CUresult res = g_real_cuLaunchCooperativeKernel_ptsz(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
                                                         sharedMemBytes, hStream, kernelParams);
    if (res == CUDA_SUCCESS) cuda_throttle_post_launch(gridDimX, gridDimY, gridDimZ, hStream);
    return res;
}

CUresult cuLaunchKernelEx(const CUlaunchConfig *config, CUfunction f, void **kernelParams, void **extra) {
    vgpu_ensure_init();
    if (g_real_cuLaunchKernelEx == NULL) g_real_cuLaunchKernelEx = (pfn_cuLaunchKernelEx)resolve_cuda_symbol("cuLaunchKernelEx");
    if (g_real_cuLaunchKernelEx == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    CUresult res = g_real_cuLaunchKernelEx(config, f, kernelParams, extra);
    if (res == CUDA_SUCCESS && config != NULL) cuda_throttle_post_launch(config->gridDimX, config->gridDimY, config->gridDimZ, config->hStream);
    return res;
}

CUresult cuLaunchKernelEx_ptsz(const CUlaunchConfig *config, CUfunction f, void **kernelParams, void **extra) {
    vgpu_ensure_init();
    if (g_real_cuLaunchKernelEx_ptsz == NULL) g_real_cuLaunchKernelEx_ptsz = (pfn_cuLaunchKernelEx)resolve_cuda_symbol("cuLaunchKernelEx_ptsz");
    if (g_real_cuLaunchKernelEx_ptsz == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    CUresult res = g_real_cuLaunchKernelEx_ptsz(config, f, kernelParams, extra);
    if (res == CUDA_SUCCESS && config != NULL) cuda_throttle_post_launch(config->gridDimX, config->gridDimY, config->gridDimZ, config->hStream);
    return res;
}

/* NVML interceptors */

nvmlReturn_t nvmlDeviceGetMemoryInfo(nvmlDevice_t device, nvmlMemory_t *memory) {
    vgpu_ensure_init();
    if (g_real_nvmlDeviceGetMemoryInfo == NULL) g_real_nvmlDeviceGetMemoryInfo = (pfn_nvmlDeviceGetMemoryInfo)resolve_nvml_symbol("nvmlDeviceGetMemoryInfo");
    if (g_real_nvmlDeviceGetMemoryInfo == NULL) return 1;
    nvmlReturn_t res = g_real_nvmlDeviceGetMemoryInfo(device, memory);
    if (res != NVML_SUCCESS || memory == NULL || !vgpu_is_enabled()) return res;
    uint64_t limit = vgpu_effective_memory_limit((uint64_t)memory->total);
    uint64_t used = vgpu_current_used_bytes();
    if (used > limit) used = limit;
    uint64_t vfree = limit - used;
    if (vfree > (uint64_t)memory->free) vfree = (uint64_t)memory->free;
    memory->total = limit;
    memory->used = used;
    memory->free = vfree;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetMemoryInfo_v2(nvmlDevice_t device, nvmlMemory_v2_t *memory) {
    vgpu_ensure_init();
    if (g_real_nvmlDeviceGetMemoryInfo_v2 == NULL) g_real_nvmlDeviceGetMemoryInfo_v2 = (pfn_nvmlDeviceGetMemoryInfo_v2)resolve_nvml_symbol("nvmlDeviceGetMemoryInfo_v2");
    if (g_real_nvmlDeviceGetMemoryInfo_v2 == NULL) return 1;
    nvmlReturn_t res = g_real_nvmlDeviceGetMemoryInfo_v2(device, memory);
    if (res != NVML_SUCCESS || memory == NULL || !vgpu_is_enabled()) return res;
    uint64_t limit = vgpu_effective_memory_limit((uint64_t)memory->total);
    uint64_t used = vgpu_current_used_bytes();
    if (used > limit) used = limit;
    uint64_t vfree = limit - used;
    if (vfree > (uint64_t)memory->free) vfree = (uint64_t)memory->free;
    memory->total = limit;
    memory->reserved = 0;
    memory->used = used;
    memory->free = vfree;
    return NVML_SUCCESS;
}

CUresult cuGetProcAddress(const char *symbol, void **pfn, int cudaVersion, uint64_t flags);
CUresult cuGetProcAddress_v2(const char *symbol, void **pfn, int cudaVersion, uint64_t flags, int *symbolStatus);

#define SAVE_CUDA_REAL_AND_RETURN(field, type, hook_fn)          \
    do {                                                         \
        if (real_fn != NULL && real_fn != (void *)(hook_fn) &&   \
            (field) == NULL) {                                   \
            (field) = (type)real_fn;                             \
        }                                                        \
        return (void *)(hook_fn);                                \
    } while (0)

void *vgpu_lookup_cuda_nvml_hook(const char *symbol, int cudaVersion, uint64_t flags, void *real_fn) {
    if (symbol == NULL) return NULL;
    bool ptsz = (flags & CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM) != 0;
    bool modern = (cudaVersion == 0 || cudaVersion >= 3020);

    if (strcmp(symbol, "cuGetProcAddress") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuGetProcAddress, pfn_cuGetProcAddress, cuGetProcAddress);
    }
    if (strcmp(symbol, "cuGetProcAddress_v2") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuGetProcAddress_v2, pfn_cuGetProcAddress_v2, cuGetProcAddress_v2);
    }
    if (modern && (strcmp(symbol, "cuMemAlloc") == 0 || strcmp(symbol, "cuMemAlloc_v2") == 0)) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemAlloc_v2, pfn_cuMemAlloc, cuMemAlloc_v2);
    }
    if (modern && (strcmp(symbol, "cuMemAllocPitch") == 0 || strcmp(symbol, "cuMemAllocPitch_v2") == 0)) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemAllocPitch_v2, pfn_cuMemAllocPitch, cuMemAllocPitch_v2);
    }
    if (strcmp(symbol, "cuMemAllocManaged") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemAllocManaged, pfn_cuMemAllocManaged, cuMemAllocManaged);
    }
    if (strcmp(symbol, "cuMemAllocAsync") == 0) {
        if (ptsz) { SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemAllocAsync_ptsz, pfn_cuMemAllocAsync, cuMemAllocAsync_ptsz); }
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemAllocAsync, pfn_cuMemAllocAsync, cuMemAllocAsync);
    }
    if (strcmp(symbol, "cuMemAllocAsync_ptsz") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemAllocAsync_ptsz, pfn_cuMemAllocAsync, cuMemAllocAsync_ptsz);
    }
    if (strcmp(symbol, "cuMemAllocFromPoolAsync") == 0) {
        if (ptsz) { SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemAllocFromPoolAsync_ptsz, pfn_cuMemAllocFromPoolAsync, cuMemAllocFromPoolAsync_ptsz); }
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemAllocFromPoolAsync, pfn_cuMemAllocFromPoolAsync, cuMemAllocFromPoolAsync);
    }
    if (strcmp(symbol, "cuMemAllocFromPoolAsync_ptsz") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemAllocFromPoolAsync_ptsz, pfn_cuMemAllocFromPoolAsync, cuMemAllocFromPoolAsync_ptsz);
    }
    if (strcmp(symbol, "cuMemCreate") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemCreate, pfn_cuMemCreate, cuMemCreate);
    }
    if (strcmp(symbol, "cuMemRelease") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemRelease, pfn_cuMemRelease, cuMemRelease);
    }
    if (modern && (strcmp(symbol, "cuMemFree") == 0 || strcmp(symbol, "cuMemFree_v2") == 0)) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemFree_v2, pfn_cuMemFree, cuMemFree_v2);
    }
    if (strcmp(symbol, "cuMemFreeAsync") == 0) {
        if (ptsz) { SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemFreeAsync_ptsz, pfn_cuMemFreeAsync, cuMemFreeAsync_ptsz); }
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemFreeAsync, pfn_cuMemFreeAsync, cuMemFreeAsync);
    }
    if (strcmp(symbol, "cuMemFreeAsync_ptsz") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemFreeAsync_ptsz, pfn_cuMemFreeAsync, cuMemFreeAsync_ptsz);
    }
    if (modern && (strcmp(symbol, "cuArrayCreate") == 0 || strcmp(symbol, "cuArrayCreate_v2") == 0)) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuArrayCreate_v2, pfn_cuArrayCreate, cuArrayCreate_v2);
    }
    if (modern && (strcmp(symbol, "cuArray3DCreate") == 0 || strcmp(symbol, "cuArray3DCreate_v2") == 0)) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuArray3DCreate_v2, pfn_cuArray3DCreate, cuArray3DCreate_v2);
    }
    if (strcmp(symbol, "cuArrayDestroy") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuArrayDestroy, pfn_cuArrayDestroy, cuArrayDestroy);
    }
    if (strcmp(symbol, "cuMipmappedArrayCreate") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMipmappedArrayCreate, pfn_cuMipmappedArrayCreate, cuMipmappedArrayCreate);
    }
    if (strcmp(symbol, "cuMipmappedArrayDestroy") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMipmappedArrayDestroy, pfn_cuMipmappedArrayDestroy, cuMipmappedArrayDestroy);
    }
    if (modern && (strcmp(symbol, "cuMemGetInfo") == 0 || strcmp(symbol, "cuMemGetInfo_v2") == 0)) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuMemGetInfo_v2, pfn_cuMemGetInfo, cuMemGetInfo_v2);
    }
    if (modern && (strcmp(symbol, "cuDeviceTotalMem") == 0 || strcmp(symbol, "cuDeviceTotalMem_v2") == 0)) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuDeviceTotalMem_v2, pfn_cuDeviceTotalMem, cuDeviceTotalMem_v2);
    }
    if (strcmp(symbol, "cuLaunchKernel") == 0) {
        if (ptsz) { SAVE_CUDA_REAL_AND_RETURN(g_real_cuLaunchKernel_ptsz, pfn_cuLaunchKernel, cuLaunchKernel_ptsz); }
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuLaunchKernel, pfn_cuLaunchKernel, cuLaunchKernel);
    }
    if (strcmp(symbol, "cuLaunchKernel_ptsz") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuLaunchKernel_ptsz, pfn_cuLaunchKernel, cuLaunchKernel_ptsz);
    }
    if (strcmp(symbol, "cuLaunchCooperativeKernel") == 0) {
        if (ptsz) { SAVE_CUDA_REAL_AND_RETURN(g_real_cuLaunchCooperativeKernel_ptsz, pfn_cuLaunchCooperativeKernel, cuLaunchCooperativeKernel_ptsz); }
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuLaunchCooperativeKernel, pfn_cuLaunchCooperativeKernel, cuLaunchCooperativeKernel);
    }
    if (strcmp(symbol, "cuLaunchCooperativeKernel_ptsz") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuLaunchCooperativeKernel_ptsz, pfn_cuLaunchCooperativeKernel, cuLaunchCooperativeKernel_ptsz);
    }
    if (strcmp(symbol, "cuLaunchKernelEx") == 0) {
        if (ptsz) { SAVE_CUDA_REAL_AND_RETURN(g_real_cuLaunchKernelEx_ptsz, pfn_cuLaunchKernelEx, cuLaunchKernelEx_ptsz); }
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuLaunchKernelEx, pfn_cuLaunchKernelEx, cuLaunchKernelEx);
    }
    if (strcmp(symbol, "cuLaunchKernelEx_ptsz") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_cuLaunchKernelEx_ptsz, pfn_cuLaunchKernelEx, cuLaunchKernelEx_ptsz);
    }
    if (strcmp(symbol, "nvmlDeviceGetMemoryInfo") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_nvmlDeviceGetMemoryInfo, pfn_nvmlDeviceGetMemoryInfo, nvmlDeviceGetMemoryInfo);
    }
    if (strcmp(symbol, "nvmlDeviceGetMemoryInfo_v2") == 0) {
        SAVE_CUDA_REAL_AND_RETURN(g_real_nvmlDeviceGetMemoryInfo_v2, pfn_nvmlDeviceGetMemoryInfo_v2, nvmlDeviceGetMemoryInfo_v2);
    }
    return NULL;
}
#undef SAVE_CUDA_REAL_AND_RETURN

CUresult cuGetProcAddress(const char *symbol, void **pfn, int cudaVersion, uint64_t flags) {
    vgpu_ensure_init();
    if (g_real_cuGetProcAddress == NULL) g_real_cuGetProcAddress = (pfn_cuGetProcAddress)resolve_cuda_symbol("cuGetProcAddress");
    if (g_real_cuGetProcAddress == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    CUresult res = g_real_cuGetProcAddress(symbol, pfn, cudaVersion, flags);
    if (res == CUDA_SUCCESS && pfn != NULL && *pfn != NULL && vgpu_is_enabled()) {
        void *hook = vgpu_lookup_cuda_nvml_hook(symbol, cudaVersion, flags, *pfn);
        if (hook != NULL) *pfn = hook;
    }
    return res;
}

CUresult cuGetProcAddress_v2(const char *symbol, void **pfn, int cudaVersion, uint64_t flags, int *symbolStatus) {
    vgpu_ensure_init();
    if (g_real_cuGetProcAddress_v2 == NULL) g_real_cuGetProcAddress_v2 = (pfn_cuGetProcAddress_v2)resolve_cuda_symbol("cuGetProcAddress_v2");
    if (g_real_cuGetProcAddress_v2 == NULL) return CUDA_ERROR_NOT_INITIALIZED;
    CUresult res = g_real_cuGetProcAddress_v2(symbol, pfn, cudaVersion, flags, symbolStatus);
    if (res == CUDA_SUCCESS && pfn != NULL && *pfn != NULL && vgpu_is_enabled()) {
        void *hook = vgpu_lookup_cuda_nvml_hook(symbol, cudaVersion, flags, *pfn);
        if (hook != NULL) *pfn = hook;
    }
    return res;
}
