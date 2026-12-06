/*
 * Live GPU integration test suite for libbeta9_vgpu.so.
 * Compiles with plain gcc (no CUDA SDK headers required; loads libcuda.so.1 via dlopen).
 */

#define _GNU_SOURCE

#include <dlfcn.h>
#include <inttypes.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

typedef int CUresult;
typedef int CUdevice;
typedef uint64_t CUdeviceptr;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;

#define CUDA_SUCCESS             0
#define CUDA_ERROR_OUT_OF_MEMORY 2

typedef CUresult (*pfn_cuInit)(unsigned int);
typedef CUresult (*pfn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*pfn_cuCtxCreate_v2)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*pfn_cuCtxDestroy_v2)(CUcontext);
typedef CUresult (*pfn_cuCtxSynchronize)(void);
typedef CUresult (*pfn_cuDeviceTotalMem_v2)(size_t *, CUdevice);
typedef CUresult (*pfn_cuMemGetInfo_v2)(size_t *, size_t *);
typedef CUresult (*pfn_cuMemAlloc_v2)(CUdeviceptr *, size_t);
typedef CUresult (*pfn_cuMemFree_v2)(CUdeviceptr);
typedef CUresult (*pfn_cuGetProcAddress_v2)(const char *, void **, int, uint64_t, int *);
typedef CUresult (*pfn_cuModuleLoadData)(CUmodule *, const void *);
typedef CUresult (*pfn_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
typedef CUresult (*pfn_cuModuleUnload)(CUmodule);
typedef CUresult (*pfn_cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                                       unsigned int, unsigned int, unsigned int,
                                       unsigned int, CUstream, void **, void **);

/* Minimal PTX 7.0 compute-burn kernel: runs N dependent FMA iterations per thread */
static const char *BURN_PTX =
    ".version 7.0\n"
    ".target sm_75\n"
    ".address_size 64\n"
    ".visible .entry burn_kernel(.param .u64 out_ptr, .param .u32 iters) {\n"
    "    .reg .u32 %r<6>;\n"
    "    .reg .u64 %rd<4>;\n"
    "    .reg .f32 %f<4>;\n"
    "    .reg .pred %p<2>;\n"
    "    ld.param.u64 %rd1, [out_ptr];\n"
    "    ld.param.u32 %r1, [iters];\n"
    "    mov.u32 %r2, %ctaid.x;\n"
    "    mov.u32 %r3, %ntid.x;\n"
    "    mov.u32 %r4, %tid.x;\n"
    "    mad.lo.u32 %r2, %r2, %r3, %r4;\n"
    "    mov.f32 %f1, 0f3F800001;\n"
    "    mov.f32 %f2, 0f3F7FFFFE;\n"
    "    mov.u32 %r5, 0;\n"
    "LOOP:\n"
    "    fma.rn.f32 %f1, %f1, %f2, %f2;\n"
    "    add.u32 %r5, %r5, 1;\n"
    "    setp.lt.u32 %p1, %r5, %r1;\n"
    "    @%p1 bra LOOP;\n"
    "    cvt.u64.u32 %rd2, %r2;\n"
    "    shl.b64 %rd2, %rd2, 2;\n"
    "    add.u64 %rd3, %rd1, %rd2;\n"
    "    st.global.f32 [%rd3], %f1;\n"
    "    ret;\n"
    "}\n";

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void *must_sym(void *h, const char *name) {
    void *p = dlsym(h, name);
    if (!p) {
        fprintf(stderr, "FAIL: missing symbol %s\n", name);
        exit(1);
    }
    return p;
}

static void check_cu(CUresult r, const char *op) {
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "FAIL: %s returned CUresult=%d\n", op, r);
        exit(1);
    }
}

static int run_vram_test(void) {
    void *lib = dlopen("libcuda.so.1", RTLD_NOW);
    if (!lib) {
        fprintf(stderr, "FAIL: dlopen libcuda.so.1: %s\n", dlerror());
        return 1;
    }

    pfn_cuInit p_cuInit = must_sym(lib, "cuInit");
    pfn_cuDeviceGet p_cuDeviceGet = must_sym(lib, "cuDeviceGet");
    pfn_cuCtxCreate_v2 p_cuCtxCreate = must_sym(lib, "cuCtxCreate_v2");
    pfn_cuCtxDestroy_v2 p_cuCtxDestroy = must_sym(lib, "cuCtxDestroy_v2");
    pfn_cuDeviceTotalMem_v2 p_cuDeviceTotalMem = must_sym(lib, "cuDeviceTotalMem_v2");
    pfn_cuMemGetInfo_v2 p_cuMemGetInfo = must_sym(lib, "cuMemGetInfo_v2");
    pfn_cuMemAlloc_v2 p_cuMemAlloc = must_sym(lib, "cuMemAlloc_v2");
    pfn_cuMemFree_v2 p_cuMemFree = must_sym(lib, "cuMemFree_v2");
    pfn_cuGetProcAddress_v2 p_cuGetProcAddress_v2 = must_sym(lib, "cuGetProcAddress_v2");

    check_cu(p_cuInit(0), "cuInit");
    CUdevice dev = 0;
    check_cu(p_cuDeviceGet(&dev, 0), "cuDeviceGet");
    CUcontext ctx = NULL;
    check_cu(p_cuCtxCreate(&ctx, 0, dev), "cuCtxCreate_v2");

    size_t total = 0, free_b = 0, total2 = 0;
    check_cu(p_cuDeviceTotalMem(&total, dev), "cuDeviceTotalMem_v2");
    check_cu(p_cuMemGetInfo(&free_b, &total2), "cuMemGetInfo_v2");
    printf("[vram] cuDeviceTotalMem=%zu MiB, cuMemGetInfo free=%zu MiB total=%zu MiB\n",
           total / (1024 * 1024), free_b / (1024 * 1024), total2 / (1024 * 1024));

    if (total != total2 || total > 2200ULL * 1024 * 1024) {
        fprintf(stderr, "FAIL: expected virtualized total <= 2200 MiB, got %zu\n", total);
        return 1;
    }

    /* Test cuGetProcAddress_v2 dispatch (how PyTorch 2.x / CUDA 12/13 calls cuMemAlloc!) */
    void *proc_alloc = NULL;
    void *proc_free = NULL;
    check_cu(p_cuGetProcAddress_v2("cuMemAlloc", &proc_alloc, 12000, 0, NULL), "cuGetProcAddress_v2(cuMemAlloc)");
    check_cu(p_cuGetProcAddress_v2("cuMemFree", &proc_free, 12000, 0, NULL), "cuGetProcAddress_v2(cuMemFree)");
    pfn_cuMemAlloc_v2 gpa_alloc = (pfn_cuMemAlloc_v2)proc_alloc;
    pfn_cuMemFree_v2 gpa_free = (pfn_cuMemFree_v2)proc_free;

    size_t chunk1 = 1024ULL * 1024 * 1024; /* 1024 MiB */
    CUdeviceptr ptr1 = 0;
    check_cu(gpa_alloc(&ptr1, chunk1), "cuGetProcAddress cuMemAlloc 1024 MiB");

    size_t free_after = 0, total_after = 0;
    check_cu(p_cuMemGetInfo(&free_after, &total_after), "cuMemGetInfo after 1024 MiB");
    printf("[vram] after 1024 MiB alloc: free=%zu MiB / %zu MiB\n",
           free_after / (1024 * 1024), total_after / (1024 * 1024));
    if (free_after > total - chunk1 + (1024 * 1024)) {
        fprintf(stderr, "FAIL: free memory did not drop after allocation\n");
        return 1;
    }

    /* Try to exceed quota via direct dlsym cuMemAlloc_v2 */
    CUdeviceptr ptr2 = 0;
    CUresult oom = p_cuMemAlloc(&ptr2, 1200ULL * 1024 * 1024);
    if (oom != CUDA_ERROR_OUT_OF_MEMORY) {
        fprintf(stderr, "FAIL: expected CUDA_ERROR_OUT_OF_MEMORY (2), got %d\n", oom);
        return 1;
    }
    printf("[vram] over-quota alloc (1200 MiB on top of 1024 MiB) cleanly denied with CUDA_ERROR_OUT_OF_MEMORY\n");

    /* Free and re-allocate */
    check_cu(gpa_free(ptr1), "cuGetProcAddress cuMemFree");
    CUdeviceptr ptr3 = 0;
    check_cu(p_cuMemAlloc(&ptr3, 1400ULL * 1024 * 1024), "re-alloc 1400 MiB after free");
    check_cu(p_cuMemFree(ptr3), "free 1400 MiB");
    check_cu(p_cuCtxDestroy(ctx), "cuCtxDestroy_v2");
    printf("[vram] PASS\n");
    return 0;
}

static int run_multiproc_gc_test(void) {
    void *lib = dlopen("libcuda.so.1", RTLD_NOW);
    pfn_cuInit p_cuInit = must_sym(lib, "cuInit");
    pfn_cuDeviceGet p_cuDeviceGet = must_sym(lib, "cuDeviceGet");
    pfn_cuCtxCreate_v2 p_cuCtxCreate = must_sym(lib, "cuCtxCreate_v2");
    pfn_cuMemAlloc_v2 p_cuMemAlloc = must_sym(lib, "cuMemAlloc_v2");
    pfn_cuMemFree_v2 p_cuMemFree = must_sym(lib, "cuMemFree_v2");

    int p2c[2], c2p[2];
    if (pipe(p2c) != 0 || pipe(c2p) != 0) return 1;

    /* Fork BEFORE CUDA init (CUDA contexts cannot be inherited across fork) */
    pid_t child = fork();
    if (child == 0) {
        close(p2c[1]);
        close(c2p[0]);
        char ch;
        if (read(p2c[0], &ch, 1) != 1) _exit(2);
        check_cu(p_cuInit(0), "child cuInit");
        CUdevice dev = 0;
        CUcontext ctx = NULL;
        check_cu(p_cuDeviceGet(&dev, 0), "child cuDeviceGet");
        check_cu(p_cuCtxCreate(&ctx, 0, dev), "child cuCtxCreate");

        CUdeviceptr cp = 0;
        check_cu(p_cuMemAlloc(&cp, 500ULL * 1024 * 1024), "child alloc 500 MiB");
        /* Exceeding combined 1500 MiB limit (parent holds 900 MiB + child holds 500 MiB) must fail */
        CUdeviceptr cp2 = 0;
        CUresult r = p_cuMemAlloc(&cp2, 300ULL * 1024 * 1024);
        if (r != CUDA_ERROR_OUT_OF_MEMORY) {
            fprintf(stderr, "FAIL: child over-quota returned %d instead of OOM\n", r);
            _exit(3);
        }
        ch = 'K';
        if (write(c2p[1], &ch, 1) != 1) _exit(4);
        /* Hang until parent SIGKILLs us to test dead-PID reclamation */
        pause();
        _exit(0);
    }

    close(p2c[0]);
    close(c2p[1]);

    check_cu(p_cuInit(0), "parent cuInit");
    CUdevice dev = 0;
    CUcontext ctx = NULL;
    check_cu(p_cuDeviceGet(&dev, 0), "parent cuDeviceGet");
    check_cu(p_cuCtxCreate(&ctx, 0, dev), "parent cuCtxCreate");

    CUdeviceptr pp = 0;
    check_cu(p_cuMemAlloc(&pp, 900ULL * 1024 * 1024), "parent alloc 900 MiB");

    char ch = 'G';
    if (write(p2c[1], &ch, 1) != 1) return 1;
    if (read(c2p[0], &ch, 1) != 1 || ch != 'K') {
        fprintf(stderr, "FAIL: child failed shared quota check\n");
        kill(child, SIGKILL);
        return 1;
    }

    /* Kill child abruptly with SIGKILL (no destructor runs!) */
    kill(child, SIGKILL);
    waitpid(child, NULL, 0);

    /* Now parent tries to allocate 500 MiB; must trigger dead-PID GC and succeed! */
    CUdeviceptr pp2 = 0;
    check_cu(p_cuMemAlloc(&pp2, 500ULL * 1024 * 1024), "parent alloc 500 MiB after child SIGKILL");
    check_cu(p_cuMemFree(pp2), "parent free pp2");
    check_cu(p_cuMemFree(pp), "parent free pp");
    printf("[multiproc-gc] PASS (cross-process quota + SIGKILL dead-PID reclamation verified)\n");
    return 0;
}

static int run_worker_slice_test(int id, int hold_ms, size_t alloc_mb) {
    void *lib = dlopen("libcuda.so.1", RTLD_NOW);
    pfn_cuInit p_cuInit = must_sym(lib, "cuInit");
    pfn_cuDeviceGet p_cuDeviceGet = must_sym(lib, "cuDeviceGet");
    pfn_cuCtxCreate_v2 p_cuCtxCreate = must_sym(lib, "cuCtxCreate_v2");
    pfn_cuCtxDestroy_v2 p_cuCtxDestroy = must_sym(lib, "cuCtxDestroy_v2");
    pfn_cuMemAlloc_v2 p_cuMemAlloc = must_sym(lib, "cuMemAlloc_v2");
    pfn_cuMemFree_v2 p_cuMemFree = must_sym(lib, "cuMemFree_v2");
    pfn_cuMemGetInfo_v2 p_cuMemGetInfo = must_sym(lib, "cuMemGetInfo_v2");

    check_cu(p_cuInit(0), "slice cuInit");
    CUdevice dev = 0;
    CUcontext ctx = NULL;
    check_cu(p_cuDeviceGet(&dev, 0), "slice cuDeviceGet");
    check_cu(p_cuCtxCreate(&ctx, 0, dev), "slice cuCtxCreate");

    size_t free_b = 0, total_b = 0;
    check_cu(p_cuMemGetInfo(&free_b, &total_b), "slice cuMemGetInfo");

    CUdeviceptr p = 0;
    check_cu(p_cuMemAlloc(&p, alloc_mb * 1024ULL * 1024ULL), "slice cuMemAlloc");

    /* Slice 0 deliberately attempts an OOM allocation; must NOT affect slices 1..3 */
    if (id == 0) {
        CUdeviceptr bad = 0;
        CUresult r = p_cuMemAlloc(&bad, 2000ULL * 1024ULL * 1024ULL);
        if (r != CUDA_ERROR_OUT_OF_MEMORY) {
            fprintf(stderr, "FAIL: slice 0 expected OOM, got %d\n", r);
            return 1;
        }
    }

    usleep((useconds_t)hold_ms * 1000U);
    check_cu(p_cuMemFree(p), "slice cuMemFree");
    check_cu(p_cuCtxDestroy(ctx), "slice cuCtxDestroy");
    printf("[slice-%d] PASS (saw total=%zu MiB, held %zu MiB concurrently)\n",
           id, total_b / (1024 * 1024), alloc_mb);
    return 0;
}

static int run_sm_bench(int launches) {
    void *lib = dlopen("libcuda.so.1", RTLD_NOW);
    pfn_cuInit p_cuInit = must_sym(lib, "cuInit");
    pfn_cuDeviceGet p_cuDeviceGet = must_sym(lib, "cuDeviceGet");
    pfn_cuCtxCreate_v2 p_cuCtxCreate = must_sym(lib, "cuCtxCreate_v2");
    pfn_cuCtxDestroy_v2 p_cuCtxDestroy = must_sym(lib, "cuCtxDestroy_v2");
    pfn_cuCtxSynchronize p_cuCtxSynchronize = must_sym(lib, "cuCtxSynchronize");
    pfn_cuMemAlloc_v2 p_cuMemAlloc = must_sym(lib, "cuMemAlloc_v2");
    pfn_cuMemFree_v2 p_cuMemFree = must_sym(lib, "cuMemFree_v2");
    pfn_cuModuleLoadData p_cuModuleLoadData = must_sym(lib, "cuModuleLoadData");
    pfn_cuModuleGetFunction p_cuModuleGetFunction = must_sym(lib, "cuModuleGetFunction");
    pfn_cuModuleUnload p_cuModuleUnload = must_sym(lib, "cuModuleUnload");
    pfn_cuLaunchKernel p_cuLaunchKernel = must_sym(lib, "cuLaunchKernel");

    check_cu(p_cuInit(0), "bench cuInit");
    CUdevice dev = 0;
    CUcontext ctx = NULL;
    check_cu(p_cuDeviceGet(&dev, 0), "bench cuDeviceGet");
    check_cu(p_cuCtxCreate(&ctx, 0, dev), "bench cuCtxCreate");

    CUmodule mod = NULL;
    CUfunction fn = NULL;
    check_cu(p_cuModuleLoadData(&mod, BURN_PTX), "cuModuleLoadData");
    check_cu(p_cuModuleGetFunction(&fn, mod, "burn_kernel"), "cuModuleGetFunction");

    const unsigned int blocks = 128;
    const unsigned int threads = 256;
    CUdeviceptr out = 0;
    check_cu(p_cuMemAlloc(&out, (size_t)blocks * threads * sizeof(float)), "bench cuMemAlloc");

    unsigned int iters = 200000;
    void *params[] = {&out, &iters};

    /* Warmup */
    check_cu(p_cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, NULL, params, NULL), "warmup launch");
    check_cu(p_cuCtxSynchronize(), "warmup sync");

    double t0 = now_sec();
    for (int i = 0; i < launches; i++) {
        check_cu(p_cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, NULL, params, NULL), "bench launch");
    }
    check_cu(p_cuCtxSynchronize(), "bench sync");
    double dt = now_sec() - t0;

    printf("ELAPSED_MS=%.1f\n", dt * 1000.0);

    check_cu(p_cuModuleUnload(mod), "cuModuleUnload");
    check_cu(p_cuMemFree(out), "bench cuMemFree");
    check_cu(p_cuCtxDestroy(ctx), "bench cuCtxDestroy");
    return 0;
}

static int parse_int(const char *s) {
    int v = 0;
    for (; s && *s >= '0' && *s <= '9'; s++) {
        v = v * 10 + (*s - '0');
    }
    return v;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <vram|multiproc|slice|bench> [args...]\n", argv[0]);
        return 2;
    }
    if (strcmp(argv[1], "vram") == 0) {
        return run_vram_test();
    }
    if (strcmp(argv[1], "multiproc") == 0) {
        return run_multiproc_gc_test();
    }
    if (strcmp(argv[1], "slice") == 0 && argc >= 5) {
        return run_worker_slice_test(parse_int(argv[2]), parse_int(argv[3]), (size_t)parse_int(argv[4]));
    }
    if (strcmp(argv[1], "bench") == 0) {
        int n = (argc >= 3) ? parse_int(argv[2]) : 80;
        return run_sm_bench(n);
    }
    fprintf(stderr, "unknown mode: %s\n", argv[1]);
    return 2;
}
