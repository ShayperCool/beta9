#ifndef BETA9_VGPU_INTERNAL_H
#define BETA9_VGPU_INTERNAL_H

#define _GNU_SOURCE

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#define VGPU_API __attribute__((visibility("default")))

#define VGPU_STATE_MAGIC    0x42395647U /* "B9VG" */
#define VGPU_STATE_VERSION  3U
#define VGPU_MAX_ALLOCS     65536U      /* Must be power of two */
#define VGPU_ALLOC_MASK     (VGPU_MAX_ALLOCS - 1U)

#define VGPU_SLOT_EMPTY     0U
#define VGPU_SLOT_OCCUPIED  1U

#define VGPU_KIND_CUDA_DEVPTR      1U
#define VGPU_KIND_CUDA_VMM         2U
#define VGPU_KIND_CUDA_ARRAY       3U
#define VGPU_KIND_CUDA_MIPARRAY    4U
#define VGPU_KIND_VULKAN           5U
#define VGPU_KIND_GL_BUFFER        6U
#define VGPU_KIND_GL_TEXTURE       7U
#define VGPU_KIND_GL_RENDERBUFFER  8U

#define VGPU_SM_WINDOW_NS          40000000ULL  /* 40 ms duty-cycle window */
#define VGPU_SM_SYNC_INTERVAL_NS   10000000ULL  /* 10 ms max unsynced burst cadence */
#define VGPU_SM_MAX_SLEEP_NS       120000000ULL /* 120 ms max sleep (compute) */
#define VGPU_GFX_MAX_SLEEP_NS      80000000ULL  /* 80 ms max sleep (smooth graphics pacing) */

typedef struct {
    uint64_t key;
    uint64_t owner; /* Owner tag (VkDevice, CUcontext, GL share-group/tex) */
    uint64_t size;
    pid_t pid;
    uint8_t state;
    uint8_t kind;
    uint16_t pad;
} vgpu_alloc_entry_t;

typedef struct {
    uint32_t magic;
    uint32_t version;
    /* Fixed arch-independent header offsets (bytes 8..39) for host telemetry reads */
    uint64_t used_bytes;
    uint64_t peak_bytes;
    uint64_t oom_count;
    uint64_t occupied_slots;
    pthread_mutex_t lock;
    uint64_t sm_window_start_ns;
    uint64_t sm_busy_ns;
    uint64_t sm_last_submit_ns;
    uint64_t sm_last_sync_ns;
    uint64_t sm_submits_since_sync;
    uint64_t sm_pending_work;
    vgpu_alloc_entry_t entries[VGPU_MAX_ALLOCS];
} vgpu_shared_state_t;

static inline uint64_t vgpu_mul_sat(uint64_t a, uint64_t b) {
    uint64_t res = 0;
    if (__builtin_mul_overflow(a, b, &res)) {
        return UINT64_MAX;
    }
    return res;
}

static inline uint64_t vgpu_add_sat(uint64_t a, uint64_t b) {
    uint64_t res = 0;
    if (__builtin_add_overflow(a, b, &res)) {
        return UINT64_MAX;
    }
    return res;
}

static inline uint64_t vgpu_hash_u64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

/* Core lifecycle & config */
void vgpu_ensure_init(void);
bool vgpu_is_enabled(void);
bool vgpu_is_debug(void);
uint64_t vgpu_sm_limit_percent(void);
uint64_t vgpu_monotonic_ns(void);
void vgpu_log(const char *fmt, ...);

/* Symbol resolution & self-DSO detection */
void *vgpu_raw_dlsym(void *handle, const char *symbol);
bool vgpu_is_self_addr(const void *addr);

/* Unified container-wide VRAM quota & accounting (shared across Vulkan/GL/CUDA/NVML) */
void vgpu_set_known_real_total_memory(uint64_t real_total);
uint64_t vgpu_effective_memory_limit(uint64_t known_real_total);
uint64_t vgpu_current_used_bytes(void);
bool vgpu_reserve_memory(uint64_t bytes);
void vgpu_rollback_memory(uint64_t bytes);
bool vgpu_record_allocation(uint64_t key, uint64_t owner, uint64_t bytes, uint8_t kind);
bool vgpu_update_allocation(uint64_t key, uint64_t owner, uint64_t new_bytes, uint8_t kind);
void vgpu_force_update_allocation(uint64_t key, uint64_t owner, uint64_t new_bytes, uint8_t kind);
bool vgpu_update_allocation_grow_only(uint64_t key, uint64_t owner, uint64_t new_bytes, uint8_t kind, uint64_t *prev_bytes_out);
bool vgpu_replace_owner_allocation(uint64_t key, uint64_t owner, uint64_t new_bytes, uint8_t kind);
bool vgpu_reserve_owner_delta(uint64_t owner, uint64_t new_bytes, uint8_t kind, uint64_t *reserved_out);
void vgpu_commit_owner_replacement(uint64_t key, uint64_t owner, uint64_t new_bytes, uint64_t pre_reserved, uint8_t kind);
void vgpu_restore_allocation(uint64_t key, uint64_t owner, uint64_t bytes, uint8_t kind);
uint64_t vgpu_release_allocation(uint64_t key, uint64_t owner, uint8_t kind);
uint64_t vgpu_release_allocation_ex(uint64_t key, uint64_t owner, uint8_t kind, uint64_t *out_owner);
void vgpu_release_by_owner(uint64_t owner, uint8_t kind);
void vgpu_release_by_owners(const uint64_t *owners, size_t count, uint8_t kind);
void vgpu_release_key_prefix(uint64_t key_prefix, uint64_t key_mask, uint8_t kind);

/* Unified GPU compute/render duty-cycle throttling */
bool vgpu_throttle_should_sample(uint64_t work_units, uint64_t work_threshold,
                                 uint64_t submit_threshold, uint64_t interval_ns);
void vgpu_throttle_account_busy(uint64_t measured_busy_ns, uint64_t max_sleep_ns);

/* Backend hooks invoked by core/dlsym & fork handlers */
uint64_t vgpu_cuda_query_real_total_memory(void);
void *vgpu_lookup_cuda_nvml_hook(const char *symbol, int cudaVersion, uint64_t flags, void *real_fn, bool from_dlsym);
void *vgpu_lookup_gl_hook(const char *symbol, void *real_fn);

void vgpu_cuda_fork_prepare(void);
void vgpu_cuda_fork_parent(void);
void vgpu_cuda_fork_child(void);

void vgpu_gl_fork_prepare(void);
void vgpu_gl_fork_parent(void);
void vgpu_gl_fork_child(void);

void vgpu_vulkan_fork_prepare(void);
void vgpu_vulkan_fork_parent(void);
void vgpu_vulkan_fork_child(void);

#endif /* BETA9_VGPU_INTERNAL_H */
