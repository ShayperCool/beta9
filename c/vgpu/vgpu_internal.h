#ifndef BETA9_VGPU_INTERNAL_H
#define BETA9_VGPU_INTERNAL_H

#define _GNU_SOURCE

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#define VGPU_STATE_MAGIC    0x42395647U /* "B9VG" */
#define VGPU_STATE_VERSION  2U
#define VGPU_MAX_ALLOCS     32768U      /* Must be power of two */
#define VGPU_ALLOC_MASK     (VGPU_MAX_ALLOCS - 1U)

#define VGPU_SLOT_EMPTY     0U
#define VGPU_SLOT_OCCUPIED  1U
#define VGPU_SLOT_TOMBSTONE 2U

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
    uint64_t owner; /* Optional owner tag (e.g. VkDevice handle) for bulk cleanup */
    uint64_t size;
    pid_t pid;
    uint8_t state;
    uint8_t kind;
    uint16_t pad;
} vgpu_alloc_entry_t;

typedef struct {
    uint32_t magic;
    uint32_t version;
    pthread_mutex_t lock;
    uint64_t used_bytes;
    uint64_t peak_bytes;
    uint64_t oom_count;
    uint64_t occupied_slots;
    uint64_t sm_window_start_ns;
    uint64_t sm_busy_ns;
    uint64_t sm_last_submit_ns;
    uint64_t sm_last_sync_ns;
    uint64_t sm_submits_since_sync;
    uint64_t sm_pending_work;
    vgpu_alloc_entry_t entries[VGPU_MAX_ALLOCS];
} vgpu_shared_state_t;

/* Core lifecycle & config */
void vgpu_ensure_init(void);
bool vgpu_is_enabled(void);
bool vgpu_is_debug(void);
uint64_t vgpu_sm_limit_percent(void);
uint64_t vgpu_monotonic_ns(void);
void vgpu_log(const char *fmt, ...);

/* Symbol resolution */
void *vgpu_raw_dlsym(void *handle, const char *symbol);

/* Unified container-wide VRAM quota & accounting (shared across Vulkan/GL/CUDA/NVML) */
void vgpu_set_known_real_total_memory(uint64_t real_total);
uint64_t vgpu_effective_memory_limit(uint64_t known_real_total);
uint64_t vgpu_current_used_bytes(void);
bool vgpu_reserve_memory(uint64_t bytes);
void vgpu_rollback_memory(uint64_t bytes);
void vgpu_record_allocation(uint64_t key, uint64_t owner, uint64_t bytes, uint8_t kind);
bool vgpu_update_allocation(uint64_t key, uint64_t owner, uint64_t new_bytes, uint8_t kind);
void vgpu_release_allocation(uint64_t key, uint8_t kind);
void vgpu_release_by_owner(uint64_t owner, uint8_t kind);
void vgpu_release_key_prefix(uint64_t key_prefix, uint64_t key_mask, uint8_t kind);

/* Unified GPU compute/render duty-cycle throttling */
bool vgpu_throttle_should_sample(uint64_t work_units, uint64_t work_threshold,
                                 uint64_t submit_threshold, uint64_t interval_ns);
void vgpu_throttle_account_busy(uint64_t measured_busy_ns, uint64_t max_sleep_ns);

/* Backend hooks invoked by core/dlsym */
uint64_t vgpu_cuda_query_real_total_memory(void);
void *vgpu_lookup_cuda_nvml_hook(const char *symbol, int cudaVersion, uint64_t flags, void *real_fn);
void *vgpu_lookup_gl_hook(const char *symbol, void *real_fn);
void vgpu_cuda_after_fork(void);
void vgpu_gl_after_fork(void);
void vgpu_vulkan_after_fork(void);

#endif /* BETA9_VGPU_INTERNAL_H */
