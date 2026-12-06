/*
 * vgpu_core.c - Core container-wide shared state, VRAM quota accounting,
 * GPU duty-cycle throttling, and dlsym dispatch for libbeta9_vgpu.so.
 */

#include "vgpu_internal.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef void *(*pfn_dlsym)(void *, const char *);

static pthread_once_t g_init_once = PTHREAD_ONCE_INIT;
static bool g_enabled = false;
static bool g_debug = false;
static uint64_t g_explicit_mem_limit = 0;
static uint64_t g_share_num = 1;
static uint64_t g_share_den = 1;
static uint64_t g_sm_limit_pct = 100;
static uint64_t g_cached_real_total_mem = 0;
static pid_t g_pid = 0;

static vgpu_shared_state_t *g_state = NULL;
static vgpu_shared_state_t g_local_fallback_state;
static bool g_state_is_mmap = false;

static pfn_dlsym g_real_dlsym = NULL;
static __thread int t_in_dlsym = 0;

void vgpu_log(const char *fmt, ...) {
    if (!g_debug) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "[beta9-vgpu pid=%d] ", (int)getpid());
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
}

uint64_t vgpu_monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t parse_env_u64(const char *name, uint64_t def) {
    const char *val = getenv(name);
    if (!val || !*val) {
        return def;
    }
    uint64_t acc = 0;
    for (const char *p = val; *p != '\0'; p++) {
        if (*p < '0' || *p > '9') {
            return def;
        }
        uint64_t digit = (uint64_t)(*p - '0');
        if (acc > (UINT64_MAX - digit) / 10ULL) {
            return def;
        }
        acc = acc * 10ULL + digit;
    }
    return acc;
}

static uint64_t hash_u64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static void init_real_dlsym(void) {
    if (g_real_dlsym != NULL) {
        return;
    }
#if defined(__aarch64__)
    const char *versions[] = {"GLIBC_2.17", "GLIBC_2.34", "GLIBC_2.2.5", NULL};
#else
    const char *versions[] = {"GLIBC_2.2.5", "GLIBC_2.34", "GLIBC_2.17", NULL};
#endif
    for (int i = 0; versions[i] != NULL; i++) {
        void *sym = dlvsym(RTLD_NEXT, "dlsym", versions[i]);
        if (sym != NULL) {
            g_real_dlsym = (pfn_dlsym)sym;
            return;
        }
    }
}

void *vgpu_raw_dlsym(void *handle, const char *symbol) {
    init_real_dlsym();
    if (g_real_dlsym == NULL) {
        return NULL;
    }
    return g_real_dlsym(handle, symbol);
}

static void state_lock(void) {
    if (g_state == NULL) {
        return;
    }
    int rc = pthread_mutex_lock(&g_state->lock);
    if (rc == EOWNERDEAD) {
        pthread_mutex_consistent(&g_state->lock);
    }
}

static void state_unlock(void) {
    if (g_state == NULL) {
        return;
    }
    pthread_mutex_unlock(&g_state->lock);
}

static void init_mutex_process_shared(pthread_mutex_t *mtx, bool shared) {
    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    if (shared) {
        pthread_mutexattr_setpshared(&attr, PTHREAD_PROCESS_SHARED);
        pthread_mutexattr_setrobust(&attr, PTHREAD_MUTEX_ROBUST);
    }
    pthread_mutex_init(mtx, &attr);
    pthread_mutexattr_destroy(&attr);
}

static void init_shared_state(void) {
    const char *path = getenv("BETA9_VGPU_STATE_PATH");
    if (!path || !*path) {
        path = "/dev/shm/beta9_vgpu_state.bin";
    }

    int fd = open(path, O_RDWR | O_CREAT, 0666);
    if (fd >= 0) {
        struct stat st;
        if (fstat(fd, &st) == 0) {
            bool need_init = ((size_t)st.st_size < sizeof(vgpu_shared_state_t));
            if (need_init) {
                if (ftruncate(fd, (off_t)sizeof(vgpu_shared_state_t)) != 0) {
                    close(fd);
                    fd = -1;
                }
            }
            if (fd >= 0) {
                void *mem = mmap(NULL, sizeof(vgpu_shared_state_t), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                close(fd);
                if (mem != MAP_FAILED) {
                    vgpu_shared_state_t *s = (vgpu_shared_state_t *)mem;
                    uint32_t expected = 0;
                    if (__atomic_compare_exchange_n(&s->magic, &expected, 1U, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
                        memset(((char *)s) + sizeof(uint32_t), 0, sizeof(vgpu_shared_state_t) - sizeof(uint32_t));
                        s->version = VGPU_STATE_VERSION;
                        init_mutex_process_shared(&s->lock, true);
                        __atomic_store_n(&s->magic, VGPU_STATE_MAGIC, __ATOMIC_RELEASE);
                    } else {
                        for (int i = 0; i < 1000 && __atomic_load_n(&s->magic, __ATOMIC_ACQUIRE) != VGPU_STATE_MAGIC; i++) {
                            struct timespec ts = {0, 100000};
                            nanosleep(&ts, NULL);
                        }
                    }
                    if (__atomic_load_n(&s->magic, __ATOMIC_ACQUIRE) == VGPU_STATE_MAGIC &&
                        s->version == VGPU_STATE_VERSION) {
                        g_state = s;
                        g_state_is_mmap = true;
                        return;
                    }
                    munmap(mem, sizeof(vgpu_shared_state_t));
                }
            }
        } else {
            close(fd);
        }
    }

    memset(&g_local_fallback_state, 0, sizeof(g_local_fallback_state));
    g_local_fallback_state.magic = VGPU_STATE_MAGIC;
    g_local_fallback_state.version = VGPU_STATE_VERSION;
    init_mutex_process_shared(&g_local_fallback_state.lock, false);
    g_state = &g_local_fallback_state;
    g_state_is_mmap = false;
}

static void vgpu_after_fork(void) {
    g_pid = getpid();
    vgpu_cuda_after_fork();
    vgpu_gl_after_fork();
    vgpu_vulkan_after_fork();
    if (!g_state_is_mmap && g_state != NULL) {
        pthread_mutex_init(&g_state->lock, NULL);
    }
}

static void vgpu_init_internal(void) {
    init_real_dlsym();
    g_pid = getpid();
    pthread_atfork(NULL, NULL, vgpu_after_fork);

    const char *enabled_env = getenv("BETA9_VGPU_ENABLED");
    const char *debug_env = getenv("BETA9_VGPU_DEBUG");
    g_debug = (debug_env != NULL && strcmp(debug_env, "1") == 0);

    g_explicit_mem_limit = parse_env_u64("BETA9_VGPU_MEMORY_LIMIT_BYTES", 0);
    g_share_num = parse_env_u64("BETA9_VGPU_SHARE_NUMERATOR", 1);
    g_share_den = parse_env_u64("BETA9_VGPU_SHARE_DENOMINATOR", 1);
    if (g_share_num == 0) g_share_num = 1;
    if (g_share_den == 0) g_share_den = 1;
    if (g_share_num > g_share_den) g_share_num = g_share_den;

    /*
     * Compute/render duty-cycle throttling is opt-in (default 100% = native
     * NVIDIA hardware time-slicing without userspace nanosleep pauses) so
     * interactive graphics/desktop/game workloads avoid frame-pacing stalls.
     * Set BETA9_VGPU_SM_LIMIT_PERCENT (< 100) to enable proportional throttling.
     */
    g_sm_limit_pct = parse_env_u64("BETA9_VGPU_SM_LIMIT_PERCENT", 100ULL);
    if (g_sm_limit_pct < 1) g_sm_limit_pct = 1;
    if (g_sm_limit_pct > 100) g_sm_limit_pct = 100;

    g_enabled = (enabled_env != NULL && strcmp(enabled_env, "1") == 0) ||
                (g_explicit_mem_limit > 0) ||
                (g_share_den > 1) ||
                (g_sm_limit_pct < 100);

    if (!g_enabled) {
        return;
    }

    init_shared_state();
    vgpu_log("initialized: mem_limit=%" PRIu64 " share=%" PRIu64 "/%" PRIu64 " sm_pct=%" PRIu64 " shared=%d",
             g_explicit_mem_limit, g_share_num, g_share_den, g_sm_limit_pct, g_state_is_mmap ? 1 : 0);
}

void vgpu_ensure_init(void) {
    pthread_once(&g_init_once, vgpu_init_internal);
}

bool vgpu_is_enabled(void) {
    return g_enabled;
}

bool vgpu_is_debug(void) {
    return g_debug;
}

uint64_t vgpu_sm_limit_percent(void) {
    return g_sm_limit_pct;
}

void vgpu_set_known_real_total_memory(uint64_t real_total) {
    if (real_total == 0) {
        return;
    }
    uint64_t cur = __atomic_load_n(&g_cached_real_total_mem, __ATOMIC_ACQUIRE);
    if (real_total > cur) {
        __atomic_store_n(&g_cached_real_total_mem, real_total, __ATOMIC_RELEASE);
    }
}

uint64_t vgpu_effective_memory_limit(uint64_t known_real_total) {
    if (known_real_total > 0) {
        vgpu_set_known_real_total_memory(known_real_total);
    } else {
        known_real_total = __atomic_load_n(&g_cached_real_total_mem, __ATOMIC_ACQUIRE);
        if (known_real_total == 0) {
            known_real_total = vgpu_cuda_query_real_total_memory();
            if (known_real_total > 0) {
                vgpu_set_known_real_total_memory(known_real_total);
            }
        }
    }

    if (g_explicit_mem_limit > 0) {
        if (known_real_total > 0 && g_explicit_mem_limit > known_real_total) {
            return known_real_total;
        }
        return g_explicit_mem_limit;
    }
    if (g_share_den > 1 && known_real_total > 0) {
        return (known_real_total / g_share_den) * g_share_num;
    }
    return known_real_total;
}

static void gc_dead_pids_locked(void) {
    pid_t me = getpid();
    uint64_t reclaimed = 0;
    for (uint32_t i = 0; i < VGPU_MAX_ALLOCS; i++) {
        vgpu_alloc_entry_t *e = &g_state->entries[i];
        if (e->state != VGPU_SLOT_OCCUPIED || e->pid == me || e->pid <= 0) {
            continue;
        }
        if (kill(e->pid, 0) == -1 && errno == ESRCH) {
            if (g_state->used_bytes >= e->size) {
                g_state->used_bytes -= e->size;
            } else {
                g_state->used_bytes = 0;
            }
            reclaimed += e->size;
            e->state = VGPU_SLOT_TOMBSTONE;
            e->key = 0;
            e->owner = 0;
            e->size = 0;
            e->pid = 0;
            if (g_state->occupied_slots > 0) {
                g_state->occupied_slots--;
            }
        }
    }
    if (reclaimed > 0) {
        vgpu_log("reclaimed %" PRIu64 " bytes from exited peer processes", reclaimed);
    }
}

__attribute__((destructor))
static void vgpu_process_cleanup(void) {
    if (!g_enabled || g_state == NULL) {
        return;
    }
    pid_t me = getpid();
    state_lock();
    uint64_t reclaimed = 0;
    for (uint32_t i = 0; i < VGPU_MAX_ALLOCS; i++) {
        vgpu_alloc_entry_t *e = &g_state->entries[i];
        if (e->state == VGPU_SLOT_OCCUPIED && e->pid == me) {
            if (g_state->used_bytes >= e->size) {
                g_state->used_bytes -= e->size;
            } else {
                g_state->used_bytes = 0;
            }
            reclaimed += e->size;
            e->state = VGPU_SLOT_TOMBSTONE;
            e->key = 0;
            e->owner = 0;
            e->size = 0;
            e->pid = 0;
            if (g_state->occupied_slots > 0) {
                g_state->occupied_slots--;
            }
        }
    }
    state_unlock();
    if (reclaimed > 0) {
        vgpu_log("destructor reclaimed %" PRIu64 " bytes for pid %d", reclaimed, (int)me);
    }
}

bool vgpu_reserve_memory(uint64_t bytes) {
    if (!g_enabled || bytes == 0 || g_state == NULL) {
        return true;
    }
    uint64_t limit = vgpu_effective_memory_limit(0);
    if (limit == 0) {
        return true;
    }

    state_lock();
    if (g_state->used_bytes + bytes > limit) {
        gc_dead_pids_locked();
    }
    if (g_state->used_bytes + bytes > limit) {
        g_state->oom_count++;
        uint64_t used = g_state->used_bytes;
        state_unlock();
        vgpu_log("OOM denied: requested=%" PRIu64 " used=%" PRIu64 " limit=%" PRIu64, bytes, used, limit);
        return false;
    }
    g_state->used_bytes += bytes;
    if (g_state->used_bytes > g_state->peak_bytes) {
        g_state->peak_bytes = g_state->used_bytes;
    }
    state_unlock();
    return true;
}

void vgpu_rollback_memory(uint64_t bytes) {
    if (!g_enabled || bytes == 0 || g_state == NULL) {
        return;
    }
    state_lock();
    if (g_state->used_bytes >= bytes) {
        g_state->used_bytes -= bytes;
    } else {
        g_state->used_bytes = 0;
    }
    state_unlock();
}

void vgpu_record_allocation(uint64_t key, uint64_t owner, uint64_t bytes, uint8_t kind) {
    if (!g_enabled || key == 0 || bytes == 0 || g_state == NULL) {
        return;
    }
    pid_t me = getpid();
    state_lock();
    if (g_state->occupied_slots > (VGPU_MAX_ALLOCS * 7U) / 10U) {
        gc_dead_pids_locked();
    }
    uint32_t idx = (uint32_t)(hash_u64(key ^ ((uint64_t)kind << 56)) & VGPU_ALLOC_MASK);
    int32_t first_tombstone = -1;
    for (uint32_t probe = 0; probe < VGPU_MAX_ALLOCS; probe++) {
        uint32_t pos = (idx + probe) & VGPU_ALLOC_MASK;
        vgpu_alloc_entry_t *e = &g_state->entries[pos];
        if (e->state == VGPU_SLOT_OCCUPIED && e->key == key && e->kind == kind && e->pid == me) {
            if (g_state->used_bytes >= e->size) {
                g_state->used_bytes -= e->size;
            }
            e->size = bytes;
            e->owner = owner;
            state_unlock();
            return;
        }
        if (e->state == VGPU_SLOT_TOMBSTONE && first_tombstone < 0) {
            first_tombstone = (int32_t)pos;
        }
        if (e->state == VGPU_SLOT_EMPTY) {
            uint32_t target = (first_tombstone >= 0) ? (uint32_t)first_tombstone : pos;
            vgpu_alloc_entry_t *dst = &g_state->entries[target];
            dst->key = key;
            dst->owner = owner;
            dst->size = bytes;
            dst->pid = me;
            dst->state = VGPU_SLOT_OCCUPIED;
            dst->kind = kind;
            g_state->occupied_slots++;
            state_unlock();
            return;
        }
    }
    if (first_tombstone >= 0) {
        vgpu_alloc_entry_t *dst = &g_state->entries[(uint32_t)first_tombstone];
        dst->key = key;
        dst->owner = owner;
        dst->size = bytes;
        dst->pid = me;
        dst->state = VGPU_SLOT_OCCUPIED;
        dst->kind = kind;
        g_state->occupied_slots++;
    }
    state_unlock();
}

/*
 * Atomically checks quota and updates (or inserts/deletes) an allocation keyed
 * by (pid, kind, key). Used by OpenGL buffers, textures, and renderbuffers where
 * re-specifying an existing object ID replaces its previous backing storage.
 */
bool vgpu_update_allocation(uint64_t key, uint64_t owner, uint64_t new_bytes, uint8_t kind) {
    if (!g_enabled || key == 0 || g_state == NULL) {
        return true;
    }
    uint64_t limit = vgpu_effective_memory_limit(0);
    pid_t me = getpid();

    state_lock();
    if (g_state->occupied_slots > (VGPU_MAX_ALLOCS * 7U) / 10U) {
        gc_dead_pids_locked();
    }

    uint32_t idx = (uint32_t)(hash_u64(key ^ ((uint64_t)kind << 56)) & VGPU_ALLOC_MASK);
    int32_t existing_pos = -1;
    int32_t first_tombstone = -1;
    int32_t empty_pos = -1;

    for (uint32_t probe = 0; probe < VGPU_MAX_ALLOCS; probe++) {
        uint32_t pos = (idx + probe) & VGPU_ALLOC_MASK;
        vgpu_alloc_entry_t *e = &g_state->entries[pos];
        if (e->state == VGPU_SLOT_OCCUPIED && e->key == key && e->kind == kind && e->pid == me) {
            existing_pos = (int32_t)pos;
            break;
        }
        if (e->state == VGPU_SLOT_TOMBSTONE && first_tombstone < 0) {
            first_tombstone = (int32_t)pos;
        }
        if (e->state == VGPU_SLOT_EMPTY) {
            empty_pos = (int32_t)pos;
            break;
        }
    }

    uint64_t old_bytes = (existing_pos >= 0) ? g_state->entries[existing_pos].size : 0;
    if (new_bytes > old_bytes && limit > 0) {
        uint64_t delta = new_bytes - old_bytes;
        if (g_state->used_bytes + delta > limit) {
            gc_dead_pids_locked();
        }
        if (g_state->used_bytes + delta > limit) {
            g_state->oom_count++;
            uint64_t used = g_state->used_bytes;
            state_unlock();
            vgpu_log("OOM denied (update kind=%u): new=%" PRIu64 " old=%" PRIu64 " used=%" PRIu64 " limit=%" PRIu64,
                     (unsigned)kind, new_bytes, old_bytes, used, limit);
            return false;
        }
    }

    if (new_bytes >= old_bytes) {
        g_state->used_bytes += (new_bytes - old_bytes);
        if (g_state->used_bytes > g_state->peak_bytes) {
            g_state->peak_bytes = g_state->used_bytes;
        }
    } else {
        uint64_t diff = old_bytes - new_bytes;
        g_state->used_bytes = (g_state->used_bytes >= diff) ? (g_state->used_bytes - diff) : 0;
    }

    if (new_bytes == 0) {
        if (existing_pos >= 0) {
            vgpu_alloc_entry_t *e = &g_state->entries[existing_pos];
            e->state = VGPU_SLOT_TOMBSTONE;
            e->key = 0;
            e->owner = 0;
            e->size = 0;
            e->pid = 0;
            if (g_state->occupied_slots > 0) {
                g_state->occupied_slots--;
            }
        }
    } else if (existing_pos >= 0) {
        g_state->entries[existing_pos].size = new_bytes;
        g_state->entries[existing_pos].owner = owner;
    } else {
        int32_t target = (first_tombstone >= 0) ? first_tombstone : empty_pos;
        if (target >= 0) {
            vgpu_alloc_entry_t *dst = &g_state->entries[target];
            dst->key = key;
            dst->owner = owner;
            dst->size = new_bytes;
            dst->pid = me;
            dst->state = VGPU_SLOT_OCCUPIED;
            dst->kind = kind;
            g_state->occupied_slots++;
        }
    }

    state_unlock();
    return true;
}

void vgpu_release_allocation(uint64_t key, uint8_t kind) {
    if (!g_enabled || key == 0 || g_state == NULL) {
        return;
    }
    pid_t me = getpid();
    state_lock();
    uint32_t idx = (uint32_t)(hash_u64(key ^ ((uint64_t)kind << 56)) & VGPU_ALLOC_MASK);
    for (uint32_t probe = 0; probe < VGPU_MAX_ALLOCS; probe++) {
        uint32_t pos = (idx + probe) & VGPU_ALLOC_MASK;
        vgpu_alloc_entry_t *e = &g_state->entries[pos];
        if (e->state == VGPU_SLOT_EMPTY) {
            break;
        }
        if (e->state == VGPU_SLOT_OCCUPIED && e->key == key && e->kind == kind && e->pid == me) {
            if (g_state->used_bytes >= e->size) {
                g_state->used_bytes -= e->size;
            } else {
                g_state->used_bytes = 0;
            }
            e->state = VGPU_SLOT_TOMBSTONE;
            e->key = 0;
            e->owner = 0;
            e->size = 0;
            e->pid = 0;
            if (g_state->occupied_slots > 0) {
                g_state->occupied_slots--;
            }
            break;
        }
    }
    state_unlock();
}

void vgpu_release_by_owner(uint64_t owner, uint8_t kind) {
    if (!g_enabled || owner == 0 || g_state == NULL) {
        return;
    }
    pid_t me = getpid();
    state_lock();
    for (uint32_t i = 0; i < VGPU_MAX_ALLOCS; i++) {
        vgpu_alloc_entry_t *e = &g_state->entries[i];
        if (e->state == VGPU_SLOT_OCCUPIED && e->pid == me && e->kind == kind && e->owner == owner) {
            if (g_state->used_bytes >= e->size) {
                g_state->used_bytes -= e->size;
            } else {
                g_state->used_bytes = 0;
            }
            e->state = VGPU_SLOT_TOMBSTONE;
            e->key = 0;
            e->owner = 0;
            e->size = 0;
            e->pid = 0;
            if (g_state->occupied_slots > 0) {
                g_state->occupied_slots--;
            }
        }
    }
    state_unlock();
}

void vgpu_release_key_prefix(uint64_t key_prefix, uint64_t key_mask, uint8_t kind) {
    if (!g_enabled || g_state == NULL) {
        return;
    }
    pid_t me = getpid();
    state_lock();
    for (uint32_t i = 0; i < VGPU_MAX_ALLOCS; i++) {
        vgpu_alloc_entry_t *e = &g_state->entries[i];
        if (e->state == VGPU_SLOT_OCCUPIED && e->pid == me && e->kind == kind &&
            (e->key & key_mask) == key_prefix) {
            if (g_state->used_bytes >= e->size) {
                g_state->used_bytes -= e->size;
            } else {
                g_state->used_bytes = 0;
            }
            e->state = VGPU_SLOT_TOMBSTONE;
            e->key = 0;
            e->owner = 0;
            e->size = 0;
            e->pid = 0;
            if (g_state->occupied_slots > 0) {
                g_state->occupied_slots--;
            }
        }
    }
    state_unlock();
}

uint64_t vgpu_current_used_bytes(void) {
    if (!g_enabled || g_state == NULL) {
        return 0;
    }
    state_lock();
    gc_dead_pids_locked();
    uint64_t used = g_state->used_bytes;
    state_unlock();
    return used;
}

bool vgpu_throttle_should_sample(uint64_t work_units, uint64_t work_threshold,
                                 uint64_t submit_threshold, uint64_t interval_ns) {
    if (!g_enabled || g_sm_limit_pct >= 100 || g_state == NULL) {
        return false;
    }
    uint64_t now = vgpu_monotonic_ns();
    bool sample = false;

    state_lock();
    if (g_state->sm_window_start_ns == 0 || now < g_state->sm_window_start_ns ||
        (now - g_state->sm_window_start_ns) >= VGPU_SM_WINDOW_NS * 4ULL) {
        g_state->sm_window_start_ns = now;
        g_state->sm_busy_ns = 0;
    }
    g_state->sm_submits_since_sync++;
    g_state->sm_pending_work += work_units;
    g_state->sm_last_submit_ns = now;

    if ((work_threshold > 0 && g_state->sm_pending_work >= work_threshold) ||
        (submit_threshold > 0 && g_state->sm_submits_since_sync >= submit_threshold) ||
        (interval_ns > 0 && g_state->sm_last_sync_ns > 0 && now > g_state->sm_last_sync_ns &&
         (now - g_state->sm_last_sync_ns) >= interval_ns)) {
        sample = true;
        g_state->sm_pending_work = 0;
        g_state->sm_submits_since_sync = 0;
        g_state->sm_last_sync_ns = now;
    }
    state_unlock();
    return sample;
}

void vgpu_throttle_account_busy(uint64_t measured_busy_ns, uint64_t max_sleep_ns) {
    if (!g_enabled || g_sm_limit_pct >= 100 || g_state == NULL) {
        return;
    }
    uint64_t budget_ns = (VGPU_SM_WINDOW_NS * g_sm_limit_pct) / 100ULL;
    if (budget_ns < 2000000ULL) {
        budget_ns = 2000000ULL;
    }

    uint64_t now = vgpu_monotonic_ns();
    uint64_t sleep_ns = 0;

    state_lock();
    g_state->sm_busy_ns += measured_busy_ns;
    g_state->sm_last_sync_ns = now;
    if (g_state->sm_busy_ns >= budget_ns) {
        uint64_t busy = g_state->sm_busy_ns;
        sleep_ns = (busy * (100ULL - g_sm_limit_pct)) / g_sm_limit_pct;
        if (max_sleep_ns > 0 && sleep_ns > max_sleep_ns) {
            sleep_ns = max_sleep_ns;
        }
        g_state->sm_busy_ns = 0;
        g_state->sm_window_start_ns = now + sleep_ns;
    }
    state_unlock();

    if (sleep_ns >= 500000ULL) { /* >= 0.5 ms */
        struct timespec req;
        req.tv_sec = (time_t)(sleep_ns / 1000000000ULL);
        req.tv_nsec = (long)(sleep_ns % 1000000000ULL);
        nanosleep(&req, NULL);
    }
}

void *dlsym(void *handle, const char *symbol) {
    init_real_dlsym();
    if (g_real_dlsym == NULL) {
        return NULL;
    }
    if (t_in_dlsym > 0 || handle == RTLD_NEXT) {
        return g_real_dlsym(handle, symbol);
    }

    /* Fast prefix check for CUDA, NVML, OpenGL, EGL, GLX */
    bool maybe_cuda_nvml =
        (symbol[0] == 'c' && symbol[1] == 'u') ||
        (symbol[0] == 'n' && symbol[1] == 'v' && symbol[2] == 'm' && symbol[3] == 'l');
    bool maybe_gl =
        (symbol[0] == 'g' && symbol[1] == 'l') ||
        (symbol[0] == 'e' && symbol[1] == 'g' && symbol[2] == 'l');

    if (!maybe_cuda_nvml && !maybe_gl) {
        return g_real_dlsym(handle, symbol);
    }

    t_in_dlsym++;
    vgpu_ensure_init();
    void *real_fn = g_real_dlsym(handle, symbol);
    void *result = real_fn;
    if (g_enabled && real_fn != NULL) {
        void *hook = NULL;
        if (maybe_cuda_nvml) {
            hook = vgpu_lookup_cuda_nvml_hook(symbol, 0, 0, real_fn);
        } else if (maybe_gl) {
            hook = vgpu_lookup_gl_hook(symbol, real_fn);
        }
        if (hook != NULL) {
            result = hook;
        }
    }
    t_in_dlsym--;
    return result;
}
