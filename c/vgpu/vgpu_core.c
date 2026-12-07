/*
 * vgpu_core.c - Core container-wide shared state, VRAM quota accounting,
 * GPU duty-cycle throttling, and dlsym dispatch for libbeta9_vgpu.so.
 */

#include "vgpu_internal.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <link.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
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

static vgpu_shared_state_t *g_state = NULL;
static vgpu_shared_state_t g_local_fallback_state;
static bool g_state_is_mmap = false;

static pfn_dlsym g_real_dlsym = NULL;
static const void *g_self_base = NULL;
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

static inline uint32_t alloc_bucket(uint64_t key, uint8_t kind) {
    return (uint32_t)(vgpu_hash_u64(key ^ ((uint64_t)kind << 56)) & VGPU_ALLOC_MASK);
}

static void init_real_dlsym(void) {
    if (__atomic_load_n(&g_self_base, __ATOMIC_ACQUIRE) == NULL) {
        Dl_info self_info;
        if (dladdr((const void *)init_real_dlsym, &self_info) != 0 && self_info.dli_fbase != NULL) {
            __atomic_store_n(&g_self_base, self_info.dli_fbase, __ATOMIC_RELEASE);
        }
    }
    if (__atomic_load_n(&g_real_dlsym, __ATOMIC_ACQUIRE) != NULL) {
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
            __atomic_store_n(&g_real_dlsym, (pfn_dlsym)sym, __ATOMIC_RELEASE);
            (void)dlerror();
            return;
        }
    }
    (void)dlerror();
}

bool vgpu_is_self_addr(const void *addr) {
    if (addr == NULL) {
        return false;
    }
    const void *self_base = __atomic_load_n(&g_self_base, __ATOMIC_ACQUIRE);
    if (self_base == NULL) {
        init_real_dlsym();
        self_base = __atomic_load_n(&g_self_base, __ATOMIC_ACQUIRE);
    }
    if (self_base == NULL) {
        return false;
    }
    Dl_info info;
    if (dladdr(addr, &info) != 0 && info.dli_fbase == self_base) {
        return true;
    }
    return false;
}

void *vgpu_raw_dlsym(void *handle, const char *symbol) {
    init_real_dlsym();
    pfn_dlsym fn = __atomic_load_n(&g_real_dlsym, __ATOMIC_ACQUIRE);
    if (fn == NULL) {
        return NULL;
    }
    return fn(handle, symbol);
}

/*
 * Knuth Algorithm R backward-shift deletion for linear-probing open addressing.
 * Preserves probe chains with zero tombstones so lookup latency remains O(1)
 * regardless of container lifetime and allocation churn.
 */
static void erase_slot_locked(uint32_t i) {
    uint32_t j = i;
    for (;;) {
        j = (j + 1U) & VGPU_ALLOC_MASK;
        vgpu_alloc_entry_t *ej = &g_state->entries[j];
        if (ej->state == VGPU_SLOT_EMPTY) {
            break;
        }
        uint32_t r = alloc_bucket(ej->key, ej->kind);
        if (((j - r) & VGPU_ALLOC_MASK) >= ((j - i) & VGPU_ALLOC_MASK)) {
            g_state->entries[i] = *ej;
            i = j;
        }
    }
    memset(&g_state->entries[i], 0, sizeof(vgpu_alloc_entry_t));
}

static uint64_t gc_dead_pids_locked(void) {
    pid_t me = getpid();
    uint64_t reclaimed = 0;
    uint32_t i = 0;
    while (i < VGPU_MAX_ALLOCS) {
        vgpu_alloc_entry_t *e = &g_state->entries[i];
        if (e->state == VGPU_SLOT_OCCUPIED && e->pid != me && e->pid > 0 &&
            kill(e->pid, 0) == -1 && errno == ESRCH) {
            uint64_t sz = e->size;
            if (g_state->used_bytes >= sz) {
                g_state->used_bytes -= sz;
            } else {
                g_state->used_bytes = 0;
            }
            reclaimed += sz;
            if (g_state->occupied_slots > 0) {
                g_state->occupied_slots--;
            }
            erase_slot_locked(i);
            continue; /* Re-check slot i after backward shift */
        }
        i++;
    }
    return reclaimed;
}

/*
 * Recompute used_bytes and occupied_slots from entries[] after recovering a
 * robust mutex whose previous owner was SIGKILL'd mid-mutation.
 * Also deduplicates any (pid, kind, key) entry left duplicated if a peer was
 * killed inside erase_slot_locked() between copying an entry and zeroing its
 * old slot.
 */
static void reconcile_state_locked(void) {
    for (uint32_t i = 0; i < VGPU_MAX_ALLOCS; i++) {
        if (g_state->entries[i].state != VGPU_SLOT_OCCUPIED) {
            continue;
        }
        pid_t pid = g_state->entries[i].pid;
        uint8_t kind = g_state->entries[i].kind;
        uint64_t key = g_state->entries[i].key;
        uint32_t j = (i + 1U) & VGPU_ALLOC_MASK;
        while (j != i && g_state->entries[j].state == VGPU_SLOT_OCCUPIED) {
            if (g_state->entries[j].pid == pid &&
                g_state->entries[j].kind == kind &&
                g_state->entries[j].key == key) {
                erase_slot_locked(j);
                continue; /* Re-check slot j after backward shift */
            }
            j = (j + 1U) & VGPU_ALLOC_MASK;
        }
    }

    uint64_t total_used = 0;
    uint64_t total_occ = 0;
    for (uint32_t i = 0; i < VGPU_MAX_ALLOCS; i++) {
        vgpu_alloc_entry_t *e = &g_state->entries[i];
        if (e->state == VGPU_SLOT_OCCUPIED) {
            total_used = vgpu_add_sat(total_used, e->size);
            total_occ++;
        }
    }
    g_state->used_bytes = total_used;
    g_state->occupied_slots = total_occ;
    (void)gc_dead_pids_locked();
}

static bool state_lock(void) {
    if (g_state == NULL) {
        return false;
    }
    int rc = pthread_mutex_lock(&g_state->lock);
    if (rc == 0) {
        return true;
    }
    if (rc == EOWNERDEAD) {
        pthread_mutex_consistent(&g_state->lock);
        reconcile_state_locked();
        return true;
    }
    return false;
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
        /*
         * Serialize state file sizing and initialization across processes with
         * flock(2), which the kernel automatically releases if a process dies
         * mid-initialization. Retry on EINTR; if locking fails, fall back rather
         * than racing unserialized shared-memory initialization.
         */
        int lock_rc;
        do {
            lock_rc = flock(fd, LOCK_EX);
        } while (lock_rc == -1 && errno == EINTR);
        if (lock_rc != 0) {
            close(fd);
            fd = -1;
        }
    }
    if (fd >= 0) {
        (void)fchmod(fd, 0666); /* Allow multi-UID processes inside container to mmap RW */

        struct stat st;
        if (fstat(fd, &st) == 0) {
            bool size_ok = ((size_t)st.st_size >= sizeof(vgpu_shared_state_t));
            if (!size_ok) {
                int falloc_rc = posix_fallocate(fd, 0, (off_t)sizeof(vgpu_shared_state_t));
                if (falloc_rc == 0) {
                    size_ok = true;
                } else if (falloc_rc == EOPNOTSUPP || falloc_rc == EINVAL || falloc_rc == ENODEV) {
                    size_ok = (ftruncate(fd, (off_t)sizeof(vgpu_shared_state_t)) == 0);
                }
            }
            if (size_ok) {
                void *mem = mmap(NULL, sizeof(vgpu_shared_state_t), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                if (mem != MAP_FAILED) {
                    vgpu_shared_state_t *s = (vgpu_shared_state_t *)mem;
                    if (s->magic != VGPU_STATE_MAGIC || s->version != VGPU_STATE_VERSION) {
                        memset(s, 0, sizeof(vgpu_shared_state_t));
                        s->version = VGPU_STATE_VERSION;
                        init_mutex_process_shared(&s->lock, true);
                        __atomic_store_n(&s->magic, VGPU_STATE_MAGIC, __ATOMIC_RELEASE);
                    }
                    flock(fd, LOCK_UN);
                    close(fd);
                    g_state = s;
                    g_state_is_mmap = true;
                    return;
                }
            }
        }
        flock(fd, LOCK_UN);
        close(fd);
    }

    memset(&g_local_fallback_state, 0, sizeof(g_local_fallback_state));
    g_local_fallback_state.magic = VGPU_STATE_MAGIC;
    g_local_fallback_state.version = VGPU_STATE_VERSION;
    init_mutex_process_shared(&g_local_fallback_state.lock, false);
    g_state = &g_local_fallback_state;
    g_state_is_mmap = false;
}

static void vgpu_fork_prepare(void) {
    vgpu_cuda_fork_prepare();
    vgpu_gl_fork_prepare();
    vgpu_vulkan_fork_prepare();
    if (!g_state_is_mmap && g_state != NULL) {
        (void)state_lock();
    }
}

static void vgpu_fork_parent(void) {
    if (!g_state_is_mmap && g_state != NULL) {
        state_unlock();
    }
    vgpu_vulkan_fork_parent();
    vgpu_gl_fork_parent();
    vgpu_cuda_fork_parent();
}

static void vgpu_fork_child(void) {
    if (!g_state_is_mmap && g_state != NULL) {
        /* Child does not own parent's fallback allocations */
        memset(&g_local_fallback_state, 0, sizeof(g_local_fallback_state));
        g_local_fallback_state.magic = VGPU_STATE_MAGIC;
        g_local_fallback_state.version = VGPU_STATE_VERSION;
        init_mutex_process_shared(&g_local_fallback_state.lock, false);
        g_state = &g_local_fallback_state;
    }
    vgpu_vulkan_fork_child();
    vgpu_gl_fork_child();
    vgpu_cuda_fork_child();
}

static void vgpu_init_internal(void) {
    init_real_dlsym();
    pthread_atfork(vgpu_fork_prepare, vgpu_fork_parent, vgpu_fork_child);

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
    while (real_total > cur) {
        if (__atomic_compare_exchange_n(&g_cached_real_total_mem, &cur, real_total,
                                        false, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {
            break;
        }
    }
}

uint64_t vgpu_effective_memory_limit(uint64_t known_real_total) {
    if (known_real_total > 0) {
        vgpu_set_known_real_total_memory(known_real_total);
    } else {
        known_real_total = __atomic_load_n(&g_cached_real_total_mem, __ATOMIC_ACQUIRE);
    }

    /*
     * When an explicit byte limit is configured, return it immediately without
     * probing CUDA/dlopen (avoids force-loading libcuda in pure GL/Vulkan apps).
     */
    if (g_explicit_mem_limit > 0) {
        if (known_real_total > 0 && g_explicit_mem_limit > known_real_total) {
            return known_real_total;
        }
        return g_explicit_mem_limit;
    }

    if (known_real_total == 0 && g_share_den > 1) {
        uint64_t probed = vgpu_cuda_query_real_total_memory();
        if (probed > 0) {
            vgpu_set_known_real_total_memory(probed);
            known_real_total = probed;
        }
    }

    if (g_share_den > 1 && known_real_total > 0) {
        return (known_real_total / g_share_den) * g_share_num;
    }
    return known_real_total;
}

__attribute__((destructor))
static void vgpu_process_cleanup(void) {
    if (!g_enabled || g_state == NULL) {
        return;
    }
    pid_t me = getpid();
    if (!state_lock()) {
        return;
    }
    uint64_t reclaimed = 0;
    uint32_t i = 0;
    while (i < VGPU_MAX_ALLOCS) {
        vgpu_alloc_entry_t *e = &g_state->entries[i];
        if (e->state == VGPU_SLOT_OCCUPIED && e->pid == me) {
            uint64_t sz = e->size;
            if (g_state->used_bytes >= sz) {
                g_state->used_bytes -= sz;
            } else {
                g_state->used_bytes = 0;
            }
            reclaimed += sz;
            if (g_state->occupied_slots > 0) {
                g_state->occupied_slots--;
            }
            erase_slot_locked(i);
            continue;
        }
        i++;
    }
    state_unlock();
    if (reclaimed > 0) {
        vgpu_log("destructor reclaimed %" PRIu64 " bytes for pid %d", reclaimed, (int)me);
    }
}

static inline bool quota_would_exceed(uint64_t used, uint64_t add, uint64_t limit) {
    return (add > limit) || (used > limit - add);
}

bool vgpu_reserve_memory(uint64_t bytes) {
    if (!g_enabled || bytes == 0 || g_state == NULL) {
        return true;
    }
    uint64_t limit = vgpu_effective_memory_limit(0);

    if (!state_lock()) {
        return false;
    }
    uint64_t reclaimed = 0;
    if (limit > 0) {
        if (quota_would_exceed(g_state->used_bytes, bytes, limit)) {
            reclaimed = gc_dead_pids_locked();
        }
        if (quota_would_exceed(g_state->used_bytes, bytes, limit)) {
            g_state->oom_count++;
            uint64_t used = g_state->used_bytes;
            state_unlock();
            if (reclaimed > 0) {
                vgpu_log("reclaimed %" PRIu64 " bytes from exited peer processes", reclaimed);
            }
            vgpu_log("OOM denied: requested=%" PRIu64 " used=%" PRIu64 " limit=%" PRIu64, bytes, used, limit);
            return false;
        }
    }
    g_state->used_bytes = vgpu_add_sat(g_state->used_bytes, bytes);
    if (g_state->used_bytes > g_state->peak_bytes) {
        g_state->peak_bytes = g_state->used_bytes;
    }
    state_unlock();
    if (reclaimed > 0) {
        vgpu_log("reclaimed %" PRIu64 " bytes from exited peer processes", reclaimed);
    }
    return true;
}

void vgpu_rollback_memory(uint64_t bytes) {
    if (!g_enabled || bytes == 0 || g_state == NULL) {
        return;
    }
    if (!state_lock()) {
        return;
    }
    if (g_state->used_bytes >= bytes) {
        g_state->used_bytes -= bytes;
    } else {
        g_state->used_bytes = 0;
    }
    state_unlock();
}

bool vgpu_record_allocation(uint64_t key, uint64_t owner, uint64_t bytes, uint8_t kind) {
    if (!g_enabled || key == 0 || bytes == 0 || g_state == NULL) {
        return true;
    }
    pid_t me = getpid();
    if (!state_lock()) {
        return false;
    }
    uint64_t reclaimed = 0;
    if (g_state->occupied_slots >= (VGPU_MAX_ALLOCS * 8U) / 10U) {
        reclaimed = gc_dead_pids_locked();
    }

    uint32_t idx = alloc_bucket(key, kind);
    for (uint32_t probe = 0; probe < VGPU_MAX_ALLOCS; probe++) {
        uint32_t pos = (idx + probe) & VGPU_ALLOC_MASK;
        vgpu_alloc_entry_t *e = &g_state->entries[pos];
        if (e->state == VGPU_SLOT_OCCUPIED && e->key == key && e->kind == kind && e->pid == me) {
            /* Replace previous entry for same key without double-counting old size */
            if (g_state->used_bytes >= e->size) {
                g_state->used_bytes -= e->size;
            } else {
                g_state->used_bytes = 0;
            }
            e->size = bytes;
            e->owner = owner;
            state_unlock();
            if (reclaimed > 0) {
                vgpu_log("reclaimed %" PRIu64 " bytes from exited peer processes", reclaimed);
            }
            return true;
        }
        if (e->state == VGPU_SLOT_EMPTY) {
            /* Keep at least 1 empty slot so linear probing always terminates cleanly */
            if (g_state->occupied_slots >= VGPU_MAX_ALLOCS - 1U) {
                break;
            }
            e->key = key;
            e->owner = owner;
            e->size = bytes;
            e->pid = me;
            e->state = VGPU_SLOT_OCCUPIED;
            e->kind = kind;
            g_state->occupied_slots++;
            state_unlock();
            if (reclaimed > 0) {
                vgpu_log("reclaimed %" PRIu64 " bytes from exited peer processes", reclaimed);
            }
            return true;
        }
    }

    state_unlock();
    if (reclaimed > 0) {
        vgpu_log("reclaimed %" PRIu64 " bytes from exited peer processes", reclaimed);
    }
    vgpu_log("allocation table full (%" PRIu64 " slots); denying record for kind=%u",
             (uint64_t)VGPU_MAX_ALLOCS, (unsigned)kind);
    return false;
}

/*
 * Atomically checks quota + table capacity and updates (or inserts/deletes) an
 * allocation keyed by (pid, kind, key). Used by OpenGL buffers, textures, and
 * renderbuffers where re-specifying an existing object ID replaces its storage.
 */
static bool update_allocation_impl(uint64_t key, uint64_t owner, uint64_t new_bytes, uint8_t kind, bool grow_only, bool force, uint64_t *prev_bytes_out) {
    if (prev_bytes_out != NULL) {
        *prev_bytes_out = 0;
    }
    if (!g_enabled || key == 0 || g_state == NULL) {
        return true;
    }
    uint64_t limit = force ? 0 : vgpu_effective_memory_limit(0);
    pid_t me = getpid();

    if (!state_lock()) {
        return false;
    }
    uint64_t reclaimed = 0;
    if (g_state->occupied_slots >= (VGPU_MAX_ALLOCS * 8U) / 10U) {
        reclaimed = gc_dead_pids_locked();
    }

    uint32_t idx = alloc_bucket(key, kind);
    int32_t existing_pos = -1;
    int32_t empty_pos = -1;

    for (uint32_t probe = 0; probe < VGPU_MAX_ALLOCS; probe++) {
        uint32_t pos = (idx + probe) & VGPU_ALLOC_MASK;
        vgpu_alloc_entry_t *e = &g_state->entries[pos];
        if (e->state == VGPU_SLOT_OCCUPIED && e->key == key && e->kind == kind && e->pid == me) {
            existing_pos = (int32_t)pos;
            break;
        }
        if (e->state == VGPU_SLOT_EMPTY) {
            empty_pos = (int32_t)pos;
            break;
        }
    }

    if (grow_only) {
        uint64_t cur = (existing_pos >= 0) ? g_state->entries[existing_pos].size : 0;
        if (prev_bytes_out != NULL) {
            *prev_bytes_out = cur;
        }
        if (new_bytes <= cur) {
            state_unlock();
            return true;
        }
    }

    /* If we need a new table slot, verify capacity BEFORE mutating used_bytes */
    if (new_bytes > 0 && existing_pos < 0 &&
        (empty_pos < 0 || g_state->occupied_slots >= VGPU_MAX_ALLOCS - 1U)) {
        reclaimed += gc_dead_pids_locked();
        if (g_state->occupied_slots >= VGPU_MAX_ALLOCS - 1U) {
            if (!force) {
                g_state->oom_count++;
            }
            state_unlock();
            if (reclaimed > 0) {
                vgpu_log("reclaimed %" PRIu64 " bytes from exited peer processes", reclaimed);
            }
            vgpu_log("OOM denied: allocation table full (update kind=%u)", (unsigned)kind);
            return false;
        }
        /* Re-probe empty_pos after GC shifted entries */
        empty_pos = -1;
        for (uint32_t probe = 0; probe < VGPU_MAX_ALLOCS; probe++) {
            uint32_t pos = (idx + probe) & VGPU_ALLOC_MASK;
            if (g_state->entries[pos].state == VGPU_SLOT_EMPTY) {
                empty_pos = (int32_t)pos;
                break;
            }
        }
        if (empty_pos < 0) {
            if (!force) {
                g_state->oom_count++;
            }
            state_unlock();
            return false;
        }
    }

    uint64_t old_bytes = (existing_pos >= 0) ? g_state->entries[existing_pos].size : 0;
    if (prev_bytes_out != NULL) {
        *prev_bytes_out = old_bytes;
    }
    if (!force && new_bytes > old_bytes && limit > 0) {
        uint64_t delta = new_bytes - old_bytes;
        if (quota_would_exceed(g_state->used_bytes, delta, limit)) {
            reclaimed += gc_dead_pids_locked();
            /* Re-find existing_pos / empty_pos if GC shifted entries */
            existing_pos = -1;
            empty_pos = -1;
            for (uint32_t probe = 0; probe < VGPU_MAX_ALLOCS; probe++) {
                uint32_t pos = (idx + probe) & VGPU_ALLOC_MASK;
                vgpu_alloc_entry_t *e = &g_state->entries[pos];
                if (e->state == VGPU_SLOT_OCCUPIED && e->key == key && e->kind == kind && e->pid == me) {
                    existing_pos = (int32_t)pos;
                    break;
                }
                if (e->state == VGPU_SLOT_EMPTY) {
                    empty_pos = (int32_t)pos;
                    break;
                }
            }
            old_bytes = (existing_pos >= 0) ? g_state->entries[existing_pos].size : 0;
            delta = (new_bytes > old_bytes) ? (new_bytes - old_bytes) : 0;
        }
        if (delta > 0 && quota_would_exceed(g_state->used_bytes, delta, limit)) {
            g_state->oom_count++;
            uint64_t used = g_state->used_bytes;
            state_unlock();
            if (reclaimed > 0) {
                vgpu_log("reclaimed %" PRIu64 " bytes from exited peer processes", reclaimed);
            }
            vgpu_log("OOM denied (update kind=%u): new=%" PRIu64 " old=%" PRIu64 " used=%" PRIu64 " limit=%" PRIu64,
                     (unsigned)kind, new_bytes, old_bytes, used, limit);
            return false;
        }
    }

    if (new_bytes >= old_bytes) {
        g_state->used_bytes = vgpu_add_sat(g_state->used_bytes, new_bytes - old_bytes);
        if (g_state->used_bytes > g_state->peak_bytes) {
            g_state->peak_bytes = g_state->used_bytes;
        }
    } else {
        uint64_t diff = old_bytes - new_bytes;
        g_state->used_bytes = (g_state->used_bytes >= diff) ? (g_state->used_bytes - diff) : 0;
    }

    if (new_bytes == 0) {
        if (existing_pos >= 0) {
            if (g_state->occupied_slots > 0) {
                g_state->occupied_slots--;
            }
            erase_slot_locked((uint32_t)existing_pos);
        }
    } else if (existing_pos >= 0) {
        g_state->entries[existing_pos].size = new_bytes;
        g_state->entries[existing_pos].owner = owner;
    } else if (empty_pos >= 0) {
        vgpu_alloc_entry_t *dst = &g_state->entries[empty_pos];
        dst->key = key;
        dst->owner = owner;
        dst->size = new_bytes;
        dst->pid = me;
        dst->state = VGPU_SLOT_OCCUPIED;
        dst->kind = kind;
        g_state->occupied_slots++;
    }

    state_unlock();
    if (reclaimed > 0) {
        vgpu_log("reclaimed %" PRIu64 " bytes from exited peer processes", reclaimed);
    }
    return true;
}

bool vgpu_update_allocation(uint64_t key, uint64_t owner, uint64_t new_bytes, uint8_t kind) {
    return update_allocation_impl(key, owner, new_bytes, kind, false, false, NULL);
}

void vgpu_force_update_allocation(uint64_t key, uint64_t owner, uint64_t new_bytes, uint8_t kind) {
    (void)update_allocation_impl(key, owner, new_bytes, kind, false, true, NULL);
}

bool vgpu_update_allocation_grow_only(uint64_t key, uint64_t owner, uint64_t new_bytes, uint8_t kind, uint64_t *prev_bytes_out) {
    return update_allocation_impl(key, owner, new_bytes, kind, true, false, prev_bytes_out);
}

/*
 * Two-phase owner replacement for GL immutable texture storage:
 *  1) vgpu_reserve_owner_delta() checks quota & reserves only the positive
 *     delta above existing entries for (pid, kind, owner) WITHOUT erasing them.
 *  2) If the driver call fails, caller rolls back *reserved_out with
 *     vgpu_rollback_memory() leaving existing mutable entries untouched.
 *  3) If the driver call succeeds, vgpu_commit_owner_replacement() atomically
 *     replaces all prior entries for owner with the new entry.
 */
bool vgpu_reserve_owner_delta(uint64_t owner, uint64_t new_bytes, uint8_t kind, uint64_t *reserved_out) {
    if (reserved_out != NULL) {
        *reserved_out = 0;
    }
    if (!g_enabled || owner == 0 || g_state == NULL) {
        return true;
    }
    uint64_t limit = vgpu_effective_memory_limit(0);
    pid_t me = getpid();

    if (!state_lock()) {
        return false;
    }
    uint64_t reclaimed = 0;
    if (g_state->occupied_slots >= (VGPU_MAX_ALLOCS * 8U) / 10U) {
        reclaimed = gc_dead_pids_locked();
    }

    uint64_t old_bytes = 0;
    uint32_t old_count = 0;
    for (uint32_t i = 0; i < VGPU_MAX_ALLOCS; i++) {
        vgpu_alloc_entry_t *e = &g_state->entries[i];
        if (e->state == VGPU_SLOT_OCCUPIED && e->pid == me && e->kind == kind && e->owner == owner) {
            old_bytes = vgpu_add_sat(old_bytes, e->size);
            old_count++;
        }
    }

    if (new_bytes > 0 && old_count == 0 && g_state->occupied_slots >= VGPU_MAX_ALLOCS - 1U) {
        reclaimed += gc_dead_pids_locked();
        if (g_state->occupied_slots >= VGPU_MAX_ALLOCS - 1U) {
            g_state->oom_count++;
            state_unlock();
            if (reclaimed > 0) {
                vgpu_log("reclaimed %" PRIu64 " bytes from exited peer processes", reclaimed);
            }
            return false;
        }
    }

    uint64_t delta = (new_bytes > old_bytes) ? (new_bytes - old_bytes) : 0;
    if (delta > 0 && limit > 0) {
        if (quota_would_exceed(g_state->used_bytes, delta, limit)) {
            reclaimed += gc_dead_pids_locked();
        }
        if (quota_would_exceed(g_state->used_bytes, delta, limit)) {
            g_state->oom_count++;
            uint64_t used = g_state->used_bytes;
            state_unlock();
            if (reclaimed > 0) {
                vgpu_log("reclaimed %" PRIu64 " bytes from exited peer processes", reclaimed);
            }
            vgpu_log("OOM denied (reserve owner kind=%u): new=%" PRIu64 " old=%" PRIu64 " used=%" PRIu64 " limit=%" PRIu64,
                     (unsigned)kind, new_bytes, old_bytes, used, limit);
            return false;
        }
    }

    if (delta > 0) {
        g_state->used_bytes = vgpu_add_sat(g_state->used_bytes, delta);
        if (g_state->used_bytes > g_state->peak_bytes) {
            g_state->peak_bytes = g_state->used_bytes;
        }
        if (reserved_out != NULL) {
            *reserved_out = delta;
        }
    }

    state_unlock();
    if (reclaimed > 0) {
        vgpu_log("reclaimed %" PRIu64 " bytes from exited peer processes", reclaimed);
    }
    return true;
}

void vgpu_commit_owner_replacement(uint64_t key, uint64_t owner, uint64_t new_bytes, uint64_t pre_reserved, uint8_t kind) {
    if (!g_enabled || key == 0 || owner == 0 || g_state == NULL) {
        return;
    }
    pid_t me = getpid();
    if (!state_lock()) {
        return;
    }
    /* Return pre_reserved first, then replace all owner entries with new_bytes */
    if (pre_reserved > 0) {
        g_state->used_bytes = (g_state->used_bytes >= pre_reserved) ? (g_state->used_bytes - pre_reserved) : 0;
    }
    for (uint32_t i = 0; i < VGPU_MAX_ALLOCS; ) {
        vgpu_alloc_entry_t *e = &g_state->entries[i];
        if (e->state == VGPU_SLOT_OCCUPIED && e->pid == me && e->kind == kind && e->owner == owner) {
            g_state->used_bytes = (g_state->used_bytes >= e->size) ? (g_state->used_bytes - e->size) : 0;
            if (g_state->occupied_slots > 0) {
                g_state->occupied_slots--;
            }
            erase_slot_locked(i);
            continue;
        }
        i++;
    }
    if (new_bytes > 0) {
        if (g_state->occupied_slots >= VGPU_MAX_ALLOCS - 1U) {
            (void)gc_dead_pids_locked();
        }
        if (g_state->occupied_slots < VGPU_MAX_ALLOCS - 1U) {
            uint32_t idx = alloc_bucket(key, kind);
            for (uint32_t probe = 0; probe < VGPU_MAX_ALLOCS; probe++) {
                uint32_t pos = (idx + probe) & VGPU_ALLOC_MASK;
                vgpu_alloc_entry_t *dst = &g_state->entries[pos];
                if (dst->state == VGPU_SLOT_OCCUPIED && dst->pid == me &&
                    dst->kind == kind && dst->key == key) {
                    g_state->used_bytes = (g_state->used_bytes >= dst->size)
                        ? (g_state->used_bytes - dst->size) : 0;
                    dst->owner = owner;
                    dst->size = new_bytes;
                    g_state->used_bytes = vgpu_add_sat(g_state->used_bytes, new_bytes);
                    if (g_state->used_bytes > g_state->peak_bytes) {
                        g_state->peak_bytes = g_state->used_bytes;
                    }
                    break;
                }
                if (dst->state == VGPU_SLOT_EMPTY) {
                    dst->key = key;
                    dst->owner = owner;
                    dst->size = new_bytes;
                    dst->pid = me;
                    dst->state = VGPU_SLOT_OCCUPIED;
                    dst->kind = kind;
                    g_state->occupied_slots++;
                    g_state->used_bytes = vgpu_add_sat(g_state->used_bytes, new_bytes);
                    if (g_state->used_bytes > g_state->peak_bytes) {
                        g_state->peak_bytes = g_state->used_bytes;
                    }
                    break;
                }
            }
        }
    }
    state_unlock();
}

/*
 * Atomically checks quota against the delta of replacing ALL existing entries
 * for (pid, kind, owner) with a single entry (key, owner, new_bytes, kind).
 * Used for immutable OpenGL texture storage so an over-quota call never wipes
 * out live VRAM accounting before failing.
 */
bool vgpu_replace_owner_allocation(uint64_t key, uint64_t owner, uint64_t new_bytes, uint8_t kind) {
    if (!g_enabled || key == 0 || owner == 0 || g_state == NULL) {
        return true;
    }
    uint64_t limit = vgpu_effective_memory_limit(0);
    pid_t me = getpid();

    if (!state_lock()) {
        return false;
    }
    uint64_t reclaimed = 0;
    if (g_state->occupied_slots >= (VGPU_MAX_ALLOCS * 8U) / 10U) {
        reclaimed = gc_dead_pids_locked();
    }

    uint64_t old_bytes = 0;
    uint32_t old_count = 0;
    for (uint32_t i = 0; i < VGPU_MAX_ALLOCS; i++) {
        vgpu_alloc_entry_t *e = &g_state->entries[i];
        if (e->state == VGPU_SLOT_OCCUPIED && e->pid == me && e->kind == kind && e->owner == owner) {
            old_bytes = vgpu_add_sat(old_bytes, e->size);
            old_count++;
        }
    }

    if (new_bytes > 0 && old_count == 0 && g_state->occupied_slots >= VGPU_MAX_ALLOCS - 1U) {
        reclaimed += gc_dead_pids_locked();
        if (g_state->occupied_slots >= VGPU_MAX_ALLOCS - 1U) {
            g_state->oom_count++;
            state_unlock();
            if (reclaimed > 0) {
                vgpu_log("reclaimed %" PRIu64 " bytes from exited peer processes", reclaimed);
            }
            return false;
        }
    }

    if (new_bytes > old_bytes && limit > 0) {
        uint64_t delta = new_bytes - old_bytes;
        if (quota_would_exceed(g_state->used_bytes, delta, limit)) {
            reclaimed += gc_dead_pids_locked();
        }
        if (quota_would_exceed(g_state->used_bytes, delta, limit)) {
            g_state->oom_count++;
            uint64_t used = g_state->used_bytes;
            state_unlock();
            if (reclaimed > 0) {
                vgpu_log("reclaimed %" PRIu64 " bytes from exited peer processes", reclaimed);
            }
            vgpu_log("OOM denied (replace owner kind=%u): new=%" PRIu64 " old=%" PRIu64 " used=%" PRIu64 " limit=%" PRIu64,
                     (unsigned)kind, new_bytes, old_bytes, used, limit);
            return false;
        }
    }

    /* Quota passed: erase prior entries for owner and insert the replacement */
    if (old_count > 0) {
        uint32_t i = 0;
        while (i < VGPU_MAX_ALLOCS) {
            vgpu_alloc_entry_t *e = &g_state->entries[i];
            if (e->state == VGPU_SLOT_OCCUPIED && e->pid == me && e->kind == kind && e->owner == owner) {
                if (g_state->used_bytes >= e->size) {
                    g_state->used_bytes -= e->size;
                } else {
                    g_state->used_bytes = 0;
                }
                if (g_state->occupied_slots > 0) {
                    g_state->occupied_slots--;
                }
                erase_slot_locked(i);
                continue;
            }
            i++;
        }
    }

    if (new_bytes > 0) {
        uint32_t idx = alloc_bucket(key, kind);
        for (uint32_t probe = 0; probe < VGPU_MAX_ALLOCS; probe++) {
            uint32_t pos = (idx + probe) & VGPU_ALLOC_MASK;
            vgpu_alloc_entry_t *e = &g_state->entries[pos];
            if (e->state == VGPU_SLOT_EMPTY) {
                e->key = key;
                e->owner = owner;
                e->size = new_bytes;
                e->pid = me;
                e->state = VGPU_SLOT_OCCUPIED;
                e->kind = kind;
                g_state->occupied_slots++;
                g_state->used_bytes = vgpu_add_sat(g_state->used_bytes, new_bytes);
                if (g_state->used_bytes > g_state->peak_bytes) {
                    g_state->peak_bytes = g_state->used_bytes;
                }
                break;
            }
        }
    }

    state_unlock();
    if (reclaimed > 0) {
        vgpu_log("reclaimed %" PRIu64 " bytes from exited peer processes", reclaimed);
    }
    return true;
}

/*
 * Unconditionally restores a previously popped allocation when a driver free
 * call returns an error, keeping used_bytes == sum(entries[]) without triggering
 * quota denial or oom_count increments.
 */
void vgpu_restore_allocation(uint64_t key, uint64_t owner, uint64_t bytes, uint8_t kind) {
    if (!g_enabled || key == 0 || bytes == 0 || g_state == NULL) {
        return;
    }
    pid_t me = getpid();
    if (!state_lock()) {
        return;
    }
    if (g_state->occupied_slots >= VGPU_MAX_ALLOCS - 1U) {
        (void)gc_dead_pids_locked();
    }
    uint32_t idx = alloc_bucket(key, kind);
    for (uint32_t probe = 0; probe < VGPU_MAX_ALLOCS; probe++) {
        uint32_t pos = (idx + probe) & VGPU_ALLOC_MASK;
        vgpu_alloc_entry_t *e = &g_state->entries[pos];
        if (e->state == VGPU_SLOT_OCCUPIED && e->key == key && e->kind == kind && e->pid == me) {
            if (g_state->used_bytes >= e->size) {
                g_state->used_bytes -= e->size;
            } else {
                g_state->used_bytes = 0;
            }
            e->size = bytes;
            e->owner = owner;
            g_state->used_bytes = vgpu_add_sat(g_state->used_bytes, bytes);
            break;
        }
        if (e->state == VGPU_SLOT_EMPTY) {
            if (g_state->occupied_slots >= VGPU_MAX_ALLOCS - 1U) {
                break;
            }
            e->key = key;
            e->owner = owner;
            e->size = bytes;
            e->pid = me;
            e->state = VGPU_SLOT_OCCUPIED;
            e->kind = kind;
            g_state->occupied_slots++;
            g_state->used_bytes = vgpu_add_sat(g_state->used_bytes, bytes);
            if (g_state->used_bytes > g_state->peak_bytes) {
                g_state->peak_bytes = g_state->used_bytes;
            }
            break;
        }
    }
    state_unlock();
}

uint64_t vgpu_release_allocation_ex(uint64_t key, uint64_t owner, uint8_t kind, uint64_t *out_owner) {
    if (out_owner != NULL) {
        *out_owner = 0;
    }
    if (!g_enabled || key == 0 || g_state == NULL) {
        return 0;
    }
    pid_t me = getpid();
    if (!state_lock()) {
        return 0;
    }
    uint64_t released = 0;
    uint32_t idx = alloc_bucket(key, kind);
    for (uint32_t probe = 0; probe < VGPU_MAX_ALLOCS; probe++) {
        uint32_t pos = (idx + probe) & VGPU_ALLOC_MASK;
        vgpu_alloc_entry_t *e = &g_state->entries[pos];
        if (e->state == VGPU_SLOT_EMPTY) {
            break;
        }
        if (e->state == VGPU_SLOT_OCCUPIED && e->key == key && e->kind == kind && e->pid == me &&
            (owner == 0 || e->owner == owner)) {
            released = e->size;
            if (out_owner != NULL) {
                *out_owner = e->owner;
            }
            if (g_state->used_bytes >= released) {
                g_state->used_bytes -= released;
            } else {
                g_state->used_bytes = 0;
            }
            if (g_state->occupied_slots > 0) {
                g_state->occupied_slots--;
            }
            erase_slot_locked(pos);
            break;
        }
    }
    state_unlock();
    return released;
}

uint64_t vgpu_release_allocation(uint64_t key, uint64_t owner, uint8_t kind) {
    return vgpu_release_allocation_ex(key, owner, kind, NULL);
}

void vgpu_release_by_owner(uint64_t owner, uint8_t kind) {
    if (!g_enabled || owner == 0 || g_state == NULL) {
        return;
    }
    pid_t me = getpid();
    if (!state_lock()) {
        return;
    }
    uint32_t i = 0;
    while (i < VGPU_MAX_ALLOCS) {
        vgpu_alloc_entry_t *e = &g_state->entries[i];
        if (e->state == VGPU_SLOT_OCCUPIED && e->pid == me && e->kind == kind && e->owner == owner) {
            if (g_state->used_bytes >= e->size) {
                g_state->used_bytes -= e->size;
            } else {
                g_state->used_bytes = 0;
            }
            if (g_state->occupied_slots > 0) {
                g_state->occupied_slots--;
            }
            erase_slot_locked(i);
            continue;
        }
        i++;
    }
    state_unlock();
}

void vgpu_release_by_owners(const uint64_t *owners, size_t count, uint8_t kind) {
    if (!g_enabled || owners == NULL || count == 0 || g_state == NULL) {
        return;
    }
    pid_t me = getpid();
    if (!state_lock()) {
        return;
    }
    uint32_t i = 0;
    while (i < VGPU_MAX_ALLOCS) {
        vgpu_alloc_entry_t *e = &g_state->entries[i];
        if (e->state == VGPU_SLOT_OCCUPIED && e->pid == me && e->kind == kind) {
            bool match = false;
            for (size_t k = 0; k < count; k++) {
                if (e->owner == owners[k]) {
                    match = true;
                    break;
                }
            }
            if (match) {
                if (g_state->used_bytes >= e->size) {
                    g_state->used_bytes -= e->size;
                } else {
                    g_state->used_bytes = 0;
                }
                if (g_state->occupied_slots > 0) {
                    g_state->occupied_slots--;
                }
                erase_slot_locked(i);
                continue;
            }
        }
        i++;
    }
    state_unlock();
}

void vgpu_release_key_prefix(uint64_t key_prefix, uint64_t key_mask, uint8_t kind) {
    if (!g_enabled || g_state == NULL) {
        return;
    }
    pid_t me = getpid();
    if (!state_lock()) {
        return;
    }
    uint32_t i = 0;
    while (i < VGPU_MAX_ALLOCS) {
        vgpu_alloc_entry_t *e = &g_state->entries[i];
        if (e->state == VGPU_SLOT_OCCUPIED && e->pid == me && e->kind == kind &&
            (e->key & key_mask) == key_prefix) {
            if (g_state->used_bytes >= e->size) {
                g_state->used_bytes -= e->size;
            } else {
                g_state->used_bytes = 0;
            }
            if (g_state->occupied_slots > 0) {
                g_state->occupied_slots--;
            }
            erase_slot_locked(i);
            continue;
        }
        i++;
    }
    state_unlock();
}

uint64_t vgpu_current_used_bytes(void) {
    if (!g_enabled || g_state == NULL) {
        return 0;
    }
    if (!state_lock()) {
        return 0;
    }
    uint64_t reclaimed = gc_dead_pids_locked();
    uint64_t used = g_state->used_bytes;
    state_unlock();
    if (reclaimed > 0) {
        vgpu_log("reclaimed %" PRIu64 " bytes from exited peer processes", reclaimed);
    }
    return used;
}

bool vgpu_throttle_should_sample(uint64_t work_units, uint64_t work_threshold,
                                 uint64_t submit_threshold, uint64_t interval_ns) {
    if (!g_enabled || g_sm_limit_pct >= 100 || g_state == NULL) {
        return false;
    }
    uint64_t now = vgpu_monotonic_ns();
    bool sample = false;

    if (!state_lock()) {
        return false;
    }
    if (g_state->sm_window_start_ns == 0 ||
        (now >= g_state->sm_window_start_ns &&
         (now - g_state->sm_window_start_ns) >= VGPU_SM_WINDOW_NS * 4ULL)) {
        g_state->sm_window_start_ns = now;
        g_state->sm_busy_ns = 0;
    }
    g_state->sm_submits_since_sync++;
    g_state->sm_pending_work = vgpu_add_sat(g_state->sm_pending_work, work_units);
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

    if (!state_lock()) {
        return;
    }
    g_state->sm_busy_ns = vgpu_add_sat(g_state->sm_busy_ns, measured_busy_ns);
    g_state->sm_last_sync_ns = now;
    if (g_state->sm_busy_ns >= budget_ns) {
        uint64_t busy = g_state->sm_busy_ns;
        sleep_ns = vgpu_mul_sat(busy, 100ULL - g_sm_limit_pct) / g_sm_limit_pct;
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

/*
 * Resolve dlsym(RTLD_NEXT, symbol) from the true caller's perspective rather
 * than libbeta9_vgpu.so's own position in the link map.
 *
 * Uses a tiny (~80-byte) dl_iterate_phdr pass to locate caller vs self, and
 * probes individual DSOs one at a time (bounded to one PATH_MAX buffer, never
 * allocating a large DSO array on the caller's stack):
 *  - Caller before libbeta9_vgpu.so (main / earlier LD_PRELOAD): check only
 *    DSOs strictly between caller and self (matching own PT_LOAD range), then
 *    delegate to real_dlsym(RTLD_NEXT, symbol) for everything after self.
 *  - Caller after libbeta9_vgpu.so (later LD_PRELOAD / DT_NEEDED / dlopen):
 *    call real_dlsym(RTLD_NEXT, symbol) first; if it already lands after
 *    caller (or caller does not itself define symbol), return it directly
 *    without probing unrelated RTLD_LOCAL plugins. Otherwise (caller itself
 *    interposes symbol, or global lookup missed an RTLD_LOCAL dependency),
 *    scan DSOs loaded after caller, falling back to the global symbol (if
 *    outside caller's PT_LOAD range) so dlopen()'d libraries still reach
 *    earlier-loaded libc/system libraries.
 */
typedef struct {
    uintptr_t addr;
    uintptr_t self_addr;
    uintptr_t caller_lo;
    uintptr_t caller_hi;
    uintptr_t self_base;
    size_t caller_index;
    size_t self_index;
    size_t total_count;
    bool caller_found;
    bool self_found;
} rtld_next_locate_t;

static int rtld_next_locate_cb(struct dl_phdr_info *info, size_t size, void *data) {
    (void)size;
    rtld_next_locate_t *loc = (rtld_next_locate_t *)data;
    size_t idx = loc->total_count++;
    uintptr_t lo = UINTPTR_MAX;
    uintptr_t hi = 0;
    bool has_caller = false;
    bool has_self = false;

    for (ElfW(Half) i = 0; i < info->dlpi_phnum; i++) {
        if (info->dlpi_phdr[i].p_type != PT_LOAD) {
            continue;
        }
        uintptr_t seg_start = (uintptr_t)info->dlpi_addr + (uintptr_t)info->dlpi_phdr[i].p_vaddr;
        uintptr_t seg_end = seg_start + (uintptr_t)info->dlpi_phdr[i].p_memsz;
        if (seg_start < lo) lo = seg_start;
        if (seg_end > hi) hi = seg_end;
        if (loc->addr >= seg_start && loc->addr < seg_end) {
            has_caller = true;
        }
        if (loc->self_addr >= seg_start && loc->self_addr < seg_end) {
            has_self = true;
        }
    }

    if (has_caller && !loc->caller_found) {
        loc->caller_found = true;
        loc->caller_index = idx;
        loc->caller_lo = lo;
        loc->caller_hi = hi;
    }
    if (has_self && !loc->self_found) {
        loc->self_found = true;
        loc->self_index = idx;
        loc->self_base = (uintptr_t)info->dlpi_addr;
    }
    return 0;
}

typedef struct {
    size_t cur_index;
    size_t target_index;
    bool found;
    uintptr_t lo;
    uintptr_t hi;
    uintptr_t base;
    char name[4096];
} rtld_next_fetch_t;

static int rtld_next_fetch_cb(struct dl_phdr_info *info, size_t size, void *data) {
    (void)size;
    rtld_next_fetch_t *f = (rtld_next_fetch_t *)data;
    size_t idx = f->cur_index++;
    if (idx != f->target_index) {
        return 0;
    }
    uintptr_t lo = UINTPTR_MAX;
    uintptr_t hi = 0;
    for (ElfW(Half) i = 0; i < info->dlpi_phnum; i++) {
        if (info->dlpi_phdr[i].p_type != PT_LOAD) {
            continue;
        }
        uintptr_t seg_start = (uintptr_t)info->dlpi_addr + (uintptr_t)info->dlpi_phdr[i].p_vaddr;
        uintptr_t seg_end = seg_start + (uintptr_t)info->dlpi_phdr[i].p_memsz;
        if (seg_start < lo) lo = seg_start;
        if (seg_end > hi) hi = seg_end;
    }
    if (info->dlpi_name != NULL && info->dlpi_name[0] != '\0' && lo < hi) {
        size_t len = strlen(info->dlpi_name);
        if (len < sizeof(f->name)) {
            memcpy(f->name, info->dlpi_name, len + 1);
            f->lo = lo;
            f->hi = hi;
            f->base = (uintptr_t)info->dlpi_addr;
            f->found = true;
        }
    }
    return 1;
}

static void *probe_dso_at_index(pfn_dlsym real_dlsym, size_t target_index,
                                const char *symbol, uintptr_t skip_base) {
    rtld_next_fetch_t f;
    f.cur_index = 0;
    f.target_index = target_index;
    f.found = false;
    f.lo = 0;
    f.hi = 0;
    f.base = 0;
    f.name[0] = '\0';
    dl_iterate_phdr(rtld_next_fetch_cb, &f);
    if (!f.found || (skip_base != 0 && f.base == skip_base)) {
        return NULL;
    }
    void *h = dlopen(f.name, RTLD_LAZY | RTLD_NOLOAD);
    if (h == NULL) {
        return NULL;
    }
    void *sym = real_dlsym(h, symbol);
    dlclose(h);
    /* Accept sym ONLY if it actually lives in this DSO's own PT_LOAD range */
    if (sym != NULL && (uintptr_t)sym >= f.lo && (uintptr_t)sym < f.hi) {
        return sym;
    }
    return NULL;
}

/*
 * Probe a single DT_NEEDED entry (index dep_index) of the caller's DSO by
 * reading PT_DYNAMIC/DT_STRTAB from dl_iterate_phdr. This mirrors glibc's
 * l_local_scope fallback when a dlopen()'d interposer chains via RTLD_NEXT
 * to an earlier-loaded dependency (such as libc.so.6), without ever returning
 * an unrelated earlier LD_PRELOAD interposer (preventing A -> B -> A loops).
 */
typedef struct {
    size_t cur_index;
    size_t target_index;
    size_t wanted_dep;
    bool found;
    char soname[512];
} rtld_next_needed_t;

static int rtld_next_needed_cb(struct dl_phdr_info *info, size_t size, void *data) {
    (void)size;
    rtld_next_needed_t *n = (rtld_next_needed_t *)data;
    if (n->cur_index++ != n->target_index) {
        return 0;
    }
    uintptr_t lo = UINTPTR_MAX;
    uintptr_t hi = 0;
    const ElfW(Dyn) *dyn = NULL;
    size_t dyn_count = 0;

    for (ElfW(Half) i = 0; i < info->dlpi_phnum; i++) {
        if (info->dlpi_phdr[i].p_type == PT_LOAD) {
            uintptr_t s = (uintptr_t)info->dlpi_addr + (uintptr_t)info->dlpi_phdr[i].p_vaddr;
            uintptr_t e = s + (uintptr_t)info->dlpi_phdr[i].p_memsz;
            if (s < lo) lo = s;
            if (e > hi) hi = e;
        } else if (info->dlpi_phdr[i].p_type == PT_DYNAMIC) {
            dyn = (const ElfW(Dyn) *)((uintptr_t)info->dlpi_addr + (uintptr_t)info->dlpi_phdr[i].p_vaddr);
            dyn_count = (size_t)info->dlpi_phdr[i].p_memsz / sizeof(ElfW(Dyn));
        }
    }
    if (dyn == NULL || dyn_count == 0 || lo >= hi) {
        return 1;
    }

    uintptr_t strtab_raw = 0;
    uintptr_t strsz = 0;
    for (size_t i = 0; i < dyn_count && dyn[i].d_tag != DT_NULL; i++) {
        if (dyn[i].d_tag == DT_STRTAB) {
            strtab_raw = (uintptr_t)dyn[i].d_un.d_ptr;
        } else if (dyn[i].d_tag == DT_STRSZ) {
            strsz = (uintptr_t)dyn[i].d_un.d_val;
        }
    }
    if (strtab_raw == 0) {
        return 1;
    }
    uintptr_t strtab_addr = (strtab_raw < (uintptr_t)info->dlpi_addr)
        ? ((uintptr_t)info->dlpi_addr + strtab_raw)
        : strtab_raw;
    if (strtab_addr < lo || strtab_addr >= hi) {
        return 1;
    }
    const char *strtab = (const char *)strtab_addr;
    size_t max_str = (strsz > 0 && strtab_addr + strsz <= hi) ? (size_t)strsz : (size_t)(hi - strtab_addr);

    size_t dep_seen = 0;
    for (size_t i = 0; i < dyn_count && dyn[i].d_tag != DT_NULL; i++) {
        if (dyn[i].d_tag != DT_NEEDED) {
            continue;
        }
        if (dep_seen++ == n->wanted_dep) {
            size_t off = (size_t)dyn[i].d_un.d_val;
            if (off < max_str) {
                const char *s = strtab + off;
                size_t avail = max_str - off;
                size_t len = strnlen(s, avail < sizeof(n->soname) - 1 ? avail : sizeof(n->soname) - 1);
                if (len > 0 && (off + len < max_str) && s[len] == '\0') {
                    memcpy(n->soname, s, len + 1);
                    n->found = true;
                }
            }
            break;
        }
    }
    return 1;
}

static void *probe_caller_dt_needed(pfn_dlsym real_dlsym, size_t caller_index,
                                    uintptr_t caller_lo, uintptr_t caller_hi,
                                    const char *symbol, bool skip_self) {
    for (size_t dep = 0; dep < 64; dep++) {
        rtld_next_needed_t n;
        n.cur_index = 0;
        n.target_index = caller_index;
        n.wanted_dep = dep;
        n.found = false;
        n.soname[0] = '\0';
        dl_iterate_phdr(rtld_next_needed_cb, &n);
        if (!n.found) {
            break;
        }
        void *h = dlopen(n.soname, RTLD_LAZY | RTLD_NOLOAD);
        if (h == NULL) {
            continue;
        }
        void *sym = real_dlsym(h, symbol);
        dlclose(h);
        if (sym == NULL) {
            continue;
        }
        if ((uintptr_t)sym >= caller_lo && (uintptr_t)sym < caller_hi) {
            continue;
        }
        if (skip_self && vgpu_is_self_addr(sym)) {
            continue;
        }
        return sym;
    }
    return NULL;
}

static void *resolve_rtld_next_for_caller(pfn_dlsym real_dlsym, void *caller_addr,
                                          const char *symbol, bool *allow_vgpu_hook) {
    *allow_vgpu_hook = false;
    if (caller_addr == NULL || vgpu_is_self_addr(caller_addr)) {
        return real_dlsym(RTLD_NEXT, symbol);
    }

    rtld_next_locate_t loc;
    memset(&loc, 0, sizeof(loc));
    loc.addr = (uintptr_t)caller_addr;
    loc.self_addr = (uintptr_t)(void *)&vgpu_ensure_init;
    dl_iterate_phdr(rtld_next_locate_cb, &loc);

    if (!loc.caller_found || !loc.self_found || loc.caller_index == loc.self_index) {
        return real_dlsym(RTLD_NEXT, symbol);
    }

    bool skip_self_dlsym = (strcmp(symbol, "dlsym") == 0);
    uintptr_t skip_self_base = skip_self_dlsym ? loc.self_base : 0;

    /* Case 1: caller precedes libbeta9_vgpu.so (main binary or earlier LD_PRELOAD) */
    if (loc.caller_index < loc.self_index) {
        for (size_t idx = loc.caller_index + 1; idx < loc.self_index; idx++) {
            void *sym = probe_dso_at_index(real_dlsym, idx, symbol, skip_self_base);
            if (sym != NULL) {
                (void)dlerror();
                return sym;
            }
        }
        /* Clear any dlerror() set by misses in intermediate DSOs before delegating */
        if (loc.caller_index + 1 < loc.self_index) {
            (void)dlerror();
        }
        /*
         * libbeta9_vgpu.so lies strictly after caller in ELF search order, so
         * CUDA/NVML/GL symbols resolved past self must still route through our
         * hooks (preserving LD_PRELOAD chaining and preventing RTLD_NEXT bypass).
         */
        *allow_vgpu_hook = true;
        return real_dlsym(RTLD_NEXT, symbol);
    }

    /* Case 2: caller appears after libbeta9_vgpu.so (later LD_PRELOAD, DT_NEEDED, or dlopen) */
    void *next_sym = real_dlsym(RTLD_NEXT, symbol);
    bool next_in_caller = (next_sym != NULL &&
                           (uintptr_t)next_sym >= loc.caller_lo &&
                           (uintptr_t)next_sym < loc.caller_hi);

    if (next_sym != NULL && !next_in_caller) {
        /*
         * Check where next_sym lives. If caller itself does not define symbol
         * (e.g. a dlopen()'d library calling dlsym(RTLD_NEXT, "cuMemAlloc_v2")
         * or "malloc"), next_sym is exact, we avoid touching unrelated
         * RTLD_LOCAL libraries, and we can safely route CUDA/NVML/GL symbols
         * through our hooks without creating an interposer cycle.
         */
        bool caller_defines = (probe_dso_at_index(real_dlsym, loc.caller_index, symbol, 0) != NULL);
        if (!caller_defines) {
            (void)dlerror();
            *allow_vgpu_hook = true;
            return next_sym;
        }
        rtld_next_locate_t sym_loc;
        memset(&sym_loc, 0, sizeof(sym_loc));
        sym_loc.addr = (uintptr_t)next_sym;
        dl_iterate_phdr(rtld_next_locate_cb, &sym_loc);
        if (sym_loc.caller_found && sym_loc.caller_index > loc.caller_index) {
            (void)dlerror();
            return next_sym;
        }
    }

    /*
     * Either caller itself defines symbol (interposer chaining), or global
     * lookup returned NULL (e.g. RTLD_LOCAL dependency loaded after caller).
     * Scan DSOs loaded after caller first.
     */
    for (size_t idx = loc.caller_index + 1; idx < loc.total_count; idx++) {
        void *sym = probe_dso_at_index(real_dlsym, idx, symbol, skip_self_base);
        if (sym != NULL) {
            (void)dlerror();
            return sym;
        }
    }

    /*
     * Fallback for dlopen()'d interposers loaded after their dependencies
     * (e.g. libc.so.6): search caller's DT_NEEDED scope directly, never
     * falling back to an unrelated earlier LD_PRELOAD interposer.
     */
    void *dep_sym = probe_caller_dt_needed(real_dlsym, loc.caller_index,
                                           loc.caller_lo, loc.caller_hi,
                                           symbol, skip_self_dlsym);
    if (dep_sym != NULL) {
        (void)dlerror();
        return dep_sym;
    }
    return NULL;
}

static bool addr_precedes_self(const void *addr) {
    if (addr == NULL) {
        return false;
    }
    rtld_next_locate_t loc;
    memset(&loc, 0, sizeof(loc));
    loc.addr = (uintptr_t)addr;
    loc.self_addr = (uintptr_t)(void *)&vgpu_ensure_init;
    dl_iterate_phdr(rtld_next_locate_cb, &loc);
    return loc.caller_found && loc.self_found && loc.caller_index < loc.self_index;
}

VGPU_API void *dlsym(void *handle, const char *symbol) {
    init_real_dlsym();
    pfn_dlsym real_dlsym = __atomic_load_n(&g_real_dlsym, __ATOMIC_ACQUIRE);
    if (real_dlsym == NULL) {
        return NULL;
    }
    /* Prevent GCC's nonnull(2) attribute on dlsym from eliding the NULL check */
    const char * volatile sym_ptr = symbol;
    if (sym_ptr == NULL) {
        return NULL;
    }
    if (t_in_dlsym > 0) {
        return real_dlsym(handle, symbol);
    }

    /* Fast prefix check for CUDA, NVML, OpenGL, EGL, GLX */
    bool maybe_cuda_nvml =
        (symbol[0] == 'c' && symbol[1] == 'u') ||
        (symbol[0] == 'n' && symbol[1] == 'v' && symbol[2] == 'm' && symbol[3] == 'l');
    bool maybe_gl =
        (symbol[0] == 'g' && symbol[1] == 'l') ||
        (symbol[0] == 'e' && symbol[1] == 'g' && symbol[2] == 'l');

    if (handle == RTLD_NEXT) {
        t_in_dlsym++;
        bool allow_vgpu_hook = false;
        void *sym = resolve_rtld_next_for_caller(real_dlsym, __builtin_return_address(0), symbol, &allow_vgpu_hook);
        if (sym != NULL && allow_vgpu_hook && (maybe_cuda_nvml || maybe_gl)) {
            vgpu_ensure_init();
            if (g_enabled) {
                void *hook = NULL;
                if (maybe_cuda_nvml) {
                    hook = vgpu_lookup_cuda_nvml_hook(symbol, -1, 0, sym, true);
                } else {
                    hook = vgpu_lookup_gl_hook(symbol, sym);
                }
                if (hook != NULL) {
                    sym = hook;
                }
            }
        }
        t_in_dlsym--;
        return sym;
    }

    if (!maybe_cuda_nvml && !maybe_gl) {
        return real_dlsym(handle, symbol);
    }

    t_in_dlsym++;
    vgpu_ensure_init();

    /*
     * When probing RTLD_DEFAULT or dlopen(NULL, ...) for a symbol that
     * libbeta9_vgpu.so exports, verify an underlying library actually provides
     * it (via RTLD_NEXT) so we never return non-NULL for APIs absent in this
     * process (e.g. GLX in pure Wayland apps or NVML in CPU-only processes).
     */
    void *real_fn = real_dlsym(handle, symbol);
    if (real_fn != NULL && vgpu_is_self_addr(real_fn)) {
        real_fn = real_dlsym(RTLD_NEXT, symbol);
        if (real_fn == NULL) {
            t_in_dlsym--;
            return NULL;
        }
    } else if (real_fn != NULL && addr_precedes_self(real_fn)) {
        /*
         * Another LD_PRELOAD interposer sits ahead of libbeta9_vgpu.so and
         * defines this symbol. Return it untouched (never storing it in
         * g_real_*) so it chains into libbeta9_vgpu.so via dlsym(RTLD_NEXT)
         * without infinite recursion.
         */
        t_in_dlsym--;
        return real_fn;
    }

    void *result = real_fn;
    if (g_enabled && real_fn != NULL) {
        void *hook = NULL;
        if (maybe_cuda_nvml) {
            hook = vgpu_lookup_cuda_nvml_hook(symbol, -1, 0, real_fn, true);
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
