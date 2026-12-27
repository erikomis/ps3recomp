/*
 * ps3recomp - guest write tracking for the RSX thread's content hashes
 * (PS3RECOMP_ENG_WTRACK, default off).
 *
 * Every draw the RSX thread hashes the guest bytes behind its vertex spans
 * (and index runs, and textures) to learn whether its cached, decoded copy is
 * still good: ~39 MB a frame in New Marais, nearly all of it static geometry
 * that never changes, read from DRAM again every frame. This module lets a
 * cache entry skip that hash when nothing can have written the bytes since it
 * last hashed them: the host pages under a span that has stayed the same in
 * two frames are made read-only, and a write to one (from any thread: PPU
 * code, SPU DMA, HLE, the RSX thread itself) faults once, is let through, and
 * marks the page written. Exact: an entry reuses its content hash only if
 * every page under it has been read-only, unwritten, since before the hash
 * was taken.
 *
 * Per block (a host page, or 2^PS3RECOMP_ENG_WTRACK_SHIFT bytes) one word:
 * bit 31 "owned" (this module made the block read-only at some point and the
 * fault handler must take its write faults), low 31 bits the stamp it was
 * made read-only at, 0 once written since. The stamp is a counter of protect
 * operations, which only the RSX thread runs.
 *
 *   protect (RSX thread, under s_wt.lock): state = OWNED|G; mprotect(R)
 *   handler (any thread):                  mprotect(RW); state = OWNED|0
 *   hash:   m = max stamp of the pages (0 if any is written); hash the bytes;
 *           entry.wt = m ? G : 0
 *   reuse:  m = max stamp; m != 0 && m <= entry.wt
 *
 * The handler's last act is the state store, so either the RSX thread sees
 * the page written, or its protect came after the store (and then the store
 * that faulted re-runs against a page that is read-only again, or landed
 * before the mprotect, before any hash that follows). A page written and made
 * read-only again later carries a newer stamp than any hash taken before, so
 * those entries rehash.
 *
 * What cannot fault: the kernel. A read() into a read-only page fails with
 * EFAULT instead. Every kernel write into guest memory (file reads, recv,
 * /dev/urandom: every caller of vm_wtrack_pin, runtime/memory/vm_wtrack_hooks.h) goes
 * through ps3_wtrack_pin first, which makes the blocks writable and keeps them
 * that way for 256 frames, under the same lock as protect. Other protection
 * changes in the arena (vm__mprotect_pages: vm_commit, vm_protect; the Win32
 * shim's VirtualAlloc commit / VirtualFree decommit / VirtualProtect) go
 * through ps3_vm_mprotect_hook, also under the lock.
 *
 * Unprotecting is always "writable first, then the state": a block stops
 * being read-only before its state says so, so a write racing a pin or a
 * vm_commit faults (and is taken) or lands, never meets a read-only block the
 * handler would disown. A pin, or a read-write vm__mprotect_pages, keeps the
 * block owned (stamp 0) so a fault that was already on its way is still
 * taken; a change to anything else drops ownership. With blocks larger than a
 * host page, a block the change covers only in part is made writable whole.
 *
 * A page written often is not made read-only again soon: after a fault it
 * waits 2^faults frames (capped at 256), so a page that streams or is skinned
 * every frame costs one fault every ~8 s and is otherwise hashed as before.
 * At most WT_BUDGET protect calls a frame, so entering a new area does not
 * stall a frame on mprotect, and at most PS3RECOMP_ENG_WTRACK_MAX blocks
 * (default 8192) read-only at once: every read-only run is a kernel mapping
 * of its own, and the process has a limit on those (vm.max_map_count).
 *
 * PS3RECOMP_ENG_WTRACK=1: on. =2: verify -- hash anyway, and log
 * "[wtrack] MISSED" if a span whose pages say unwritten hashed differently
 * (an untracked writer: the reason =1 would be wrong). In the "off" half of
 * an in-run A/B (PS3RECOMP_AB_PERIOD) the engine passes WT_ARM_ONLY: blocks
 * are protected and vouched for as in the on half, but no hash is skipped.
 */
#ifndef PS3RECOMP_RSX_WTRACK_H
#define PS3RECOMP_RSX_WTRACK_H

#define WT_ARM_ONLY 3                   /* engine mode: protect and vouch, never reuse */

#if !defined(_WIN32)
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

/* The hooks (not runtime/memory/vm.h itself: its vm_protect collides with
 * Mach's in the engine's translation unit). */
#include "../../runtime/memory/vm_wtrack_hooks.h"
#ifdef __cplusplus
extern "C" {
#endif
extern uint8_t* vm_base;
extern uint32_t ppu_vm_size;            /* the arena's size; 0: the whole 4 GB window */
#ifdef __cplusplus
}
#endif

#define WT_OWNED   0x80000000u
#define WT_BUDGET  256u                 /* protect calls a frame */
#define WT_MAX_PAGES_SPAN 2048u         /* longer spans are not tracked */

typedef struct {
    uint8_t*  base;                     /* tracked arena: [base, base + size), block aligned */
    uint64_t  size;
    uint32_t  shift;                    /* log2 block */
    uint32_t* state;                    /* per block: WT_OWNED | stamp */
    uint32_t* fault_frame;              /* per block: frame of the last write fault or pin */
    uint8_t*  faults;                   /* per block: write faults, saturating */
    uint32_t  G;                        /* protect counter (RSX thread) */
    volatile uint32_t frame;
    uint32_t  budget;
    uint32_t  max_armed;                /* blocks read-only at once */
    int       mode;                     /* 0 off, 1 on, 2 verify */
    int       dead;                     /* an mprotect failed: protect nothing more */
    pthread_mutex_t lock;
    struct sigaction prev_segv, prev_bus;
    /* counters */
    uint64_t  n_faults;                 /* atomic */
    int64_t   n_armed;                  /* atomic: blocks read-only now */
    uint64_t  n_protect_calls, n_protect_pages, n_pins;
    uint64_t  n_reuse, n_reuse_bytes, n_hash, n_hash_bytes, n_missed;
    uint64_t  n_unarmed, n_capped;      /* blocks a pin / protection change made writable; protects refused at the cap */
} wt_state_t;
static wt_state_t s_wt = { .lock = PTHREAD_MUTEX_INITIALIZER };

static inline uint64_t wt_page_of(const uint8_t* p) { return (uint64_t)(p - s_wt.base) >> s_wt.shift; }
static inline uint8_t* wt_block(uint64_t q) { return s_wt.base + (q << s_wt.shift); }

static void wt_chain(const struct sigaction* prev, int sig, siginfo_t* si, void* uc)
{
    if ((prev->sa_flags & SA_SIGINFO) && prev->sa_sigaction) { prev->sa_sigaction(sig, si, uc); return; }
    if (prev->sa_handler && prev->sa_handler != SIG_DFL && prev->sa_handler != SIG_IGN) { prev->sa_handler(sig); return; }
    struct sigaction dfl; memset(&dfl, 0, sizeof dfl); dfl.sa_handler = SIG_DFL; sigemptyset(&dfl.sa_mask);
    sigaction(sig, &dfl, NULL);         /* return: the access re-runs and dies as it would have */
}

static void wt_fault(int sig, siginfo_t* si, void* uc)
{
    const uint8_t* a = si ? (const uint8_t*)si->si_addr : NULL;
    uint32_t* st = __atomic_load_n(&s_wt.state, __ATOMIC_ACQUIRE);
    if (st && a >= s_wt.base && a < s_wt.base + s_wt.size) {
        const uint64_t p = wt_page_of(a);
        if (__atomic_load_n(&st[p], __ATOMIC_ACQUIRE) & WT_OWNED) {
            const int e = errno;
            mprotect(wt_block(p), (size_t)1 << s_wt.shift, PROT_READ | PROT_WRITE);
            s_wt.fault_frame[p] = s_wt.frame;
            if (s_wt.faults[p] < 255u) s_wt.faults[p]++;
            const uint32_t old = __atomic_exchange_n(&st[p], WT_OWNED, __ATOMIC_ACQ_REL);
            if (old & ~WT_OWNED) __atomic_fetch_sub(&s_wt.n_armed, 1, __ATOMIC_RELAXED);
            __atomic_fetch_add(&s_wt.n_faults, 1, __ATOMIC_RELAXED);
            errno = e;
            return;
        }
    }
    wt_chain(sig == SIGBUS ? &s_wt.prev_bus : &s_wt.prev_segv, sig, si, uc);
}

/* Make every read-only block that meets [p, p+n) writable, whole, then mark
 * the blocks written (owned, if keep_owned and they were) and keep them
 * unprotected for 256 frames. Lock held. */
static void wt_unarm_locked(const uint8_t* p, size_t n, int keep_owned)
{
    const uint8_t* lo = p < s_wt.base ? s_wt.base : p;
    const uint8_t* hi = p + n > s_wt.base + s_wt.size ? s_wt.base + s_wt.size : p + n;
    if (lo >= hi) return;
    const uint64_t q0 = wt_page_of(lo), q1 = wt_page_of(hi - 1);
    for (uint64_t q = q0; q <= q1; ) {             /* writable first ... */
        if (!(__atomic_load_n(&s_wt.state[q], __ATOMIC_ACQUIRE) & ~WT_OWNED)) { q++; continue; }
        uint64_t r = q;
        while (r + 1 <= q1 && (__atomic_load_n(&s_wt.state[r + 1], __ATOMIC_ACQUIRE) & ~WT_OWNED)) r++;
        mprotect(wt_block(q), (size_t)(r - q + 1) << s_wt.shift, PROT_READ | PROT_WRITE);
        q = r + 1;
    }
    for (uint64_t q = q0; q <= q1; q++) {          /* ... then the state */
        s_wt.fault_frame[q] = s_wt.frame; s_wt.faults[q] = 255u;
        const uint32_t nv = keep_owned ? (__atomic_load_n(&s_wt.state[q], __ATOMIC_ACQUIRE) & WT_OWNED) : 0u;
        const uint32_t old = __atomic_exchange_n(&s_wt.state[q], nv, __ATOMIC_ACQ_REL);
        if (old & ~WT_OWNED) { __atomic_fetch_sub(&s_wt.n_armed, 1, __ATOMIC_RELAXED); s_wt.n_unarmed++; }
    }
}

/* vm__mprotect_pages (vm_commit, vm_protect) and the Win32 shim: someone else
 * sets the protection of guest pages. */
static int wt_vm_mprotect(void* p, size_t n, int prot)
{
    pthread_mutex_lock(&s_wt.lock);
    const int rw = (prot & (PROT_READ | PROT_WRITE)) == (PROT_READ | PROT_WRITE);
    wt_unarm_locked((const uint8_t*)p, n, rw);
    const int r = mprotect(p, n, prot);
    pthread_mutex_unlock(&s_wt.lock);
    return r;
}

/* A kernel write is about to land in [p, p+n): make it writable. */
static void wt_pin(void* p, size_t n)
{
    if (!n) return;
    const uintptr_t bs = (uintptr_t)1 << s_wt.shift;
    const uint8_t* lo = (const uint8_t*)p;
    const uint8_t* hi = lo + n;
    if (hi <= s_wt.base || lo >= s_wt.base + s_wt.size) return;   /* not guest memory */
    pthread_mutex_lock(&s_wt.lock);
    wt_unarm_locked((const uint8_t*)((uintptr_t)lo & ~(bs - 1u)), (size_t)(hi - lo) + ((uintptr_t)lo & (bs - 1u)), 1);
    s_wt.n_pins++;
    pthread_mutex_unlock(&s_wt.lock);
}

static void* wt_map(size_t bytes)
{
    void* m = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return m == MAP_FAILED ? NULL : m;
}

/* Once, from the RSX thread. Returns the mode (0: off or failed). */
static int wt_init(void)
{
    static int done;
    if (done) return s_wt.mode;
    done = 1;
    const char* e = getenv("PS3RECOMP_ENG_WTRACK");
    const int mode = e ? atoi(e) : 0;
    if (mode <= 0 || !vm_base) return 0;
    const long hp = sysconf(_SC_PAGESIZE);
    uint32_t shift = 12; while (((long)1 << shift) < hp) shift++;
    /* PS3RECOMP_ENG_WTRACK_SHIFT=16: track and protect aligned 64 KB blocks
     * instead of host pages, so an mprotect never splits a contiguous-PTE or
     * large-folio mapping (the inFAMOUS 2 tracker, at 4 KB, made the PPU/SPU
     * threads ~10% slower while it armed pages). Coarser = more false
     * sharing with written data, which the backoff absorbs. 12..21. */
    { const char* g = getenv("PS3RECOMP_ENG_WTRACK_SHIFT");
      const int k = g ? atoi(g) : 0;
      if (k >= 12 && k <= 21 && (uint32_t)k > shift) shift = (uint32_t)k; }
    { const char* g = getenv("PS3RECOMP_ENG_WTRACK_MAX");
      const long k = g ? atol(g) : 0;
      s_wt.max_armed = k > 0 ? (uint32_t)k : 8192u; }
    /* The arena the host mapped (ppu_vm_size; the whole 4 GB window when it
     * is 0), trimmed to whole blocks at block-aligned addresses: what lies
     * past it is not guest memory, and a block that straddled a 64 KB line
     * would split the mappings SHIFT is there to keep whole. */
    const uint64_t bs = (uint64_t)1 << shift;
    const uint64_t arena = ppu_vm_size ? (uint64_t)ppu_vm_size : 0x100000000ull;
    const uintptr_t b0 = ((uintptr_t)vm_base + (uintptr_t)(bs - 1u)) & ~(uintptr_t)(bs - 1u);
    const uintptr_t b1 = ((uintptr_t)vm_base + (uintptr_t)arena) & ~(uintptr_t)(bs - 1u);
    if (((uintptr_t)vm_base & (uintptr_t)(hp - 1)) || b1 <= b0) {
        fprintf(stderr, "[wtrack] guest arena %p not page aligned: off\n", (void*)vm_base); return 0;
    }
    s_wt.base = (uint8_t*)b0; s_wt.size = (uint64_t)(b1 - b0); s_wt.shift = shift;
    const uint64_t pages = s_wt.size >> shift;
    s_wt.fault_frame = (uint32_t*)wt_map(pages * 4u);
    s_wt.faults = (uint8_t*)wt_map(pages);
    uint32_t* st = (uint32_t*)wt_map(pages * 4u);
    if (!s_wt.fault_frame || !s_wt.faults || !st) { fprintf(stderr, "[wtrack] no memory for the page tables: off\n"); return 0; }
    struct sigaction sa; memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = wt_fault; sa.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_NODEFER; sigemptyset(&sa.sa_mask);
    if (sigaction(SIGSEGV, &sa, &s_wt.prev_segv) != 0 || sigaction(SIGBUS, &sa, &s_wt.prev_bus) != 0) {
        fprintf(stderr, "[wtrack] sigaction failed: off\n"); return 0;
    }
    s_wt.mode = mode > 2 ? 1 : mode;
    __atomic_store_n(&s_wt.state, st, __ATOMIC_RELEASE);
    __atomic_store_n(&ps3_vm_mprotect_hook, wt_vm_mprotect, __ATOMIC_RELEASE);
    __atomic_store_n(&ps3_wtrack_pin_hook, wt_pin, __ATOMIC_RELEASE);
    fprintf(stderr, "[wtrack] guest write tracking on (mode %d, %u-byte blocks, host page %ld)\n", s_wt.mode, 1u << shift, hp);
    fprintf(stderr, "[wtrack] arena %p + 0x%llx tracked, at most %u blocks read-only, hooks at %p %p\n",
            (void*)s_wt.base, (unsigned long long)s_wt.size, s_wt.max_armed,
            (void*)&ps3_vm_mprotect_hook, (void*)&ps3_wtrack_pin_hook);
    return s_wt.mode;
}

/* End of a frame (RSX thread). */
static inline void wt_frame(uint32_t frame) { s_wt.frame = frame; s_wt.budget = WT_BUDGET; }

static inline int wt_range(const uint8_t* lo, const uint8_t* hi, uint64_t* q0, uint64_t* q1)
{
    if (lo < s_wt.base || hi > s_wt.base + s_wt.size || lo >= hi) return 0;
    *q0 = wt_page_of(lo); *q1 = wt_page_of(hi - 1);
    return *q1 - *q0 < WT_MAX_PAGES_SPAN;
}

/* Newest stamp over the pages of [lo, hi); 0 if any of them may have been
 * written since it was made read-only (or never was). The acquire loads keep
 * a hash that follows from reading the bytes before this. */
static inline uint32_t wt_stamp(const uint8_t* lo, const uint8_t* hi)
{
    uint64_t q, q1;
    if (!wt_range(lo, hi, &q, &q1)) return 0;
    uint32_t m = 0;
    for (; q <= q1; q++) {
        const uint32_t s = __atomic_load_n(&s_wt.state[q], __ATOMIC_ACQUIRE) & ~WT_OWNED;
        if (!s) return 0;
        if (s > m) m = s;
    }
    return m;
}

static inline int wt_backoff(uint64_t q, uint32_t fr)
{
    const uint32_t f = s_wt.faults[q];
    return f && fr - s_wt.fault_frame[q] < (1u << (f > 8u ? 8u : f));
}

/* Make the pages of [lo, hi) read-only where they are not yet, unless one was
 * written recently. Before the hash that is to go with them. 1: all pages
 * now read-only. */
static int wt_protect(const uint8_t* lo, const uint8_t* hi)
{
    uint64_t q0, q1;
    if (s_wt.dead || !wt_range(lo, hi, &q0, &q1)) return 0;
    const uint32_t fr = s_wt.frame;
    uint64_t need = 0;
    for (uint64_t q = q0; q <= q1; q++) {
        if (__atomic_load_n(&s_wt.state[q], __ATOMIC_ACQUIRE) & ~WT_OWNED) continue;
        if (wt_backoff(q, fr)) return 0;
        need++;
    }
    if (!need) return 1;
    if (!s_wt.budget) return 0;
    if (__atomic_load_n(&s_wt.n_armed, __ATOMIC_RELAXED) + (int64_t)need > (int64_t)s_wt.max_armed) {
        if (!s_wt.n_capped++) fprintf(stderr, "[wtrack] %u blocks read-only: no more until some are written (PS3RECOMP_ENG_WTRACK_MAX)\n", s_wt.max_armed);
        return 0;
    }
    s_wt.budget--;
    pthread_mutex_lock(&s_wt.lock);
    int ok = 1;
    const uint32_t g = ++s_wt.G;
    if (g >= WT_OWNED - 1u) s_wt.dead = 1;
    for (uint64_t q = q0; q <= q1 && ok; ) {
        const uint32_t s = __atomic_load_n(&s_wt.state[q], __ATOMIC_ACQUIRE);
        if ((s & ~WT_OWNED) || wt_backoff(q, fr)) {   /* pinned meanwhile */
            if (!(s & ~WT_OWNED)) ok = 0;
            q++; continue;
        }
        uint64_t r = q;                 /* a run of pages to protect */
        while (r + 1 <= q1 && !(__atomic_load_n(&s_wt.state[r + 1], __ATOMIC_ACQUIRE) & ~WT_OWNED) && !wt_backoff(r + 1, fr))
            r++;
        for (uint64_t k = q; k <= r; k++) __atomic_store_n(&s_wt.state[k], WT_OWNED | g, __ATOMIC_RELEASE);
        __atomic_fetch_add(&s_wt.n_armed, (int64_t)(r - q + 1), __ATOMIC_RELAXED);
        if (mprotect(wt_block(q), (size_t)(r - q + 1) << s_wt.shift, PROT_READ) != 0) {
            const int err = errno;
            for (uint64_t k = q; k <= r; k++) __atomic_store_n(&s_wt.state[k], WT_OWNED, __ATOMIC_RELEASE);
            __atomic_fetch_sub(&s_wt.n_armed, (int64_t)(r - q + 1), __ATOMIC_RELAXED);
            s_wt.dead = 1; ok = 0;
            fprintf(stderr, "[wtrack] mprotect failed (errno %d): no more pages protected\n", err);
            break;
        }
        s_wt.n_protect_calls++; s_wt.n_protect_pages += r - q + 1;
        q = r + 1;
    }
    pthread_mutex_unlock(&s_wt.lock);
    return ok;
}

static void wt_stats_line(void)
{
    if (!s_wt.mode) return;
    fprintf(stderr, "[wtrack] reused %llu (%.1f MB), hashed %llu (%.1f MB), missed %llu; faults %llu, protect %llu calls / %llu pages, pins %llu\n",
            (unsigned long long)s_wt.n_reuse, s_wt.n_reuse_bytes / 1e6, (unsigned long long)s_wt.n_hash,
            s_wt.n_hash_bytes / 1e6, (unsigned long long)s_wt.n_missed,
            (unsigned long long)__atomic_load_n(&s_wt.n_faults, __ATOMIC_RELAXED),
            (unsigned long long)s_wt.n_protect_calls, (unsigned long long)s_wt.n_protect_pages,
            (unsigned long long)s_wt.n_pins);
    s_wt.n_reuse = s_wt.n_reuse_bytes = s_wt.n_hash = s_wt.n_hash_bytes = 0;
}

/* The rates since the last call, over `frames` frames: faults, protect calls
 * and blocks, pins a frame, and what is read-only now. */
static void wt_rates_line(uint32_t frames)
{
    static uint64_t f0, c0, p0, n0, u0;
    if (!s_wt.mode || !frames) return;
    const uint64_t f = __atomic_load_n(&s_wt.n_faults, __ATOMIC_RELAXED);
    const int64_t armed = __atomic_load_n(&s_wt.n_armed, __ATOMIC_RELAXED);
    fprintf(stderr, "[wtrack] %u frames: %.2f faults a frame, %.2f protect calls / %.2f blocks a frame, %.2f pins a frame, "
                    "%llu blocks unprotected by pins/vm_commit; read-only now %lld blocks (%.1f MB)%s%s\n",
            frames, (double)(f - f0) / frames, (double)(s_wt.n_protect_calls - c0) / frames,
            (double)(s_wt.n_protect_pages - p0) / frames, (double)(s_wt.n_pins - n0) / frames,
            (unsigned long long)(s_wt.n_unarmed - u0), (long long)armed,
            (double)armed * (double)((uint64_t)1 << s_wt.shift) / 1e6,
            s_wt.n_capped ? ", cap reached" : "", s_wt.dead ? ", DEAD (mprotect failed)" : "");
    f0 = f; c0 = s_wt.n_protect_calls; p0 = s_wt.n_protect_pages; n0 = s_wt.n_pins; u0 = s_wt.n_unarmed;
}

#else   /* _WIN32: not tracked (the engine's counters still compile) */
static struct { uint32_t G; uint64_t n_reuse, n_reuse_bytes, n_hash, n_hash_bytes, n_missed; } s_wt;
static inline int wt_init(void) { return 0; }
static inline void wt_frame(uint32_t f) { (void)f; }
static inline uint32_t wt_stamp(const uint8_t* lo, const uint8_t* hi) { (void)lo; (void)hi; return 0; }
static inline int wt_protect(const uint8_t* lo, const uint8_t* hi) { (void)lo; (void)hi; return 0; }
static inline void wt_stats_line(void) {}
static inline void wt_rates_line(uint32_t frames) { (void)frames; }
#endif
#endif
