/*
 * test_rsx_wtrack.c - PS3RECOMP_ENG_WTRACK (libs/video/rsx_wtrack.h)
 *
 * A 4 GB arena like the guest's, spans of it hashed and reused through the
 * same protocol the vertex cache uses, while writer threads write random
 * bytes into it. After every round the writers stop (the game's own sync:
 * the RSX reads what was written before the put pointer moved), and every
 * span that the tracker says is unchanged is hashed for real: it must match.
 * Also: pins (a "kernel write" region) and vm__mprotect_pages through the
 * hook, and fault/backoff counters. The pins and protection changes run
 * while the writers write, and some are smaller than a block (a host page
 * inside a 64 KB block with PS3RECOMP_ENG_WTRACK_SHIFT=16): a block left
 * read-only but disowned would kill the test with SIGSEGV/SIGBUS. At the end
 * the read-only count must match the table.
 *
 *   cc -O2 -Iinclude -Iruntime -I. libs/video/tests/test_rsx_wtrack.c -lpthread -o /tmp/t && /tmp/t
 *   PS3RECOMP_ENG_WTRACK_SHIFT=16 /tmp/t
 *   TEST_BASE_OFF=16384 PS3RECOMP_ENG_WTRACK_SHIFT=16 /tmp/t   (arena not 64 KB aligned)
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <sys/mman.h>

uint8_t* vm_base;
uint32_t ppu_vm_size = 0xE0000000u;   /* the game's arena (main.cpp), not the whole window */
uint32_t ppu_hle_inject_base = 0x20000000u;

#include "runtime/memory/vm.h"   /* vm__mprotect_pages through the hook */
#include "../rsx_wtrack.h"

#define ARENA_USED   (64u << 20)          /* writable part */
#define NSPANS       4096u
#define ROUNDS       400

typedef struct { uint32_t off, len; uint64_t content; uint32_t wt; int seen, persistent; } span_t;
static span_t sp[NSPANS];

static uint64_t hash(const uint8_t* p, uint32_t n)
{
    uint64_t h = 1469598103934665603ull;
    for (uint32_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ull; }
    return h ^ n;
}

static volatile int stop_all;
static uint32_t hot_lo, hot_hi;           /* writers' target window this round */
/* a barrier (macOS has no pthread_barrier_t) */
typedef struct { pthread_mutex_t m; pthread_cond_t c; int n, k, gen; } bar_t;
static bar_t bar = { PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, 0, 0, 0 };
static void bar_wait(bar_t* b)
{
    pthread_mutex_lock(&b->m);
    const int gen = b->gen;
    if (++b->k == b->n) { b->k = 0; b->gen++; pthread_cond_broadcast(&b->c); }
    else while (gen == b->gen) pthread_cond_wait(&b->c, &b->m);
    pthread_mutex_unlock(&b->m);
}

static uint64_t rng(uint64_t* s) { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; return *s; }

static void* writer(void* arg)
{
    uint64_t s = 0x9E3779B97F4A7C15ull ^ (uintptr_t)arg;
    for (;;) {
        bar_wait(&bar);      /* round start */
        if (stop_all) break;
        const int n = (int)(rng(&s) % 64);
        for (int k = 0; k < n; k++) {
            uint32_t off = hot_lo + (uint32_t)(rng(&s) % (hot_hi - hot_lo));
            vm_base[0x10000u + off] = (uint8_t)rng(&s);
        }
        bar_wait(&bar);      /* round end */
    }
    return NULL;
}

/* The vertex-cache protocol, as in eng_vc_probe. Returns 1 if reused. */
static int probe(span_t* e, uint64_t* out, uint64_t* checked_bad)
{
    const uint8_t* lo = vm_base + 0x10000u + e->off; const uint8_t* hi = lo + e->len;
    const uint32_t m = wt_stamp(lo, hi);
    if (m && e->wt && e->seen && m <= e->wt) {
        const uint64_t real = hash(lo, e->len);
        if (real != e->content) (*checked_bad)++;
        *out = e->content;
        return 1;
    }
    const uint32_t g_now = s_wt.G;
    const uint64_t c = hash(lo, e->len);
    e->wt = (m && e->seen && c == e->content) ? g_now : 0;
    if (!m && e->persistent && e->seen && c == e->content) wt_protect(lo, hi);
    if (e->seen && c == e->content) e->persistent = 1; else e->persistent = 0;
    e->content = c; e->seen = 1;
    *out = c;
    return 0;
}

int main(void)
{
    /* the arena: 4 GB reserved, the first 64 MB + 64 KB writable */
    uint8_t* raw = mmap(NULL, 0x200000000ull, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (raw == MAP_FAILED) { perror("mmap"); return 1; }
    vm_base = (uint8_t*)(((uintptr_t)raw + 0xFFFFFFFFull) & ~0xFFFFFFFFull);
    { const char* o = getenv("TEST_BASE_OFF"); if (o) vm_base += strtoul(o, NULL, 0); }
    if (mprotect(vm_base, 0x10000u + ARENA_USED, PROT_READ | PROT_WRITE)) { perror("mprotect"); return 1; }
    setenv("PS3RECOMP_ENG_WTRACK", "1", 1);
    if (wt_init() != 1) { fprintf(stderr, "init failed\n"); return 1; }

    uint64_t s = 12345;
    for (uint32_t i = 0; i < NSPANS; i++) {
        sp[i].len = 64u + (uint32_t)(rng(&s) % 8192u);
        sp[i].off = (uint32_t)(rng(&s) % (ARENA_USED - sp[i].len));
        for (uint32_t k = 0; k < sp[i].len; k += 7) vm_base[0x10000u + sp[i].off + k] = (uint8_t)rng(&s);
    }
    enum { NW = 6 };
    pthread_t th[NW];
    bar.n = NW + 1;
    for (int i = 0; i < NW; i++) pthread_create(&th[i], NULL, writer, (void*)(uintptr_t)(i + 1));

    uint64_t bad = 0, reused = 0, probes = 0;
    for (int r = 0; r < ROUNDS; r++) {
        /* writers hit a moving window, sometimes the whole arena */
        uint32_t w = (r % 10 == 0) ? ARENA_USED : (1u << 20);
        hot_lo = (r % 10 == 0) ? 0 : (uint32_t)(rng(&s) % (ARENA_USED - w));
        hot_hi = hot_lo + w;
        bar_wait(&bar);       /* writers go */
        /* the RSX thread probes concurrently: results while writes race are
         * not checked (as on the PS3, unsynchronised reads see either) */
        for (uint32_t i = 0; i < NSPANS / 4; i++) { uint64_t c, dummy = 0; span_t tmp = sp[(i * 7u + (uint32_t)r) % NSPANS]; probe(&tmp, &c, &dummy); }
        /* a kernel write: pin a region, write it as the kernel would (plain memset here) */
        if (r % 7 == 3) {
            uint32_t off = (uint32_t)(rng(&s) % (ARENA_USED - 65536u));
            wt_pin(vm_base + 0x10000u + off, 65536u);
            memset(vm_base + 0x10000u + off, r & 0xFF, 65536u);
        }
        /* someone else changes protection (vm_commit of a range) */
        if (r % 13 == 5) {
            uint32_t off = (uint32_t)(rng(&s) % (ARENA_USED - 65536u)) & ~0xFFFFu;
            if (vm__mprotect_pages(0x10000u + off, 65536u, PROT_READ | PROT_WRITE)) { perror("hook mprotect"); return 1; }
            vm_base[0x10000u + off + 5] ^= 1;
        }
        /* a commit of one host page somewhere inside a block */
        if (r % 3 == 1) {
            const uint32_t hp = (uint32_t)sysconf(_SC_PAGESIZE);
            uint32_t off = (uint32_t)(rng(&s) % (ARENA_USED - 65536u)) & ~(hp - 1u);
            if (vm__mprotect_pages(0x10000u + off, hp, PROT_READ | PROT_WRITE)) { perror("hook mprotect (page)"); return 1; }
        }
        /* a pin smaller than a block, at an odd address */
        if (r % 5 == 2) {
            uint32_t off = (uint32_t)(rng(&s) % (ARENA_USED - 8192u)) | 1u;
            wt_pin(vm_base + 0x10000u + off, 3000u);
            memset(vm_base + 0x10000u + off, 0x5A, 3000u);
        }
        bar_wait(&bar);       /* writers stopped */
        /* quiesced: every reuse must be right */
        /* half of them a round (a draw not seen every frame), so an entry can
         * miss the frame its page was written and see it made read-only again */
        for (uint32_t i = 0; i < NSPANS; i++) {
            if (((i * 2654435761u) ^ ((uint32_t)r * 40503u)) & 0x100u) continue;
            uint64_t c; reused += (uint64_t)probe(&sp[i], &c, &bad); probes++;
        }
        wt_frame((uint32_t)r + 1);
    }
    stop_all = 1;
    bar_wait(&bar);
    for (int i = 0; i < NW; i++) pthread_join(th[i], NULL);
    long long table = 0;
    for (uint64_t q = 0; q < (s_wt.size >> s_wt.shift); q++) table += (s_wt.state[q] & ~WT_OWNED) != 0;
    printf("read-only blocks: counter %lld, table %lld; arena %p + 0x%llx, %u-byte blocks\n",
           (long long)s_wt.n_armed, table, (void*)s_wt.base, (unsigned long long)s_wt.size, 1u << s_wt.shift);
    if (table != (long long)s_wt.n_armed) { printf("FAIL: read-only count\n"); return 1; }
    printf("probes %llu, reused %llu (%.1f%%), WRONG %llu; faults %llu, protect calls %llu pages %llu, pins %llu, dead %d\n",
           (unsigned long long)probes, (unsigned long long)reused, 100.0 * reused / probes, (unsigned long long)bad,
           (unsigned long long)s_wt.n_faults, (unsigned long long)s_wt.n_protect_calls,
           (unsigned long long)s_wt.n_protect_pages, (unsigned long long)s_wt.n_pins, s_wt.dead);
    if (bad) { printf("FAIL\n"); return 1; }
    if (reused < probes / 4) { printf("FAIL: too little reuse\n"); return 1; }
    wt_stats_line(); wt_rates_line((uint32_t)ROUNDS);
    printf("PASS\n");
    return 0;
}
