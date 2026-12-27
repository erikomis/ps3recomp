/*
 * PS3_COH_LOCKFREE (runtime/spu/spu_coherency.c): plain stores into a line
 * SPUs reserve, made without the line's stripe, racing real GETLLAR/PUTLLC
 * traffic on host threads.
 *
 * One 128-byte line, laid out so every way of losing a write shows up as a
 * wrong number:
 *   [ 0..11] three SPU counters, each bumped only by its own SPU's PUTLLC
 *   [12..15] W   PPU thread 1's sequence  (the PUTLLC's first changed part:
 *                a store landing after the compare fails the PUTLLC)
 *   [16..19] gen0, [24..27] gen1: one value per PUTLLC, in the two halves of
 *                the part, so a commit seen in 8-byte steps shows (torn check)
 *   [20..23] X   PPU thread 2's sequence  (the second changed part: a store
 *                landing after the compare is merged into the commit)
 *   [28..31] Y   SPU D's sequence by 4-byte DMA PUT (second changed part too)
 *   [32..35] W2  PPU thread 1's sequence again, stored after W (a part no
 *                PUTLLC changes)
 * The plain stores go through the path the lifted code's inline stores take
 * (VM_ST_INL: spu_coh_store_reserved / spu_coh_stored_reserved), the SPU
 * commands through spu_wrch, so what runs is the runtime's own code.
 *
 * Asserted:
 *  - no plain store is lost: before writing s+1 a writer finds s still there
 *    (W, X, W2 by the PPU, Y by DMA), and every final value is the last one;
 *  - counters exact: each SPU counter ends at the number of PUTLLCs that
 *    reported success (PUTLLC against PUTLLC stays serialized);
 *  - no torn 16-byte part: a PPU reader loading [16..31] with one 16-byte
 *    atomic load never sees the three gen words differ (lock-free modes; with
 *    PS3_COH_LOCKFREE=0 the old 8-byte commit steps are counted, not failed);
 *  - GETLLAR snapshots are states the line held: never W2 > W (W is stored
 *    first), never the gen words differing;
 *  - a plain store wakes an SPU parked in rdch SPU_RdEventStat on the line
 *    (ping-pong; a lost wake costs the channel wait's 10 ms re-poll, so the
 *    number of rounds over 5 ms is reported and must stay small);
 *  - spu_coh_unregister waits out stripe-less notifiers: transient heap
 *    contexts reserve, unregister and are freed while the PPU stores to their
 *    line (build with -fsanitize=address to make a use-after-free fatal).
 *
 * Negative controls (each must FAIL):
 *   -DSPU_COH_LF_TEST_BROKEN_COMMIT  PUTLLC commits the whole line (lost stores)
 *   -DSPU_COH_LF_TEST_NO_REREAD      GETLLAR skips its re-read (torn snapshots)
 *   -DSPU_COH_LF_TEST_NO_HZWAIT -fsanitize=address
 *                                    unregister does not wait out stripe-less
 *                                    notifiers (use-after-free in "transients")
 *
 * Build (macOS / Linux):
 *   clang -std=gnu17 -O2 -I include -I runtime/spu -I runtime/platform \
 *         -o /tmp/test_coh_lockfree runtime/spu/tests/test_coh_lockfree.c \
 *         runtime/spu/spu_drain.c runtime/spu/spu_lockstep.c \
 *         runtime/spu/spu_coherency.c runtime/spu/spu_workload.c \
 *         runtime/spu/spurs_policy.c runtime/spu/spurs_job.c \
 *         runtime/spu/spu_tsp_weak.c runtime/spu/spu_vm_pagemap.c \
 *         runtime/spu/spurs_policy_blob_weak.c runtime/spu/spu_interp.c \
 *         runtime/platform/win32_compat.c -lpthread -lm
 * Run:  PS3_COH_LOCKFREE=1 /tmp/test_coh_lockfree [putllcs-per-spu] [pingpong-rounds]
 */

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static _Alignas(4096) uint8_t g_guest_mem[1u << 20];
uint8_t* vm_base = g_guest_mem;
uint32_t ppu_vm_size = 0;

#include "../spu_channels.c"

#define LINE     0x00030000u
#define LINE_PP  0x00030400u          /* ping-pong line */
#define LINE_TR  0x00030800u          /* transient-context line */
#define LSA      0x00001000u

#define NSPU 3
static spu_context g_spu[NSPU], g_dma, g_pp;

static unsigned long g_k = 200000;    /* successful PUTLLCs per SPU */
static unsigned long g_rounds = 20000;
static int g_fail;
static _Atomic int g_spus_running;
static _Atomic int g_dma_stop;

#define FAILF(...) do { fprintf(stderr, "FAIL: " __VA_ARGS__); fputc('\n', stderr); g_fail++; } while (0)

static uint64_t now_ns(void)
{
#if defined(__APPLE__)
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);      /* CLOCK_MONOTONIC ticks in whole us here */
#endif
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void wrch(spu_context* ctx, uint32_t channel, uint32_t v) { spu_wrch(ctx, channel, spu_make_preferred_u32(v)); }
static uint32_t rdch(spu_context* ctx, uint32_t channel) { return spu_rdch(ctx, channel)._u32[0]; }
static void spu_atomic(spu_context* ctx, uint32_t lsa, uint32_t ea, uint32_t cmd)
{
    wrch(ctx, MFC_LSA, lsa); wrch(ctx, MFC_EAH, 0); wrch(ctx, MFC_EAL, ea); wrch(ctx, MFC_Cmd, cmd);
}
static void spu_put(spu_context* ctx, uint32_t lsa, uint32_t ea, uint32_t size)
{
    wrch(ctx, MFC_LSA, lsa); wrch(ctx, MFC_EAH, 0); wrch(ctx, MFC_EAL, ea);
    wrch(ctx, MFC_Size, size); wrch(ctx, MFC_TagID, 0); wrch(ctx, MFC_Cmd, MFC_PUT_CMD);
}

/* A PPU 4-byte store as the lifted code makes it (ppu_lifter.py VM_ST_INL). */
static void ppu_store32(uint32_t ea, uint32_t v)
{
    if (spu_coh_is_reserved(ea)) { spu_coh_store_reserved(vm_base + ea, ea, &v, 4); return; }
    gm_store32(vm_base + ea, v);
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    if (spu_coh_is_reserved(ea)) spu_coh_stored_reserved(ea, 4);
}
static uint32_t mem32(uint32_t ea) { return __atomic_load_n((uint32_t*)(vm_base + ea), __ATOMIC_ACQUIRE); }
static uint32_t ls32(spu_context* c, uint32_t off) { uint32_t v; memcpy(&v, &c->ls[LSA + off], 4); return v; }
static void ls32_set(spu_context* c, uint32_t off, uint32_t v) { memcpy(&c->ls[LSA + off], &v, 4); }

/* ---------------------------------------------------------------- stress */
static unsigned long g_ok[NSPU], g_tries[NSPU], g_snap_torn_w[NSPU], g_snap_torn_gen[NSPU];

static void* spu_thread(void* arg)
{
    const int i = (int)(intptr_t)arg;
    spu_context* c = &g_spu[i];
    while (g_ok[i] < g_k) {
        spu_atomic(c, LSA, LINE, MFC_GETLLAR_CMD);
        const uint32_t w = ls32(c, 12), w2 = ls32(c, 32);
        if (w2 > w) g_snap_torn_w[i]++;                       /* W2 is stored after W */
        if (ls32(c, 16) != ls32(c, 24)) g_snap_torn_gen[i]++;
        const uint32_t cnt = ls32(c, (uint32_t)i * 4u) + 1u;
        ls32_set(c, (uint32_t)i * 4u, cnt);
        const uint32_t gen = ((uint32_t)i << 24) | (cnt & 0xFFFFFFu);
        ls32_set(c, 16, gen); ls32_set(c, 24, gen);
        spu_atomic(c, LSA, LINE, MFC_PUTLLC_CMD);
        g_tries[i]++;
        if (c->atomic_stat == 0) g_ok[i]++;
    }
    atomic_fetch_sub(&g_spus_running, 1);
    return NULL;
}

static unsigned long g_w_n, g_x_n, g_y_n, g_w_lost, g_w2_lost, g_x_lost, g_y_lost;

static void* ppu1_thread(void* arg)
{
    (void)arg;
    uint32_t s = 0;
    while (atomic_load(&g_spus_running) > 0) {
        if (mem32(LINE + 12) != s) { if (!g_w_lost++) FAILF("W: wrote %u, found %u", s, mem32(LINE + 12)); }
        if (mem32(LINE + 32) != s) { if (!g_w2_lost++) FAILF("W2: wrote %u, found %u", s, mem32(LINE + 32)); }
        s++;
        ppu_store32(LINE + 12, s);
        __atomic_thread_fence(__ATOMIC_RELEASE);              /* the guest's lwsync */
        ppu_store32(LINE + 32, s);
    }
    g_w_n = s;
    return NULL;
}
static void* ppu2_thread(void* arg)
{
    (void)arg;
    uint32_t s = 0;
    while (atomic_load(&g_spus_running) > 0) {
        if (mem32(LINE + 20) != s) { if (!g_x_lost++) FAILF("X: wrote %u, found %u", s, mem32(LINE + 20)); }
        ppu_store32(LINE + 20, ++s);
    }
    g_x_n = s;
    return NULL;
}
static void* dma_thread(void* arg)
{
    (void)arg;
    uint32_t s = 0;
    while (!atomic_load(&g_dma_stop)) {
        if (mem32(LINE + 28) != s) { if (!g_y_lost++) FAILF("Y: put %u, found %u", s, mem32(LINE + 28)); }
        ++s;
        memcpy(&g_dma.ls[LSA + 28], &s, 4);
        spu_put(&g_dma, LSA + 28, LINE + 28, 4);
    }
    g_y_n = s;
    return NULL;
}
static unsigned long g_rd_n, g_rd_torn;
static void* reader_thread(void* arg)
{
    (void)arg;
    while (atomic_load(&g_spus_running) > 0) {
        unsigned __int128 v = __atomic_load_n((unsigned __int128*)(void*)(vm_base + LINE + 16), __ATOMIC_ACQUIRE);
        uint32_t w[4]; memcpy(w, &v, 16);
        g_rd_n++;
        if (w[0] != w[2]) g_rd_torn++;
    }
    return NULL;
}

static void stress(int mode)
{
    memset(vm_base + LINE, 0, 128);
    for (int i = 0; i < NSPU; i++) { spu_context_init(&g_spu[i], (uint32_t)i); }
    spu_context_init(&g_dma, 7);
    /* Mark the line before the plain-store threads start, as a running game
     * has long done: the first reservation's process barrier is not what this
     * measures. */
    spu_atomic(&g_spu[0], LSA, LINE, MFC_GETLLAR_CMD);
    atomic_store(&g_spus_running, NSPU);
    atomic_store(&g_dma_stop, 0);
    pthread_t ts[NSPU], p1, p2, d, r;
    const uint64_t t0 = now_ns();
    for (int i = 0; i < NSPU; i++) pthread_create(&ts[i], NULL, spu_thread, (void*)(intptr_t)i);
    pthread_create(&p1, NULL, ppu1_thread, NULL);
    pthread_create(&p2, NULL, ppu2_thread, NULL);
    pthread_create(&d, NULL, dma_thread, NULL);
    pthread_create(&r, NULL, reader_thread, NULL);
    for (int i = 0; i < NSPU; i++) pthread_join(ts[i], NULL);
    pthread_join(p1, NULL); pthread_join(p2, NULL); pthread_join(r, NULL);
    atomic_store(&g_dma_stop, 1);
    pthread_join(d, NULL);
    const double secs = (double)(now_ns() - t0) / 1e9;

    unsigned long tries = 0, snap_w = 0, snap_g = 0;
    for (int i = 0; i < NSPU; i++) {
        tries += g_tries[i]; snap_w += g_snap_torn_w[i]; snap_g += g_snap_torn_gen[i];
        const uint32_t c = mem32(LINE + (uint32_t)i * 4u);
        if (c != g_ok[i]) FAILF("SPU %d counter %u, %lu PUTLLCs succeeded", i, c, g_ok[i]);
    }
    if (mem32(LINE + 12) != g_w_n) FAILF("W final %u, last written %lu", mem32(LINE + 12), g_w_n);
    if (mem32(LINE + 32) != g_w_n) FAILF("W2 final %u, last written %lu", mem32(LINE + 32), g_w_n);
    if (mem32(LINE + 20) != g_x_n) FAILF("X final %u, last written %lu", mem32(LINE + 20), g_x_n);
    if (mem32(LINE + 28) != g_y_n) FAILF("Y final %u, last put %lu", mem32(LINE + 28), g_y_n);
    if (g_w_lost || g_w2_lost || g_x_lost || g_y_lost)
        FAILF("lost stores: W %lu, W2 %lu, X %lu, Y(DMA) %lu", g_w_lost, g_w2_lost, g_x_lost, g_y_lost);
    if (snap_w || snap_g) FAILF("torn GETLLAR snapshots: W2>W %lu, gen %lu", snap_w, snap_g);
    if (g_rd_torn) {
        if (mode > 0) FAILF("PPU reader saw a torn 16-byte part %lu times", g_rd_torn);
        else printf("  (mode 0: PPU reader saw the 8-byte commit steps %lu times -- the old behaviour)\n", g_rd_torn);
    }
    printf("stress: %.1f s, PUTLLC ok %lu of %lu (%.1f%% failed), plain stores W %lu X %lu, DMA %lu, "
           "16-byte reads %lu; commits that met a plain store: failed %lu, merge retries %lu\n", secs, g_ok[0] + g_ok[1] + g_ok[2], tries,
           tries ? 100.0 * (double)(tries - g_ok[0] - g_ok[1] - g_ok[2]) / (double)tries : 0.0,
           g_w_n * 2, g_x_n, g_y_n, g_rd_n, g_spu_ll_commit_moved, g_spu_ll_commit_merged);
}

/* ------------------------------------------------------------- ping-pong */
static _Atomic uint32_t g_pp_done;
static void* pp_spu(void* arg)
{
    (void)arg;
    spu_context* c = &g_pp;
    uint32_t acked = 0;
    while (acked < g_rounds) {
        spu_atomic(c, LSA, LINE_PP, MFC_GETLLAR_CMD);
        const uint32_t flag = ls32(c, 0);
        if (flag != acked) {
            ls32_set(c, 64, flag);                         /* ack, in another part */
            spu_atomic(c, LSA, LINE_PP, MFC_PUTLLC_CMD);
            if (c->atomic_stat == 0) acked = flag;
            continue;
        }
        /* Nothing new: sleep until the reservation is lost, as a parked
         * SPURS kernel does. */
        wrch(c, SPU_WrEventMask, SPU_EVENT_LR);
        const uint32_t ev = rdch(c, SPU_RdEventStat);
        wrch(c, SPU_WrEventAck, ev);
        wrch(c, SPU_WrEventMask, 0);
    }
    atomic_store(&g_pp_done, 1);
    return NULL;
}
static void pingpong(void)
{
    memset(vm_base + LINE_PP, 0, 128);
    spu_context_init(&g_pp, 5);
    spu_atomic(&g_pp, LSA, LINE_PP, MFC_GETLLAR_CMD);       /* mark the line */
    atomic_store(&g_pp_done, 0);
    pthread_t t; pthread_create(&t, NULL, pp_spu, NULL);
    uint64_t lat_max = 0, lat_sum = 0; unsigned long over5 = 0, over1 = 0;
    for (uint32_t k = 1; k <= g_rounds; k++) {
        if ((k & 7) == 0) { struct timespec d = { 0, 20000 }; nanosleep(&d, NULL); }  /* let it park */
        const uint64_t a = now_ns();
        ppu_store32(LINE_PP, k);
        while (mem32(LINE_PP + 64) != k) {
            if (now_ns() - a > 3000000000ull) { FAILF("ping-pong round %u: no answer in 3 s", k); goto out; }
            sched_yield();
        }
        const uint64_t l = now_ns() - a;
        lat_sum += l; if (l > lat_max) lat_max = l;
        if (l > 5000000ull) over5++;
        if (l > 1000000ull) over1++;
    }
out:
    pthread_join(t, NULL);
    printf("ping-pong: %lu rounds, avg %.1f us, max %.2f ms, >1 ms %lu, >5 ms %lu, late re-poll wakes %lu\n",
           g_rounds, (double)lat_sum / (double)g_rounds / 1000.0, (double)lat_max / 1e6, over1, over5,
           (unsigned long)__atomic_load_n(&s_chw_late, __ATOMIC_RELAXED));
    /* A lost wake costs the 10 ms re-poll; scheduler noise on a loaded host
     * explains a few, a broken notify makes it most rounds. */
    if (over5 > g_rounds / 200) FAILF("ping-pong: %lu of %lu rounds took over 5 ms (lost wake-ups?)", over5, g_rounds);
}

/* ------------------------------------------------------------ transients */
static _Atomic int g_tr_stop;
static unsigned long g_tr_n;
static void* tr_storer(void* arg)
{
    (void)arg;
    uint32_t s = 0;
    while (!atomic_load(&g_tr_stop)) ppu_store32(LINE_TR + 4 * (s & 31u), s), s++;
    return NULL;
}
static void transients(unsigned long n)
{
    memset(vm_base + LINE_TR, 0, 128);
    { spu_context* m = (spu_context*)malloc(sizeof *m); spu_context_init(m, 6);
      spu_atomic(m, LSA, LINE_TR, MFC_GETLLAR_CMD); spu_coh_unregister(m); free(m); }
    atomic_store(&g_tr_stop, 0);
    pthread_t a, b; pthread_create(&a, NULL, tr_storer, NULL); pthread_create(&b, NULL, tr_storer, NULL);
    for (unsigned long i = 0; i < n; i++) {
        spu_context* c = (spu_context*)malloc(sizeof *c);
        spu_context_init(c, 6);
        spu_atomic(c, LSA, LINE_TR, MFC_GETLLAR_CMD);       /* registers c, reserves the line */
        spu_coh_unregister(c);
        memset(c, 0xA5, sizeof *c);                         /* a notifier still using it would crash or corrupt */
        free(c);
        g_tr_n++;
    }
    atomic_store(&g_tr_stop, 1);
    pthread_join(a, NULL); pthread_join(b, NULL);
    printf("transients: %lu contexts registered, unregistered and freed under plain-store traffic\n", g_tr_n);
}

/* ----------------------------------------------------------------- bench
 * COH_BENCH=<n SPUs>: not a test, a measurement. n SPU threads bump their
 * own byte of one line with GETLLAR/PUTLLC as fast as they can (SPURS kernels
 * on the control line); one PPU thread stores a byte into that line every
 * ~2 us (cellSpursReadyCountStore) and times each store. */
#define LINE_BN  0x00030C00u
static spu_context g_bn[6];
static _Atomic int g_bn_stop;
static void* bn_spu(void* arg)
{
    const int i = (int)(intptr_t)arg;
    spu_context* c = &g_bn[i];
    unsigned long n = 0;
    while (!atomic_load_explicit(&g_bn_stop, memory_order_relaxed)) {
        spu_atomic(c, LSA, LINE_BN, MFC_GETLLAR_CMD);
        c->ls[LSA + 16 + i]++;
        spu_atomic(c, LSA, LINE_BN, MFC_PUTLLC_CMD);
        n += c->atomic_stat == 0;
    }
    return (void*)(uintptr_t)n;
}
static int cmp_u64(const void* a, const void* b)
{
    const uint64_t x = *(const uint64_t*)a, y = *(const uint64_t*)b;
    return x < y ? -1 : x > y;
}
static void bench(int nspu)
{
    enum { M = 200000 };
    static uint64_t lat[M];
    if (nspu < 1) nspu = 1;
    if (nspu > 6) nspu = 6;
    memset(vm_base + LINE_BN, 0, 128);
    for (int i = 0; i < nspu; i++) spu_context_init(&g_bn[i], (uint32_t)(10 + i));
    spu_atomic(&g_bn[0], LSA, LINE_BN, MFC_GETLLAR_CMD);
    atomic_store(&g_bn_stop, 0);
    pthread_t t[6];
    for (int i = 0; i < nspu; i++) pthread_create(&t[i], NULL, bn_spu, (void*)(intptr_t)i);
    const uint64_t t0 = now_ns();
    for (int k = 0; k < M; k++) {
        for (volatile int w = 0; w < 400; w++) {}            /* ~1-2 us of other PPU work */
        const uint8_t v = (uint8_t)k;
        const uint64_t a = now_ns();
        if (spu_coh_is_reserved(LINE_BN + 3)) spu_coh_store_reserved(vm_base + LINE_BN + 3, LINE_BN + 3, &v, 1);
        else gm_store8(vm_base + LINE_BN + 3, v);
        lat[k] = now_ns() - a;
    }
    const double secs = (double)(now_ns() - t0) / 1e9;
    atomic_store(&g_bn_stop, 1);
    unsigned long ok = 0;
    for (int i = 0; i < nspu; i++) { void* r; pthread_join(t[i], &r); ok += (unsigned long)(uintptr_t)r; }
    uint64_t sum = 0; for (int k = 0; k < M; k++) sum += lat[k];
    qsort(lat, M, sizeof lat[0], cmp_u64);
    printf("bench (%d SPUs): PPU byte store to the line: mean %.0f ns, p50 %llu, p99 %llu, p99.9 %llu, max %.2f ms; "
           "store time %.1f%% of the PPU loop; SPU PUTLLC ok %.0f/s\n",
           nspu, (double)sum / M, (unsigned long long)lat[M / 2], (unsigned long long)lat[M * 99 / 100],
           (unsigned long long)lat[M * 999 / 1000], (double)lat[M - 1] / 1e6,
           100.0 * (double)sum / 1e9 / secs, (double)ok / secs);
}

int main(int argc, char** argv)
{
    if (getenv("COH_BENCH")) { bench(atoi(getenv("COH_BENCH"))); return 0; }
    if (argc > 1) g_k = strtoul(argv[1], NULL, 0);
    if (argc > 2) g_rounds = strtoul(argv[2], NULL, 0);
    const int mode = spu_coh_lockfree();
    printf("PS3_COH_LOCKFREE mode %d, %lu PUTLLCs per SPU, %lu ping-pong rounds\n", mode, g_k, g_rounds);
    stress(mode);
    pingpong();
    transients(g_k / 20 > 2000 ? 2000 : g_k / 20 + 1);
    printf("\ntest_coh_lockfree (mode %d): %s\n", mode, g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}

/* The runtime beyond the SPU channel layer, stubbed (as in test_spu_lockline_peer.c). */
void ppu_resv_break_store(uint64_t ea)                 { (void)ea; }
void ps3_ww_report_inline(uint32_t a, uint64_t v, int w) { (void)a; (void)v; (void)w; }
unsigned long long ps3_ms_now(void)                    { return 0; }
uint32_t g_ww_lo = 0xFFFFFFFFu, g_ww_hi = 0;
int      g_resv_store_active = 0;
uint32_t g_barrier_sync_watch = 0;
void (*g_spurs_kernel_hook)(uint32_t) = 0;
uint32_t g_ydkj_spurs_ctx_ea = 0;
uint32_t g_ydkj_real_spurs_ea = 0;
uint32_t g_ydkj_real_taskset_ea = 0;
uint32_t g_ydkj_real_taskid = 0;
void spurs_ef_set_from_spu(uint32_t ea, uint16_t bits) { (void)ea; (void)bits; }
void ydkj_wake_all_event_flags(void)                   { }
void spurs_pm_build_context(spu_context* c, uint32_t a, uint32_t b, uint32_t d) { (void)c; (void)a; (void)b; (void)d; }
uint32_t g_spu_image_src_ea, g_spu_image_ls_start, g_spu_image_span;
void spu_thread_publish_ctx(uint32_t tid, void* ctx) { (void)tid; (void)ctx; }
