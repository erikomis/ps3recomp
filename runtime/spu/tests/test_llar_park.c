/* SPU_LLAR_PARK (runtime/spu/spu_llar_park.h): the bounded sleep of an SPU
 * that polls a lock line with GETLLAR never misses a wake-up.
 *
 * clang -std=gnu17 -O2 -I include -I runtime/spu
 *   -o /tmp/test_llar_park runtime/spu/tests/test_llar_park.c -pthread
 * and the same with -fsanitize=thread (pass a smaller count: ... 200000).
 * -DSPU_LLAR_PARK_TEST_UNLOCKED is the negative control: the park's test is
 * made before its mutex is taken, and the test must then FAIL (a wake lost).
 *
 * The "SPU" issues a GETLLAR (the steps of MFC_GETLLAR_CMD's lock-free path,
 * on the real lock-line and reservation primitives) and then parks with
 * spu_llar_park_wait, the function the runtime calls, but with a 2 s timeout
 * instead of 1 ms. The "writer" does, at a random moment around the park, what
 * each producer does in the runtime, ending in the real spu_ch_wake body:
 *   0  a coherent store to the line (stripe, store, spu_coh_notify_write)
 *   1  an event the SPU has enabled (spu_ev_raise)
 *   2  a signal-notification word
 *   3  a stop request
 * A wake lost in the window between the park's test and its sleep would show
 * as a park that runs into the 2 s timeout: every round must end by "not
 * slept" (the change was seen by the test) or "woken". Also checked: with
 * nothing happening the park returns after its timeout; a raw store that
 * notifies nobody and lands before the park is seen by the byte compare. */
#include "../spu_coherency.c"
#include "../spu_llar_park.h"
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static _Alignas(4096) uint8_t g_guest_mem[1u << 16];
uint8_t* vm_base = g_guest_mem;
/* The body of spu_ch_wake in spu_channels.c. */
void spu_ch_wake(spu_context* ctx)
{
    if (!ctx) return;
    WakeAllConditionVariable((CONDITION_VARIABLE*)&ctx->ch_wait_cv);
}

enum { EA = 0x4000 };
static spu_context g_spu;
static atomic_uint g_go, g_done;
static int g_result;

static uint64_t now_ns(void)
{
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}
static uint64_t line_load(int i)  { return __atomic_load_n((uint64_t*)(vm_base + EA) + i, __ATOMIC_RELAXED); }
static void line_store(int i, uint64_t v) { __atomic_store_n((uint64_t*)(vm_base + EA) + i, v, __ATOMIC_RELAXED); }

/* MFC_GETLLAR_CMD, lock-free path. */
static void getllar(spu_context* c)
{
    uint64_t ls[16];
    SPU_RESV_DROP(c);
    spu_coh_reserve(c, EA);
    for (;;) {
        const uint32_t q = spu_lockline_read_begin(EA);
        for (int i = 0; i < 16; i++) ls[i] = line_load(i);
        if (!spu_lockline_read_valid(EA, q)) continue;
        memcpy(c->resv_line, ls, 128);
        SPU_RESV_SET(c, EA, 1);
        if (spu_lockline_read_valid(EA, q) || !SPU_RESV_VALID(c)) break;
    }
}

static void produce(int kind, uint64_t v)
{
    switch (kind) {
    case 0: { const uint64_t m = spu_lockline_mask_ea(EA);          /* vm_store_coh_locked / PUTLLC */
              spu_lockline_lock_mask(m);
              line_store(0, v);
              spu_coh_notify_write(EA);                             /* break, raise LR, spu_ch_wake */
              spu_lockline_unlock_mask(m); break; }
    case 1: spu_ev_raise(&g_spu, 0x1u); spu_ch_wake(&g_spu); break;
    case 2: spu_channel_write(&g_spu.ch_sig_notify[0], (uint32_t)v); spu_ch_wake(&g_spu); break;
    default: __atomic_store_n(&g_spu.stop_request, 1u, __ATOMIC_RELEASE); spu_ch_wake(&g_spu); break;
    }
}

static void* spu(void* u)
{
    const unsigned n = *(const unsigned*)u;
    for (unsigned r = 1; r <= n; r++) {
        /* at rest: clean state, reserve, then tell the writer to go */
        while (atomic_load_explicit(&g_go, memory_order_acquire) != r) { }
        const int pr = spu_llar_park_wait(&g_spu, EA, 2000);
        g_result = pr;
        atomic_store_explicit(&g_done, r, memory_order_release);
    }
    return NULL;
}

int main(int argc, char** argv)
{
    unsigned n = argc > 1 ? (unsigned)strtoul(argv[1], NULL, 10) : 2000000u;
    unsigned long res[3] = {0, 0, 0}, by_kind[4][3]; memset(by_kind, 0, sizeof by_kind);
    uint64_t worst = 0;
    g_spu.event_mask = 0x1u;                /* the tag event; LR (0x400) is raised but not enabled: the */
                                            /* reservation word is what the park reads for a line write */
    /* single-threaded checks first */
    getllar(&g_spu);
    { const uint64_t t0 = now_ns(); const int pr = spu_llar_park_wait(&g_spu, EA, 20);
      const uint64_t dt = now_ns() - t0;
      if (pr != 1 || dt < 15000000ull || dt > 500000000ull) { printf("FAIL timeout: pr=%d %.1f ms\n", pr, dt / 1e6); return 1; } }
    line_store(3, 77);                      /* a raw store: no stripe, no notify */
    if (spu_llar_park_wait(&g_spu, EA, 2000) != 0) { printf("FAIL: raw store before the park not seen\n"); return 1; }
    line_store(3, 0);

    pthread_t th; pthread_create(&th, NULL, spu, &n);
    unsigned seed = 2463534242u;
    for (unsigned r = 1; r <= n; r++) {
        /* both at rest: reset what the producers set, reserve afresh */
        spu_ev_ack(&g_spu, 0xFFFFFFFFu);
        __atomic_store_n(&g_spu.stop_request, 0u, __ATOMIC_RELEASE);
        spu_channel_clear(&g_spu.ch_sig_notify[0]);
        getllar(&g_spu);                    /* done here: the SPU thread is waiting for go */
        seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
        const int kind = (int)(seed & 3u);
        const unsigned spin = (seed >> 8) & 1023u;     /* 0..~2 us around the park's test */
        const uint64_t t0 = now_ns();
        atomic_store_explicit(&g_go, r, memory_order_release);
        for (volatile unsigned i = 0; i < spin; i++) { }
        produce(kind, r);
        while (atomic_load_explicit(&g_done, memory_order_acquire) != r) { }
        const uint64_t dt = now_ns() - t0;
        if (dt > worst) worst = dt;
        res[g_result]++; by_kind[kind][g_result]++;
        if (g_result == 1 || dt > 1000000000ull) {
            printf("FAIL: round %u kind %d: park result %d after %.1f ms -- a lost wake-up\n", r, kind, g_result, dt / 1e6);
            return 1;
        }
    }
    pthread_join(th, NULL);
    printf("ok: %u rounds; not slept %lu, woken %lu, timed out %lu; worst round %.2f ms\n",
           n, res[0], res[2], res[1], worst / 1e6);
    for (int k = 0; k < 4; k++)
        printf("  kind %d: not slept %lu, woken %lu\n", k, by_kind[k][0], by_kind[k][2]);
    if (!res[0] || !res[2]) { printf("FAIL: the race window was not exercised on both sides\n"); return 1; }
    return 0;
}
