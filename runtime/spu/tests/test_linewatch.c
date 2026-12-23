/* Line watch (runtime/spu/spu_coherency.c, ps3_linewatch_wait): a PPU thread's
 * wait for an SPU write to a piece of main memory.
 *
 * clang -std=gnu17 -O2 -I include -I runtime/spu
 *   -o /tmp/test_linewatch runtime/spu/tests/test_linewatch.c -pthread
 *
 * The waiter plays the guest loop the watch is for,
 *     while (mem[ea] != want) wait(ea, timeout);
 * and the writer plays the SPU: store, then notify (spu_coh_notify_write, the
 * PUTLLC/PUTLLUC commit path). With a 2 s timeout a lost wake-up shows as a
 * round that takes seconds; every round must end by a wake. Also: a write to
 * another line does not wake, a timeout is honoured, the kick wakes without
 * marking, and a write that lands between two waits is not lost. */
#include "../spu_coherency.c"
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <unistd.h>

static _Alignas(4096) uint8_t g_guest_mem[1u << 20];
uint8_t* vm_base = g_guest_mem;
void spu_ch_wake(spu_context* ctx) { (void)ctx; }

static uint64_t now_ns(void)
{
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

enum { EA = 0x4040, N = 100000 };
static _Atomic uint32_t g_word;            /* the "guest memory" the loop polls */
static _Atomic unsigned g_seen, g_timeouts;
static _Atomic int g_stop;

static void* waiter(void* u)
{
    (void)u;
    uint32_t want = 1;
    while (!atomic_load(&g_stop)) {
        while (atomic_load(&g_word) != want && !atomic_load(&g_stop))
            if (ps3_linewatch_wait(EA, 16, 2000000) == 0) atomic_fetch_add(&g_timeouts, 1);
        atomic_store(&g_seen, want);
        want++;
    }
    return NULL;
}

static void* kicker(void* u) { (void)u; usleep(20000); ps3_linewatch_kick(); return NULL; }

int main(void)
{
    /* timeout, about as long as asked; nothing written */
    uint64_t t0 = now_ns();
    assert(ps3_linewatch_wait(EA, 16, 20000) == 0);
    uint64_t el = now_ns() - t0;
    assert(el >= 19000000ull && el < 500000000ull);

    /* a write between two waits of the same range is kept */
    spu_coh_notify_write(EA + 4);
    t0 = now_ns();
    assert(ps3_linewatch_wait(EA, 16, 2000000) == 1);
    assert(now_ns() - t0 < 100000000ull);

    /* another line: not ours */
    spu_coh_notify_write(EA + 0x100);
    ps3_linewatch_note(EA - 0x80, 0x40);
    assert(ps3_linewatch_wait(EA, 16, 1000) == 0);
    /* a DMA-style range that covers ours */
    ps3_linewatch_note(EA - 0x1000, 0x2000);
    assert(ps3_linewatch_wait(EA, 16, 1000) == 1);

    /* the kick wakes without marking */
    { pthread_t k; pthread_create(&k, NULL, kicker, NULL);
      t0 = now_ns();
      assert(ps3_linewatch_wait(EA, 16, 2000000) == 0);
      assert(now_ns() - t0 < 1000000000ull);
      pthread_join(k, NULL); }

    /* the race */
    pthread_t th; pthread_create(&th, NULL, waiter, NULL);
    t0 = now_ns();
    uint64_t lat_sum = 0, lat_max = 0;
    for (uint32_t i = 1; i <= N; i++) {
        const int r = rand() & 15;
        if (r == 0) usleep((useconds_t)(rand() % 300));
        else if (r < 4) for (volatile int k = rand() % 2000; k > 0; k--) {}
        const uint64_t a = now_ns();
        atomic_store(&g_word, i);
        spu_coh_notify_write(EA);
        while (atomic_load(&g_seen) != i) {
            if (now_ns() - a > 1500000000ull) { fprintf(stderr, "round %u: lost wake-up\n", i); return 1; }
            sched_yield();
        }
        const uint64_t l = now_ns() - a;
        lat_sum += l; if (l > lat_max) lat_max = l;
    }
    const double secs = (double)(now_ns() - t0) / 1e9;
    atomic_store(&g_stop, 1);
    spu_coh_notify_write(EA);
    pthread_join(th, NULL);
    printf("%u writes in %.2f s, timeouts %u, write->seen avg %.1f us max %.1f us\n",
           (unsigned)N, secs, atomic_load(&g_timeouts), (double)lat_sum / N / 1e3, (double)lat_max / 1e3);
    assert(atomic_load(&g_timeouts) == 0);
    puts("test_linewatch: OK");
    return 0;
}
