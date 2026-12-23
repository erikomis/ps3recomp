/* The fence queue (libs/video/gcm_ref_queue.h): a fence the walker executed
 * always reaches the guest's reference register, in order.
 *
 * clang -std=gnu17 -O2 -I libs/video libs/video/tests/test_gcm_ref_queue.c
 *   -pthread -o /tmp/test_gcm_ref_queue && /tmp/test_gcm_ref_queue
 * and the same with -fsanitize=thread (pass a smaller count: ... 2000000).
 *
 * The walker thread pushes the fences 1, 2, 3, ... with the gaps a real walker
 * leaves between two SET_REFERENCE commands. A guest thread plays
 *
 *     while ((int)(control->ref - want) < 0) sys_timer_usleep(5);
 *
 * as cellGcm_ref_on_poll does it: each read of the register publishes the
 * oldest queued fence, under the publishers' lock. The walker publishes too,
 * at the end of a "drain", under the same lock. Fence k sits in slot k - 1,
 * so a published value that is not head + 1 is a slot read before the push
 * that filled it: the fence of one lap ago, or zero on the first lap. One
 * such publication is the bug -- the real fence is popped without ever being
 * written to the register, and the guest's wait for it does not end.
 *
 * Built with -DGCM_REFQ_UNORDERED (the plain stores and loads this queue was
 * made of) the stress part fails on ARM64 within a second, with a line like
 *     stale: published 1038, the fence was 5134
 * which is the freeze: 5134 - 1038 = 4096, one lap of the ring.
 *
 * Also checked, single-threaded: order, empty and full, and the drop of the
 * oldest value when the ring overflows. */
#include "../gcm_ref_queue.h"
#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>

static gcm_refq rq;
static pthread_mutex_t pub_mu = PTHREAD_MUTEX_INITIALIZER;   /* s_ref_pub_lock */
static _Atomic uint32_t ctrl_ref;                            /* control->ref */
static atomic_int stop;
static unsigned long long stale, published;                  /* under pub_mu */
static uint32_t stale_got, stale_want;

/* gcm_ref_publish_one, with the check. */
static void publish_one(void)
{
    uint32_t v;
    pthread_mutex_lock(&pub_mu);
    if (gcm_refq_peek(&rq, &v)) {
        atomic_store_explicit(&ctrl_ref, v, memory_order_relaxed);
        if (v != rq.head + 1u && !stale++) { stale_got = v; stale_want = rq.head + 1u; }
        published++;
        gcm_refq_pop(&rq);
    }
    pthread_mutex_unlock(&pub_mu);
}

static void* guest(void* u)
{
    (void)u;
    while (!atomic_load_explicit(&stop, memory_order_relaxed)) publish_one();
    return NULL;
}

static void single_threaded(void)
{
    static gcm_refq r;
    uint32_t v = 0;
    assert(gcm_refq_empty(&r) && !gcm_refq_full(&r) && !gcm_refq_peek(&r, &v));
    for (uint32_t i = 0; i < 10; i++) gcm_refq_push(&r, 100u + i);
    for (uint32_t i = 0; i < 10; i++) {
        assert(!gcm_refq_empty(&r) && gcm_refq_peek(&r, &v) && v == 100u + i);
        assert(gcm_refq_peek(&r, &v) && v == 100u + i);        /* peek does not remove */
        gcm_refq_pop(&r);
    }
    assert(gcm_refq_empty(&r) && !gcm_refq_peek(&r, &v));
    /* Fill it, across the wrap of the slot index; then one more: the caller
     * drops the oldest (gcm_ref_push_at), and the order of the rest holds. */
    for (uint32_t i = 0; i < GCM_REFQ_LEN; i++) { assert(!gcm_refq_full(&r)); gcm_refq_push(&r, i); }
    assert(gcm_refq_full(&r));
    gcm_refq_pop(&r);
    assert(!gcm_refq_full(&r));
    gcm_refq_push(&r, GCM_REFQ_LEN);
    for (uint32_t i = 1; i <= GCM_REFQ_LEN; i++) { assert(gcm_refq_peek(&r, &v) && v == i); gcm_refq_pop(&r); }
    assert(gcm_refq_empty(&r));
}

int main(int argc, char** argv)
{
    const unsigned long long n = argc > 1 ? strtoull(argv[1], NULL, 10) : 40000000ull;
    single_threaded();

    pthread_t th;
    pthread_create(&th, NULL, guest, NULL);
    unsigned seed = 12345u;
    for (unsigned long long i = 0; i < n; i++) {
        while (gcm_refq_full(&rq)) { }                 /* the stress never overflows */
        gcm_refq_push(&rq, (uint32_t)i + 1u);          /* fence i + 1 into slot i */
        seed = seed * 1664525u + 1013904223u;
        /* The walker between two fences: nothing, a few commands, or the end
         * of the drain, where it publishes one itself. */
        if ((seed >> 28) == 0) publish_one();
        else for (volatile unsigned k = 0; k < ((seed >> 20) & 63u); k++) { }
    }
    /* The guest's wait for the last fence: it ends once the queue is drained. */
    while ((int32_t)(atomic_load_explicit(&ctrl_ref, memory_order_relaxed) - (uint32_t)n) < 0 &&
           !gcm_refq_empty(&rq)) { }
    atomic_store(&stop, 1);
    pthread_join(th, NULL);

    const uint32_t ref = atomic_load(&ctrl_ref);
    if (stale)
        printf("stale: published %u, the fence was %u (%llu of %llu publications)\n",
               stale_got, stale_want, stale, published);
    if (published != n) printf("published %llu of %llu fences\n", published, n);
    if (ref != (uint32_t)n) printf("the register ends at %u, the last fence was %u\n", ref, (uint32_t)n);
    if (stale || published != n || ref != (uint32_t)n) { printf("FAIL\n"); return 1; }
    printf("test_gcm_ref_queue: ok (%llu fences, none stale)\n", n);
    return 0;
}
