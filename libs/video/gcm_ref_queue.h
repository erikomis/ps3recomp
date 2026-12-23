/* The fence queue: NV406E_SET_REFERENCE values on their way to the guest's
 * control register (cellGcmSys.c has the why of the pacing).
 *
 * One producer, the FIFO walker, pushes each fence value it executes. The
 * consumers pop one value at a time and store it in ctrl->ref: the walker
 * again at the end of a drain, and any guest thread from its own read of the
 * register (cellGcm_ref_on_poll). The consumers serialize among themselves
 * with a lock of their own; producer and consumer share nothing but this
 * ring, on two different host threads.
 *
 * That hand-off has to be ORDERED. As plain stores and loads,
 *
 *     producer:  q[t] = v;  tail = t + 1;
 *     consumer:  if (head != tail) publish(q[head]);
 *
 * nothing ties the slot to the index on a weakly ordered CPU (every ARM64:
 * the Mac, the Android tablet). The producer's two stores may reach the
 * consumer's core in either order, and the consumer may read the slot before
 * it reads the index. Either way the consumer sees the new tail and the OLD
 * slot: the value that was there one lap of the ring ago, or zero on the
 * first lap. It publishes that as the fence and advances head, so the real
 * value is consumed without ever reaching the register. A title that waits
 *
 *     while ((int)(control->ref - want) < 0) sys_timer_usleep(5);
 *
 * then waits for ever: the walker has caught up (get == put), the queue is
 * empty, ref holds a stale value, and nothing will push again because the
 * thread that would is the one waiting. inFAMOUS 2 froze that way in about
 * one New Marais run in five ("ref stuck at 0x0 for 2 s" on the first lap).
 *
 * So the index is published with a release store after the slot is written
 * and read with an acquire load before the slot is read (seq_cst here, which
 * is the same instruction on ARM64 -- stlr / ldar -- and makes the empty test
 * usable in a store-then-check handshake with a sleeper, see gcm_refq_empty).
 * No lock, no barrier on any path that runs more than a few times a frame.
 *
 * Header-only so the walker (cellGcmSys.c) and its unit test
 * (tests/test_gcm_ref_queue.c) share one copy. -DGCM_REFQ_UNORDERED gives the
 * plain accesses of before, for the test's A/B and nothing else. */
#ifndef GCM_REF_QUEUE_H
#define GCM_REF_QUEUE_H

#include <stdint.h>

#ifndef GCM_REFQ_LEN
#define GCM_REFQ_LEN 4096u                 /* a power of two */
#endif

typedef struct gcm_refq {
    uint32_t q[GCM_REFQ_LEN];
    uint32_t head;                         /* next to publish: written by the consumer */
    uint32_t tail;                         /* next free slot:  written by the producer */
} gcm_refq;

#if defined(GCM_REFQ_UNORDERED)
#  define GCM_RQ_LOAD(p)       (*(volatile const uint32_t*)(p))
#  define GCM_RQ_STORE(p, v)   (*(volatile uint32_t*)(p) = (v))
#else
#  define GCM_RQ_LOAD(p)       __atomic_load_n((p), __ATOMIC_SEQ_CST)
#  define GCM_RQ_STORE(p, v)   __atomic_store_n((p), (v), __ATOMIC_SEQ_CST)
#endif

/* Any thread. Seq_cst on both indices, so a sleeper that publishes "I am
 * going to sleep" (seq_cst) and then tests this, against a producer that
 * pushes and then tests "is anyone asleep" (seq_cst), cannot both miss. */
static inline int gcm_refq_empty(const gcm_refq* r)
{
    return GCM_RQ_LOAD(&r->head) == GCM_RQ_LOAD(&r->tail);
}

/* Producer: is there no room for one more? (The consumer only ever makes
 * room, so "not full" stays true until this thread pushes.) */
static inline int gcm_refq_full(const gcm_refq* r)
{
    return (uint32_t)(r->tail - GCM_RQ_LOAD(&r->head)) >= GCM_REFQ_LEN;
}

/* Producer: the slot first, then the index that makes it visible. The caller
 * has made room (gcm_refq_full). */
static inline void gcm_refq_push(gcm_refq* r, uint32_t v)
{
    const uint32_t t = r->tail;            /* ours alone to write */
    r->q[t % GCM_REFQ_LEN] = v;
    GCM_RQ_STORE(&r->tail, t + 1u);
}

/* Consumer (one at a time): the oldest value, without removing it. The index
 * is read before the slot it covers. */
static inline int gcm_refq_peek(const gcm_refq* r, uint32_t* v)
{
    const uint32_t h = r->head;            /* consumers' alone to write */
    if (h == GCM_RQ_LOAD(&r->tail)) return 0;
    *v = r->q[h % GCM_REFQ_LEN];
    return 1;
}

/* Consumer: remove the value gcm_refq_peek returned. */
static inline void gcm_refq_pop(gcm_refq* r)
{
    GCM_RQ_STORE(&r->head, r->head + 1u);
}

#endif /* GCM_REF_QUEUE_H */
