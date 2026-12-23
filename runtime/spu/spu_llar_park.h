/*
 * ps3recomp - SPU_LLAR_PARK: the bounded sleep of an SPU that polls a
 * lock line with GETLLAR (spu_channels.c, spu_llar_pause).
 *
 * Its own header so that tests/test_llar_park.c runs this very function
 * against the real notify path.
 */
#ifndef PS3RECOMP_SPU_LLAR_PARK_H
#define PS3RECOMP_SPU_LLAR_PARK_H

#include "spu_context.h"
#include "../memory/guest_mem_atomic.h"

#if !defined(_WIN32)
#include "../platform/win32_compat.h"

extern uint8_t* vm_base;

/* Sleep for at most timeout_ms, or until spu_ch_wake(ctx), if and only if the
 * SPU has nothing to see yet: its reservation on `ea` is still valid, the
 * line still equals the snapshot of its last GETLLAR, no event it has enabled
 * is pending, no mailbox or signal word is waiting, no stop was requested.
 * Returns 0 not slept, 1 slept until the timeout, 2 slept and woken.
 *
 * No wake-up is lost:
 *  - the test runs under the mutex of the SPU's wait condition variable
 *    (win32_compat.h: the object behind the pointer-sized ch_wait_cv slot),
 *    which WakeAllConditionVariable -- spu_ch_wake -- holds while it signals;
 *  - every producer changes what the test reads (breaks the reservation,
 *    raises the event, queues the word, sets stop_request) BEFORE it calls
 *    spu_ch_wake. A wake that takes the mutex after the test finds the SPU
 *    waiting, because the wait releases the mutex atomically; a wake that
 *    took it before the test had made its change before that, and the mutex
 *    hand-over makes the test see it.
 * The test takes no lock and waits for nobody, so a writer that calls
 * spu_ch_wake holding a lock-line stripe waits for one 128-byte compare at
 * most. (That is why this is not ch_wait_lock: spu_ch_wait polls the
 * reservation -- a seqlock read that waits for the stripe's writer -- while
 * holding it, and a wake taking it under a stripe would deadlock.)
 *
 * One wait, no loop: any return, spurious or not, sends the SPU on to read
 * the line again, which is all it was going to do anyway. */
static inline int spu_llar_park_wait(spu_context* ctx, uint32_t ea, unsigned timeout_ms)
{
    int r = 0;
    ps3_condvar* cv = ps3_cv((CONDITION_VARIABLE*)&ctx->ch_wait_cv);
    if (!cv) return 0;
#ifndef SPU_LLAR_PARK_TEST_UNLOCKED   /* tests/test_llar_park.c's negative control: the test outside the mutex */
    pthread_mutex_lock(&cv->m);
#endif
    const uint64_t rw = __atomic_load_n(&ctx->resv_word, __ATOMIC_SEQ_CST);
    const int idle = (rw >> 32) && (uint32_t)rw == ea &&
        !__atomic_load_n(&ctx->stop_request, __ATOMIC_SEQ_CST) &&
        !(spu_ev_get(ctx) & ctx->event_mask) &&
        !ctx->rcv_evt_n && !spu_channel_count(&ctx->ch_in_mbox) &&
        !spu_channel_count(&ctx->ch_sig_notify[0]) && !spu_channel_count(&ctx->ch_sig_notify[1]) &&
        gm_equal(vm_base + ea, ctx->resv_line, 128);
#ifdef SPU_LLAR_PARK_TEST_UNLOCKED
    pthread_mutex_lock(&cv->m);
#endif
    if (idle) {
        struct timespec ts = ps3__deadline_ms(timeout_ms);
#ifdef PS3_CV_HAS_WAITERS
        PS3_CV_WAIT_ENTER(cv);
#endif
        r = pthread_cond_timedwait(&cv->c, &cv->m, &ts) == 0 ? 2 : 1;
#ifdef PS3_CV_HAS_WAITERS
        PS3_CV_WAIT_LEAVE(cv);
#endif
    }
    pthread_mutex_unlock(&cv->m);
    return r;
}
#define SPU_LLAR_PARK_AVAILABLE 1
#else
/* Win32: the native condition variable has no mutex of its own to test
 * under, so the park is not offered; SPU_LLAR_PARK falls back to the yield. */
#define SPU_LLAR_PARK_AVAILABLE 0
#endif

#endif
