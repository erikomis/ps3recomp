/* The RSX thread's doorbell (PS3_GCM_DOORBELL=1).
 *
 * The host loop that plays the RSX -- vblank tick, FIFO drain, present -- has
 * always slept a fixed interval between passes (PS3_FRAMECLOCK_US, 1 ms in the
 * ports that tuned it, 4 ms before): the FIFO had no doorbell, so a put the
 * guest wrote, a flip it asked for or a label an SPU wrote for a parked
 * ACQUIRE waited for the next pass. That is ~1000 wakeups a second with
 * nothing to do, and up to one interval of latency on every one of those
 * events.
 *
 * This is the doorbell: one pending word and one condition variable.
 *
 *   gcm_db_ring(db, why)       any thread: something for the RSX thread to do
 *   gcm_db_wait(db, us)        the RSX thread: sleep until rung, or `us`
 *
 * No lost wake-up: the waiter publishes `sleeping` and then re-reads `pending`
 * with the mutex held; the ringer publishes `pending` and then reads
 * `sleeping`, and signals with the mutex held. Both are seq_cst, so at least
 * one of the two sees the other, and a ringer that saw `sleeping` cannot
 * signal between the waiter's check and its wait. The timeout is the fallback
 * for events nobody rings for (a guest store nothing observes), never the
 * mechanism.
 *
 * Header-only so the walker (cellGcmSys.c) and its unit test
 * (tests/test_gcm_doorbell.c) share one copy. */
#ifndef GCM_DOORBELL_H
#define GCM_DOORBELL_H

#include <stdint.h>

enum {
    GCM_DB_PUT  = 1u << 0,   /* the guest moved the FIFO put                    */
    GCM_DB_FLIP = 1u << 1,   /* the guest asked for a flip                      */
    GCM_DB_SEMA = 1u << 2,   /* the label a parked ACQUIRE waits for was written */
    GCM_DB_PARK = 1u << 3,   /* the self-JUMP the walker is parked on was patched */
    GCM_DB_USER = 1u << 4,   /* a port's own reason (cellGcm_doorbell_ring)     */
    GCM_DB_WHY_N = 5
};

#ifdef _WIN32
#include <windows.h>
typedef struct gcm_doorbell {
    CRITICAL_SECTION   mu;
    CONDITION_VARIABLE cv;
    volatile LONG pending, sleeping, init;
} gcm_doorbell;

static inline void gcm_db_init(gcm_doorbell* db)
{
    if (InterlockedCompareExchange(&db->init, 1, 0) == 0) {
        InitializeCriticalSection(&db->mu);
        InitializeConditionVariable(&db->cv);
        InterlockedExchange(&db->init, 2);
    }
    while (db->init != 2) YieldProcessor();
}

/* Returns the bits that were already pending before this ring. */
static inline unsigned gcm_db_ring(gcm_doorbell* db, unsigned why)
{
    const unsigned old = (unsigned)InterlockedOr(&db->pending, (LONG)why);
    if (InterlockedCompareExchange(&db->sleeping, 1, 1)) {
        EnterCriticalSection(&db->mu);
        WakeConditionVariable(&db->cv);
        LeaveCriticalSection(&db->mu);
    }
    return old;
}

static inline unsigned gcm_db_wait(gcm_doorbell* db, unsigned timeout_us)
{
    unsigned p = (unsigned)InterlockedExchange(&db->pending, 0);
    if (p || !timeout_us) return p;
    ULONGLONG t0 = GetTickCount64();
    const DWORD ms = (timeout_us + 999u) / 1000u;
    EnterCriticalSection(&db->mu);
    InterlockedExchange(&db->sleeping, 1);
    while (!db->pending) {
        const ULONGLONG el = GetTickCount64() - t0;
        if (el >= ms) break;
        SleepConditionVariableCS(&db->cv, &db->mu, (DWORD)(ms - el));
    }
    InterlockedExchange(&db->sleeping, 0);
    LeaveCriticalSection(&db->mu);
    return (unsigned)InterlockedExchange(&db->pending, 0);
}
#else
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <time.h>

typedef struct gcm_doorbell {
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    atomic_uint pending;     /* GCM_DB_* rung and not yet taken by the waiter */
    atomic_int  sleeping;    /* the waiter is in (or about to enter) its wait */
    atomic_int  init;
} gcm_doorbell;

static inline void gcm_db_init(gcm_doorbell* db)
{
    int z = 0;
    if (atomic_compare_exchange_strong(&db->init, &z, 1)) {
        pthread_mutex_init(&db->mu, NULL);
#if defined(__APPLE__)
        pthread_cond_init(&db->cv, NULL);        /* waits are relative (_np) */
#else
        pthread_condattr_t a;
        pthread_condattr_init(&a);
        pthread_condattr_setclock(&a, CLOCK_MONOTONIC);
        pthread_cond_init(&db->cv, &a);
        pthread_condattr_destroy(&a);
#endif
        atomic_store(&db->init, 2);
    }
    while (atomic_load(&db->init) != 2) sched_yield();
}

/* Returns the bits that were already pending before this ring. */
static inline unsigned gcm_db_ring(gcm_doorbell* db, unsigned why)
{
    const unsigned old = atomic_fetch_or(&db->pending, why);
    if (atomic_load(&db->sleeping)) {
        pthread_mutex_lock(&db->mu);
        pthread_cond_signal(&db->cv);
        pthread_mutex_unlock(&db->mu);
    }
    return old;
}

/* Sleep until rung or until timeout_us has passed; returns the reasons rung
 * (0 = the timeout). Returns at once when something is already pending. One
 * waiter at a time (the RSX thread). */
static inline unsigned gcm_db_wait(gcm_doorbell* db, unsigned timeout_us)
{
    unsigned p = atomic_exchange(&db->pending, 0);
    if (p || !timeout_us) return p;
#if defined(__APPLE__)
    struct timespec t0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
#else
    struct timespec dl;
    clock_gettime(CLOCK_MONOTONIC, &dl);
    dl.tv_sec  += timeout_us / 1000000u;
    dl.tv_nsec += (long)(timeout_us % 1000000u) * 1000L;
    if (dl.tv_nsec >= 1000000000L) { dl.tv_nsec -= 1000000000L; dl.tv_sec++; }
#endif
    pthread_mutex_lock(&db->mu);
    atomic_store(&db->sleeping, 1);
    while (!atomic_load(&db->pending)) {
#if defined(__APPLE__)
        /* A spurious return re-enters with what is left of the timeout. */
        struct timespec now, rel;
        clock_gettime(CLOCK_MONOTONIC, &now);
        const int64_t el = (int64_t)(now.tv_sec - t0.tv_sec) * 1000000000ll + (now.tv_nsec - t0.tv_nsec);
        const int64_t left = (int64_t)timeout_us * 1000ll - el;
        if (left <= 0) break;
        rel.tv_sec = (time_t)(left / 1000000000ll); rel.tv_nsec = (long)(left % 1000000000ll);
        if (pthread_cond_timedwait_relative_np(&db->cv, &db->mu, &rel) == ETIMEDOUT) break;
#else
        if (pthread_cond_timedwait(&db->cv, &db->mu, &dl) == ETIMEDOUT) break;
#endif
    }
    atomic_store(&db->sleeping, 0);
    pthread_mutex_unlock(&db->mu);
    return atomic_exchange(&db->pending, 0);
}
#endif /* _WIN32 */

#endif /* GCM_DOORBELL_H */
