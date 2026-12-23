/* PS3_CV_SKIP_IDLE_SIGNAL (runtime/platform/win32_compat.h): a Win32-style
 * condition variable whose wake skips pthread_cond_signal/broadcast when no
 * thread waits loses no wake-up.
 *
 *   clang -std=gnu17 -O2 -DPS3_CV_SKIP_IDLE_SIGNAL -I include -I runtime/platform \
 *     -o /tmp/test_cv_waiters runtime/platform/tests/test_cv_waiters.c \
 *     runtime/platform/win32_compat.c -lpthread
 * (and without the define, and with -fsanitize=thread). Usage: [rounds=2000000]
 *
 * 1. Ping-pong: two threads hand a token back and forth through one CV and an
 *    SRW lock with INFINITE waits, each wake landing at a random distance from
 *    the peer's predicate test. A lost wake is a hang; a watchdog turns it
 *    into a failure.
 * 2. Queue: 3 producers (WakeConditionVariable, one per item) and 4 consumers
 *    (INFINITE waits, critical section) move N items; every item must arrive.
 * 3. Broadcast: WakeAllConditionVariable releases 6 waiters at once, repeatedly.
 * -DTEST_NEVER_SIGNAL is the negative control (must FAIL).
 * Also reported: how many wakes found no waiter (the signals the define skips). */
#include <pthread.h>
#ifdef TEST_NEVER_SIGNAL   /* negative control: wakes that never signal must make the test FAIL */
#  define pthread_cond_signal(c)    0
#  define pthread_cond_broadcast(c) 0
#endif
#include "win32_compat.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static unsigned long g_progress;
#define PROGRESS() __atomic_add_fetch(&g_progress, 1, __ATOMIC_RELAXED)
static void* watchdog(void* a)
{
    (void)a; unsigned long last = ~0ul; int still = 0;
    for (;;) { sleep(1);
        const unsigned long now = __atomic_load_n(&g_progress, __ATOMIC_RELAXED);
        if (now == last) { if (++still >= 10) { printf("FAIL: no progress for 10 s (wake lost) at %lu\n", last); fflush(stdout); _exit(1); } }
        else { still = 0; last = now; } }
    return NULL;
}
static unsigned long g_idle_wakes, g_wakes;
static void note(CONDITION_VARIABLE* c)     /* approximate: read without the mutex, statistics only */
{
#if defined(__has_feature) && __has_feature(thread_sanitizer)
  (void)c; return;
#endif
  ps3_condvar* cv = ps3_cv(c); __atomic_add_fetch(&g_wakes, 1, __ATOMIC_RELAXED);
  if (!__atomic_load_n(&cv->waiters, __ATOMIC_RELAXED)) __atomic_add_fetch(&g_idle_wakes, 1, __ATOMIC_RELAXED); }

/* 1 */
static SRWLOCK pp_l = SRWLOCK_INIT; static CONDITION_VARIABLE pp_cv = CONDITION_VARIABLE_INIT;
static int pp_turn; static long pp_rounds;
static void* pp(void* arg)
{
    const int me = (int)(intptr_t)arg; unsigned seed = 77u + (unsigned)me;
    for (long i = 0; i < pp_rounds; i++) {
        AcquireSRWLockExclusive(&pp_l);
        while (pp_turn != me) SleepConditionVariableSRW(&pp_cv, &pp_l, INFINITE, 0);
        pp_turn = !me;
        ReleaseSRWLockExclusive(&pp_l);
        seed = seed * 1103515245u + 12345u;
        for (unsigned k = (seed >> 16) % 64; k; k--) YieldProcessor();
        note(&pp_cv); WakeAllConditionVariable(&pp_cv);
        PROGRESS();
    }
    return NULL;
}
/* 2 */
static CRITICAL_SECTION q_cs; static CONDITION_VARIABLE q_cv = CONDITION_VARIABLE_INIT;
static long q_items, q_taken, q_total; static int q_done;
static void* prod(void* arg)
{
    const long n = (long)(intptr_t)arg;
    for (long i = 0; i < n; i++) {
        EnterCriticalSection(&q_cs); q_items++; LeaveCriticalSection(&q_cs);
        note(&q_cv); WakeConditionVariable(&q_cv);
        if ((i & 7) == 0) YieldProcessor();
    }
    return NULL;
}
static void* cons(void* arg)
{
    (void)arg;
    for (;;) {
        EnterCriticalSection(&q_cs);
        while (!q_items && !q_done) SleepConditionVariableCS(&q_cv, &q_cs, INFINITE);
        if (!q_items && q_done) { LeaveCriticalSection(&q_cs); return NULL; }
        q_items--; q_taken++;
        LeaveCriticalSection(&q_cs);
        PROGRESS();
    }
}
/* 3 */
static SRWLOCK b_l = SRWLOCK_INIT; static CONDITION_VARIABLE b_cv = CONDITION_VARIABLE_INIT;
static long b_epoch, b_seen[6], b_rounds;
static void* bw(void* arg)
{
    const int me = (int)(intptr_t)arg;
    for (long e = 1; e <= b_rounds; e++) {
        AcquireSRWLockShared(&b_l);
        while (b_epoch < e) SleepConditionVariableSRW(&b_cv, &b_l, (e & 15) ? INFINITE : 50, CONDITION_VARIABLE_LOCKMODE_SHARED);
        ReleaseSRWLockShared(&b_l);
        __atomic_store_n(&b_seen[me], e, __ATOMIC_RELAXED);
    }
    return NULL;
}
int main(int argc, char** argv)
{
    const long rounds = argc > 1 ? atol(argv[1]) : 2000000;
    pthread_t wd; pthread_create(&wd, NULL, watchdog, NULL);
    pthread_t t[8];
    pp_rounds = rounds;
    for (int i = 0; i < 2; i++) pthread_create(&t[i], NULL, pp, (void*)(intptr_t)i);
    for (int i = 0; i < 2; i++) pthread_join(t[i], NULL);
    printf("ping-pong: %ld hand-offs each way, none lost\n", rounds);

    InitializeCriticalSection(&q_cs); q_total = 3 * rounds;
    for (int i = 0; i < 4; i++) pthread_create(&t[i], NULL, cons, NULL);
    for (int i = 4; i < 7; i++) pthread_create(&t[i], NULL, prod, (void*)(intptr_t)rounds);
    for (int i = 4; i < 7; i++) pthread_join(t[i], NULL);
    for (;;) { EnterCriticalSection(&q_cs); long left = q_items; LeaveCriticalSection(&q_cs); if (!left) break; usleep(100); }
    EnterCriticalSection(&q_cs); q_done = 1; LeaveCriticalSection(&q_cs); WakeAllConditionVariable(&q_cv);
    for (int i = 0; i < 4; i++) pthread_join(t[i], NULL);
    printf("queue: %ld of %ld items taken\n", q_taken, q_total);

    b_rounds = rounds / 100 ? rounds / 100 : 1;
    for (int i = 0; i < 6; i++) pthread_create(&t[i], NULL, bw, (void*)(intptr_t)i);
    for (long e = 1; e <= b_rounds; e++) {
        AcquireSRWLockExclusive(&b_l); b_epoch = e; ReleaseSRWLockExclusive(&b_l);
        note(&b_cv); WakeAllConditionVariable(&b_cv);
        for (int i = 0; i < 6; i++) while (__atomic_load_n(&b_seen[i], __ATOMIC_RELAXED) < e) YieldProcessor();
        PROGRESS();
    }
    for (int i = 0; i < 6; i++) pthread_join(t[i], NULL);
    printf("broadcast: %ld epochs seen by 6 waiters\n", b_rounds);
    const int ok = q_taken == q_total;
#ifdef PS3_CV_SKIP_IDLE_SIGNAL
    const char* mode = "skip idle signals";
#else
    const char* mode = "always signal";
#endif
    printf("%s: wakes %lu, with no waiter (approx.) %lu\n%s\n", mode, g_wakes, g_idle_wakes, ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
