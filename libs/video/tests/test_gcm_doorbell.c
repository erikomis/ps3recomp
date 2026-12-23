/* The RSX thread's doorbell (libs/video/gcm_doorbell.h): no lost wake-up.
 *
 * clang -std=gnu17 -O2 -I libs/video libs/video/tests/test_gcm_doorbell.c
 *   -pthread -o /tmp/test_gcm_doorbell && /tmp/test_gcm_doorbell
 *
 * A ringer rings N times at random moments -- in the waiter's sleep, between
 * its passes, right as it goes to sleep -- and waits for each ring to be
 * served before the next. The waiter sleeps with a 2 s timeout, so a single
 * lost wake-up shows as a timeout with a ring outstanding (and as a run that
 * takes seconds instead of milliseconds). Also: a ring before the wait makes
 * it return at once, the timeout is honoured, and reasons accumulate. */
#include "../gcm_doorbell.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static gcm_doorbell db;
static atomic_uint served, rung, stop;
static atomic_uint lost;

static uint64_t now_ns(void)
{
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

static void* waiter(void* u)
{
    (void)u;
    while (!atomic_load(&stop)) {
        const unsigned why = gcm_db_wait(&db, 2000000);
        if (why) atomic_fetch_add(&served, 1);
        else if (atomic_load(&rung) != atomic_load(&served) && !atomic_load(&stop))
            atomic_fetch_add(&lost, 1);          /* timed out with a ring outstanding */
        /* a "pass": sometimes long, sometimes nothing */
        if ((rand() & 7) == 0) usleep((useconds_t)(rand() % 200));
    }
    return NULL;
}

int main(void)
{
    gcm_db_init(&db);

    /* already pending: no sleep, and the reasons come back together */
    assert(gcm_db_ring(&db, GCM_DB_PUT) == 0);
    assert(gcm_db_ring(&db, GCM_DB_FLIP) == GCM_DB_PUT);
    uint64_t t0 = now_ns();
    assert(gcm_db_wait(&db, 2000000) == (GCM_DB_PUT | GCM_DB_FLIP));
    assert(now_ns() - t0 < 100000000ull);

    /* nothing pending: the timeout, about as long as asked */
    t0 = now_ns();
    assert(gcm_db_wait(&db, 20000) == 0);
    const uint64_t el = now_ns() - t0;
    assert(el >= 19000000ull && el < 500000000ull);
    assert(gcm_db_wait(&db, 0) == 0);            /* a zero timeout never sleeps */

    /* the race: N rings, each must be served without the 2 s timeout */
    enum { N = 200000 };
    pthread_t th;
    pthread_create(&th, NULL, waiter, NULL);
    uint64_t lat_sum = 0, lat_max = 0;
    t0 = now_ns();
    for (unsigned i = 0; i < N; i++) {
        const int r = rand() & 15;
        if (r == 0) usleep((useconds_t)(rand() % 300));      /* let it fall asleep */
        else if (r < 4) for (volatile int k = rand() % 2000; k > 0; k--) {}
        const uint64_t a = now_ns();
        atomic_fetch_add(&rung, 1);
        gcm_db_ring(&db, (i & 1) ? GCM_DB_PUT : GCM_DB_SEMA);
        while (atomic_load(&served) != i + 1) {
            if (now_ns() - a > 1500000000ull) { atomic_fetch_add(&lost, 1); break; }
            sched_yield();
        }
        if (atomic_load(&lost)) break;
        const uint64_t l = now_ns() - a;
        lat_sum += l; if (l > lat_max) lat_max = l;
    }
    const double secs = (double)(now_ns() - t0) / 1e9;
    atomic_store(&stop, 1);
    gcm_db_ring(&db, GCM_DB_USER);
    pthread_join(th, NULL);
    printf("%u rings in %.2f s, lost %u, ring->served avg %.1f us max %.1f us\n",
           (unsigned)N, secs, atomic_load(&lost), (double)lat_sum / N / 1e3, (double)lat_max / 1e3);
    assert(atomic_load(&lost) == 0);
    puts("test_gcm_doorbell: OK");
    return 0;
}
