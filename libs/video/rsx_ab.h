/* PS3RECOMP_AB_PERIOD=<seconds>: an A/B inside one run. The switches that
 * ask rsx_ab_on() are on for one period and off for the next, by the
 * monotonic clock, so both halves see the same heat, clocks and scene; the
 * Vulkan backend tags each [RSX FPS] line with ab=1 (on), ab=0 (off) or
 * ab=- (the second straddled a flip). Unset or 0: always on, which leaves
 * every switch as its own variable sets it. A tablet A/B between runs swung
 * by 3-9 fps with the throttle state; this compares like with like. */
#ifndef RSX_AB_H
#define RSX_AB_H
#include <stdlib.h>
#include <time.h>

static inline double rsx_ab_period(void)
{
    static double p = -1.0;
    if (__builtin_expect(p < 0.0, 0)) {
        const char* e = getenv("PS3RECOMP_AB_PERIOD");
        p = e && *e ? atof(e) : 0.0;
        if (p < 0.0) p = 0.0;
    }
    return p;
}

/* 1 = on (or no A/B), 0 = the off half, at monotonic time `t` seconds. */
static inline int rsx_ab_phase_at(double t)
{
    const double p = rsx_ab_period();
    if (p <= 0.0) return 1;
    return ((long long)(t / p) & 1) == 0;
}

/* PS3RECOMP_AB_SCOPE=new: only the switches that ask rsx_ab_new_on() follow
 * the A/B; rsx_ab_on() -- every older switch, including the ones a port turns
 * on by default -- answers 1 in both halves. So a new switch is compared
 * against the shipped defaults, one variable, instead of against "everything
 * off". The [RSX FPS] tags follow the clock either way (rsx_ab_phase_at). */
static inline int rsx_ab_scope_new(void)
{
    static int v = -1;
    if (__builtin_expect(v < 0, 0)) {
        const char* e = getenv("PS3RECOMP_AB_SCOPE");
        v = (e && e[0] == 'n' && e[1] == 'e' && e[2] == 'w') ? 1 : 0;
    }
    return v;
}

static inline int rsx_ab_clock_on(void)
{
    if (rsx_ab_period() <= 0.0) return 1;
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return rsx_ab_phase_at((double)ts.tv_sec + (double)ts.tv_nsec * 1e-9);
}

static inline int rsx_ab_on(void)
{
    if (rsx_ab_period() <= 0.0 || rsx_ab_scope_new()) return 1;
    return rsx_ab_clock_on();
}

/* The switches added after PS3RECOMP_AB_SCOPE: on in the on half whatever the scope. */
static inline int rsx_ab_new_on(void) { return rsx_ab_clock_on(); }
#endif
