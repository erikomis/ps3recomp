/* spu_helpers_v2.h (the always-inlined NEON helpers of SPU_HELPERS_V2) against the helpers they replace, plus the
 * region-side changes that come with them (spr_bad's lane mask, the FCMGT/FCMEQ compares). Every result word must be
 * bit-identical. arm64 only (the v2 forms exist only there). Build and run (Mac or Linux arm64):
 *   cc -O2 -fno-strict-aliasing -fwrapv -frounding-math -ffp-contract=off -I.. -I../../../include \
 *      test_spu_helpers_v2.c -o t && ./t [scale]
 * scale (default 1) multiplies the random counts. Exhaustive parts: frest and frsqest over all 2^32 words, cflts/cfltu
 * and csflt/cuflt over all 2^32 words for six scales, fi over all 2^32 estimates (three Y each), the generate-controls
 * over every (address mod 2^16, immediate), the bit shifts over every count. */
#include "../spu_helpers.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if !defined(SPU_HELPERS_V2_H) || !defined(__aarch64__)
int main(void) { puts("SKIP: needs arm64 NEON"); return 0; }
#else
#ifdef SPU_HELPERS_V2
#error "build the test without SPU_HELPERS_V2 (the spu_* names must be the old helpers)"
#endif

static uint64_t s_rng = 0x9E3779B97F4A7C15ull;
static inline uint32_t rnd32(void) {
    s_rng ^= s_rng << 13; s_rng ^= s_rng >> 7; s_rng ^= s_rng << 17;
    return (uint32_t)(s_rng >> 16) ^ (uint32_t)s_rng;
}
/* a word biased toward the edges: zero/denormal/255 exponents, signs, all-ones, INT_MIN, small integers */
static inline uint32_t edge32(void) {
    const uint32_t r = rnd32(), k = rnd32() & 15;
    switch (k) {
    case 0: return 0; case 1: return 0x80000000u; case 2: return 0xFFFFFFFFu; case 3: return 0x7FFFFFFFu;
    case 4: return r & 0x807FFFFFu;                        /* exponent 0 */
    case 5: return r | 0x7F800000u;                        /* exponent 255 */
    case 6: return (r & 0x80FFFFFFu) | 0x7F000000u;        /* exponent 254/255 */
    case 7: return r & 0xFFu;                              /* small */
    case 8: return 0u - (r & 0xFFu);
    case 9: return (r & 0x807FFFFFu) | 0x00800000u;        /* exponent 1 */
    default: return r;
    }
}

static unsigned long long s_checked, s_bad;
static const char* s_name;
static inline void cmp(const u128 got, const u128 want, const u128* in, int nin) {
    s_checked++;
    if (memcmp(&got, &want, 16) != 0) {
        if (s_bad++ < 12) {
            printf("MISMATCH %s:", s_name);
            for (int k = 0; k < nin; k++) printf(" in%d=%08X%08X%08X%08X", k, in[k]._u32[0], in[k]._u32[1], in[k]._u32[2], in[k]._u32[3]);
            printf(" got=%08X%08X%08X%08X want=%08X%08X%08X%08X\n", got._u32[0], got._u32[1], got._u32[2], got._u32[3],
                   want._u32[0], want._u32[1], want._u32[2], want._u32[3]);
        }
    }
}
static inline u128 mk(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { u128 r; r._u32[0] = a; r._u32[1] = b; r._u32[2] = c; r._u32[3] = d; return r; }
static inline u128 rndv(void) { return mk(rnd32(), rnd32(), rnd32(), rnd32()); }
static inline u128 edgev(void) { return mk(edge32(), edge32(), edge32(), edge32()); }

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static unsigned long long s_c0, s_b0; static double s_t0;
static void begin(const char* n) { s_name = n; s_c0 = s_checked; s_b0 = s_bad; s_t0 = now(); }
static void end(void) { printf("%-10s %14llu cases  %llu mismatches  (%.1f s)\n", s_name, s_checked - s_c0, s_bad - s_b0, now() - s_t0); fflush(stdout); }

/* ---- shufb ---- */
static void t_shufb(unsigned long long n) {
    begin("shufb");
    /* every control byte value at every position, against random a, b: c's byte j = (k + 37 j) mod 256 */
    for (int rep = 0; rep < 4096; rep++)
        for (int k = 0; k < 256; k++) {
            u128 c; for (int j = 0; j < 16; j++) c._u8[j] = (uint8_t)(k + 37 * j);
            const u128 a = rndv(), b = rndv(), in[3] = { a, b, c };
            cmp(spu2_shufb(a, b, c), spu_shufb(a, b, c), in, 3);
            cmp(spu2_shufb(a, b, c), spu_shufb_ref(a, b, c), in, 3);
        }
    for (unsigned long long i = 0; i < n; i++) {
        const u128 a = rndv(), b = rndv(), c = (i & 1) ? rndv() : edgev(), in[3] = { a, b, c };
        cmp(spu2_shufb(a, b, c), spu_shufb(a, b, c), in, 3);
    }
    end();
}

/* ---- generate controls ---- */
static void t_gen(unsigned long long n) {
    begin("cbd..cdx");
    for (uint32_t w = 0; w < 65536; w++)
        for (int i7 = -64; i7 < 64; i7++) {
            const u128 a = mk(w, rnd32(), rnd32(), rnd32()), in[1] = { a };
            cmp(spu2_cbd(a, i7), spu_cbd(a, i7), in, 1);
            cmp(spu2_chd(a, i7), spu_chd(a, i7), in, 1);
            cmp(spu2_cwd(a, i7), spu_cwd(a, i7), in, 1);
            cmp(spu2_cwd(a, i7), spu_cwd_ref(a, i7), in, 1);
            cmp(spu2_cdd(a, i7), spu_cdd(a, i7), in, 1);
        }
    for (unsigned long long i = 0; i < n; i++) {
        const u128 a = rndv(), b = (i & 1) ? rndv() : edgev(), in[2] = { a, b };
        const int i7 = (int)(rnd32() % 128) - 64;
        cmp(spu2_cbd(a, i7), spu_cbd(a, i7), in, 2);
        cmp(spu2_chd(a, i7), spu_chd(a, i7), in, 2);
        cmp(spu2_cwd(a, i7), spu_cwd(a, i7), in, 2);
        cmp(spu2_cdd(a, i7), spu_cdd(a, i7), in, 2);
        cmp(spu2_cbx(a, b), spu_cbx(a, b), in, 2);
        cmp(spu2_chx(a, b), spu_chx(a, b), in, 2);
        cmp(spu2_cwx(a, b), spu_cwx(a, b), in, 2);
        cmp(spu2_cdx(a, b), spu_cdx(a, b), in, 2);
    }
    end();
}

/* ---- bit shifts ---- */
static void t_qb(unsigned long long n) {
    begin("rotqbi..");
    for (unsigned long long i = 0; i < n; i++) {
        const u128 a = (i & 1) ? rndv() : edgev();
        u128 b = rndv();
        if (i & 2) b._u32[0] = (uint32_t)i;                 /* every low count, and high bits that must be ignored */
        const u128 in[2] = { a, b };
        cmp(spu2_rotqbi(a, b), spu_rotqbi(a, b), in, 2);
        cmp(spu2_shlqbi(a, b), spu_shlqbi(a, b), in, 2);
        cmp(spu2_rotqmbi(a, b), spu_rotqmbi(a, b), in, 2);
        const int k = (int)(i % 256) - 128;
        cmp(spu2_rotqbii(a, k), spu_rotqbii(a, k), in, 1);
        cmp(spu2_shlqbii(a, k), spu_shlqbii(a, k), in, 1);
        cmp(spu2_rotqmbii(a, k), spu_rotqmbii(a, k), in, 1);
    }
    end();
}

/* ---- float conversions ---- */
static void t_cfl_exh(int i8) {
    char nm[32]; snprintf(nm, sizeof nm, "cfl i8=%d", i8); begin(nm);
    for (uint64_t x = 0; x < (1ull << 32); x += 4) {
        const u128 a = mk((uint32_t)x, (uint32_t)x + 1, (uint32_t)x + 2, (uint32_t)x + 3), in[1] = { a };
        cmp(spu2_cflts(a, i8), spu_cflts(a, i8), in, 1);
        cmp(spu2_cfltu(a, i8), spu_cfltu(a, i8), in, 1);
        cmp(spu2_csflt(a, i8), spu_csflt(a, i8), in, 1);
        cmp(spu2_cuflt(a, i8), spu_cuflt(a, i8), in, 1);
    }
    end();
}
static void t_cfl_rnd(unsigned long long n) {
    begin("cfl rnd");
    for (unsigned long long i = 0; i < n; i++) {
        const u128 a = (i & 1) ? rndv() : edgev(), in[1] = { a };
        const int i8 = (int)(i & 255);
        cmp(spu2_cflts(a, i8), spu_cflts(a, i8), in, 1);
        cmp(spu2_cfltu(a, i8), spu_cfltu(a, i8), in, 1);
        cmp(spu2_csflt(a, i8), spu_csflt(a, i8), in, 1);
        cmp(spu2_cuflt(a, i8), spu_cuflt(a, i8), in, 1);
        cmp(spu2_cflts(a, i8), spu_cflts_exact(a, i8), in, 1);
        cmp(spu2_csflt(a, i8), spu_csflt_exact(a, i8), in, 1);
    }
    end();
}

/* ---- fi, frest, frsqest ---- */
static void t_fi(unsigned long long n) {
    begin("fi");
    for (uint64_t x = 0; x < (1ull << 32); x += 4) {
        const u128 b = mk((uint32_t)x, (uint32_t)x + 1, (uint32_t)x + 2, (uint32_t)x + 3);
        const u128 a0 = mk(0, 0, 0, 0), a1 = mk(~0u, ~0u, ~0u, ~0u), a2 = rndv();
        const u128 i0[2] = { a0, b }, i1[2] = { a1, b }, i2[2] = { a2, b };
        cmp(spu2_fi(a0, b), spu_fi(a0, b), i0, 2);
        cmp(spu2_fi(a1, b), spu_fi(a1, b), i1, 2);
        cmp(spu2_fi(a2, b), spu_fi(a2, b), i2, 2);
    }
    for (unsigned long long i = 0; i < n; i++) {
        const u128 a = rndv(), b = (i & 1) ? rndv() : edgev(), in[2] = { a, b };
        cmp(spu2_fi(a, b), spu_fi(a, b), in, 2);
        cmp(spu2_fi(a, b), spu_fi_exact(a, b), in, 2);
    }
    end();
}
static void t_est(void) {
    begin("frest");
    for (uint64_t x = 0; x < (1ull << 32); x += 4) {
        const u128 a = mk((uint32_t)x, (uint32_t)x + 1, (uint32_t)x + 2, (uint32_t)x + 3), in[1] = { a };
        const u128 w = spu_frest(a);
        cmp(spu2_frest(a), w, in, 1);
        cmp(spu2_frest_g(a), w, in, 1);
        if ((x & 0xFFFC) == 0) cmp(w, spu_frest_ref(a), in, 1);
    }
    end();
    begin("frsqest");
    for (uint64_t x = 0; x < (1ull << 32); x += 4) {
        const u128 a = mk((uint32_t)x, (uint32_t)x + 1, (uint32_t)x + 2, (uint32_t)x + 3), in[1] = { a };
        const u128 w = spu_frsqest(a);
        cmp(spu2_frsqest(a), w, in, 1);
        cmp(spu2_frsqest_g(a), w, in, 1);
        if ((x & 0xFFFC) == 0) cmp(w, spu_frsqest_ref(a), in, 1);
    }
    end();
}

/* ---- the region-side pieces: FCMGT/FCMEQ as one instruction vs the intrinsic, spr_bad's mask ---- */
static inline uint32x4_t asm_gt(float32x4_t a, float32x4_t b) { uint32x4_t r; __asm__("fcmgt %0.4s, %1.4s, %2.4s" : "=w"(r) : "w"(a), "w"(b)); return r; }
static inline uint32x4_t asm_eq(float32x4_t a, float32x4_t b) { uint32x4_t r; __asm__("fcmeq %0.4s, %1.4s, %2.4s" : "=w"(r) : "w"(a), "w"(b)); return r; }
static uint64_t get_fpcr(void) { uint64_t v; __asm__ volatile("mrs %0, fpcr" : "=r"(v)); return v; }
static void set_fpcr(uint64_t v) { __asm__ volatile("msr fpcr, %0" :: "r"(v)); }
static inline int bad_old(uint32x4_t m, uint32_t lim) {
    const uint32x4_t k = vdupq_n_u32(lim);
    const uint32x4_t e = vceqq_u32(vmaxq_u32(m, k), m);
    static const int32_t sh[4] = { 0, 1, 2, 3 };
    return (int)vaddvq_u32(vshlq_u32(vshrq_n_u32(e, 31), vld1q_s32(sh)));
}
static inline int bad_new(uint32x4_t m, uint32_t lim) {
    return (int)vaddvq_u32(vandq_u32(vcgeq_u32(m, vdupq_n_u32(lim)), (uint32x4_t){ 1, 2, 4, 8 }));
}
static void t_region(unsigned long long n) {
    begin("fcmp+bad");
    const uint64_t f0 = get_fpcr();
    for (int mode = 0; mode < 4; mode++) {
        /* RMode 0 / 3 (toward zero), FZ off / on: the regions run with RZ + FZ */
        set_fpcr((f0 & ~(uint64_t)0x1C00000u) | (uint64_t)((mode & 1) ? 3 : 0) << 22 | (uint64_t)((mode >> 1) & 1) << 24);
        for (unsigned long long i = 0; i < n; i++) {
            u128 a = (i & 1) ? rndv() : edgev(), b = (i & 2) ? rndv() : edgev();
            if ((i & 12) == 4) b = a;                                   /* equal operands */
            if ((i & 12) == 8) for (int k = 0; k < 4; k++) b._u32[k] = a._u32[k] ^ 0x80000000u;   /* +-x, +-0 */
            const float32x4_t fa = vreinterpretq_f32_u32(spu2__ld(a)), fb = vreinterpretq_f32_u32(spu2__ld(b));
            const u128 in[2] = { a, b };
            cmp(spu2__st(asm_gt(fa, fb)), spu2__st(vcgtq_f32(fa, fb)), in, 2);
            cmp(spu2__st(asm_eq(fa, fb)), spu2__st(vceqq_f32(fa, fb)), in, 2);
            const uint32x4_t m = spu2__ld(a);
            const int o1 = bad_old(m, 0xFEFFFFFEu), n1 = bad_new(m, 0xFEFFFFFEu);
            const int o2 = bad_old(m, 0xFF000000u), n2 = bad_new(m, 0xFF000000u);
            s_checked++;
            if ((o1 != n1 || o2 != n2) && s_bad++ < 12) printf("MISMATCH spr_bad %08X.. %d/%d %d/%d\n", a._u32[0], o1, n1, o2, n2);
        }
    }
    set_fpcr(f0);
    end();
}

int main(int argc, char** argv) {
    const unsigned long long s = argc > 1 ? strtoull(argv[1], 0, 10) : 1;
    const double t = now();
    t_shufb(100000000ull * s);
    t_gen(20000000ull * s);
    t_qb(100000000ull * s);
    t_region(25000000ull * s);
    t_cfl_rnd(50000000ull * s);
    t_fi(50000000ull * s);
    t_est();
    static const int scales[] = { 173, 155, 0, 127, 255, 142 };
    for (int k = 0; k < 6; k++) t_cfl_exh(scales[k]);
    printf("TOTAL %llu cases, %llu mismatches (%.0f s)\n", s_checked, s_bad, now() - t);
    return s_bad != 0;
}
#endif
