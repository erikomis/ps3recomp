/*
 * spu_helpers_v2.h -- always-inlined NEON forms of the SPU helpers that the
 * arm64 build left out of line or half scalar (shufb, the generate-controls,
 * the bit-granular quadword shifts, the float conversions, fi, frest and
 * frsqest). Included at the end of spu_helpers.h on AArch64.
 *
 * Why: a helper the compiler does not inline is a call, and AArch64 has no
 * callee-saved 128-bit registers (only the low halves of v8-v15). So in a
 * region function (spu_regions.py: SPU registers as NEON values in C locals)
 * every vector that is live across the call goes to the stack and back, and
 * nothing is scheduled across it. The out-of-line copies' own time was small
 * (2.2% of SPU CPU); the cost was in their callers.
 *
 * Every function here is bit-identical to the helper it replaces for every
 * input (tests/test_spu_helpers_v2.c: exhaustive where the input space allows
 * it, hundreds of millions of random and edge cases elsewhere). They are named
 * spu2_*; SPU_HELPERS_V2 (on by default on Android, see spu_helpers.h) makes
 * the spu_* names the lifted code and the regions call resolve to them, and
 * -DSPU_HELPERS_V1 keeps the old helpers. The old forms stay compiled under
 * their own names either way, for the tests and for A/B builds.
 */
#ifndef SPU_HELPERS_V2_H
#define SPU_HELPERS_V2_H

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(SPU_SCALAR_HELPERS) && !defined(SPU_SCALAR_INT)
#include <arm_neon.h>

#define SPU2_I static inline __attribute__((always_inline))
/* A cold exact path that keeps the caller's vector registers: preserve_all
 * makes q8-q31 and x9-x15 callee-saved, so a call of it in the middle of a
 * region costs the caller nothing on the fast path. Clang only. */
#if defined(__clang__) && !defined(SPU_HELPERS_V2_NO_PA)
#define SPU2_COLD static __attribute__((noinline, cold, preserve_all, unused))
#else
#define SPU2_COLD static __attribute__((noinline, cold, unused))
#endif

SPU2_I uint32x4_t spu2__ld(u128 a) { uint32x4_t v; memcpy(&v, &a, 16); return v; }
SPU2_I u128 spu2__st(uint32x4_t v) { u128 r; memcpy(&r, &v, 16); return r; }
SPU2_I uint32_t spu2__w0(u128 a) { uint32_t w; memcpy(&w, &a, 4); return w; }

/* ---- shufb: spu_shufb_lean's form (no byte reversals), proven equal to spu_shufb ----
 * SPU byte P is host byte P^3 in a, b, c and the result alike. Controls below 0x80 select table byte
 * (c & 0x1F) ^ 3 of the host-order {a, b} pair. For 0x80..0xFF the index (c & 0x9F) ^ 3 stays >= 0x80, so TBL gives
 * 0; then 0xC0..0xDF give 0xFF and 0xE0..0xFF 0x80: (c >= 0xC0 ? 0xFF : 0) ^ (c >= 0xE0 ? 0x7F : 0). */
SPU2_I uint8x16_t spu2__shufb_v(uint8x16_t a, uint8x16_t b, uint8x16_t c) {
    uint8x16x2_t t; t.val[0] = a; t.val[1] = b;
    const uint8x16_t r = vqtbl2q_u8(t, veorq_u8(vandq_u8(c, vdupq_n_u8(0x9F)), vdupq_n_u8(3)));
    const uint8x16_t sp = veorq_u8(vcgeq_u8(c, vdupq_n_u8(0xC0)), vandq_u8(vcgeq_u8(c, vdupq_n_u8(0xE0)), vdupq_n_u8(0x7F)));
    return vorrq_u8(r, sp);
}
SPU2_I u128 spu2_shufb(u128 a, u128 b, u128 c) {
    return spu2__st(vreinterpretq_u32_u8(spu2__shufb_v(vreinterpretq_u8_u32(spu2__ld(a)), vreinterpretq_u8_u32(spu2__ld(b)),
                                                      vreinterpretq_u8_u32(spu2__ld(c)))));
}

/* ---- generate controls: constant vectors, one compare and one select ----
 * The control has b's SPU byte t at SPU byte t (selector 0x10 + t) except at the inserted element, which takes a's
 * preferred slot. In host order (SPU byte t at host byte t^3) the base is the words 0x10111213, 0x14151617, ...;
 * a byte at SPU position p is host byte p^3 with selector 0x03; a halfword at SPU p (even) is host halfword
 * (p^2)/2 with value 0x0203; a word is host word p/4 with 0x00010203; a doubleword is host doubleword p/8 with
 * words 0x00010203, 0x04050607. */
SPU2_I uint32x4_t spu2__ctl_base(void) { return (uint32x4_t){ 0x10111213u, 0x14151617u, 0x18191A1Bu, 0x1C1D1E1Fu }; }
SPU2_I u128 spu2__cb(uint32_t pos) {
    const uint8x16_t iota = (uint8x16_t){ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    const uint8x16_t m = vceqq_u8(iota, vdupq_n_u8((uint8_t)((pos & 15u) ^ 3u)));
    return spu2__st(vreinterpretq_u32_u8(vbslq_u8(m, vdupq_n_u8(3), vreinterpretq_u8_u32(spu2__ctl_base()))));
}
SPU2_I u128 spu2__ch(uint32_t pos) {
    const uint16x8_t iota = (uint16x8_t){ 0, 1, 2, 3, 4, 5, 6, 7 };
    const uint16x8_t m = vceqq_u16(iota, vdupq_n_u16((uint16_t)(((pos & 14u) ^ 2u) >> 1)));
    return spu2__st(vreinterpretq_u32_u16(vbslq_u16(m, vdupq_n_u16(0x0203), vreinterpretq_u16_u32(spu2__ctl_base()))));
}
SPU2_I u128 spu2__cw(uint32_t pos) {
    const uint32x4_t iota = (uint32x4_t){ 0, 1, 2, 3 };
    const uint32x4_t m = vceqq_u32(iota, vdupq_n_u32((pos >> 2) & 3u));
    return spu2__st(vbslq_u32(m, vdupq_n_u32(0x00010203u), spu2__ctl_base()));
}
SPU2_I u128 spu2__cd(uint32_t pos) {
    const uint64x2_t iota = (uint64x2_t){ 0, 1 };
    const uint64x2_t m = vceqq_u64(iota, vdupq_n_u64((pos >> 3) & 1u));
    return spu2__st(vreinterpretq_u32_u64(vbslq_u64(m, vdupq_n_u64(0x0405060700010203ull),
                                                    vreinterpretq_u64_u32(spu2__ctl_base()))));
}
SPU2_I u128 spu2_cbd(u128 a, int i7) { return spu2__cb(spu2__w0(a) + (uint32_t)i7); }
SPU2_I u128 spu2_chd(u128 a, int i7) { return spu2__ch(spu2__w0(a) + (uint32_t)i7); }
SPU2_I u128 spu2_cwd(u128 a, int i7) { return spu2__cw(spu2__w0(a) + (uint32_t)i7); }
SPU2_I u128 spu2_cdd(u128 a, int i7) { return spu2__cd(spu2__w0(a) + (uint32_t)i7); }
SPU2_I u128 spu2_cbx(u128 a, u128 b) { return spu2__cb(spu2__w0(a) + spu2__w0(b)); }
SPU2_I u128 spu2_chx(u128 a, u128 b) { return spu2__ch(spu2__w0(a) + spu2__w0(b)); }
SPU2_I u128 spu2_cwx(u128 a, u128 b) { return spu2__cw(spu2__w0(a) + spu2__w0(b)); }
SPU2_I u128 spu2_cdx(u128 a, u128 b) { return spu2__cd(spu2__w0(a) + spu2__w0(b)); }

/* ---- quadword shifts by 0..7 bits ----
 * Host word i is SPU word i (word 0 the most significant of the 128 bits). Left by s: word i = w[i] << s | w[i+1] >> (32
 * - s); right by s: w[i] >> s | w[i-1] << (32 - s). USHL by +-32 gives 0, so s = 0 needs no branch. */
SPU2_I uint32x4_t spu2__qbl(uint32x4_t x, uint32x4_t next, uint32_t s) {
    return vorrq_u32(vshlq_u32(x, vdupq_n_s32((int32_t)s)), vshlq_u32(next, vdupq_n_s32((int32_t)s - 32)));
}
SPU2_I uint32x4_t spu2__qbr(uint32x4_t x, uint32_t s) {
    const uint32x4_t prev = vextq_u32(vdupq_n_u32(0), x, 3);
    return vorrq_u32(vshlq_u32(x, vdupq_n_s32(-(int32_t)s)), vshlq_u32(prev, vdupq_n_s32(32 - (int32_t)s)));
}
SPU2_I u128 spu2_rotqbi(u128 a, u128 b) { const uint32x4_t x = spu2__ld(a); return spu2__st(spu2__qbl(x, vextq_u32(x, x, 1), spu2__w0(b) & 7u)); }
SPU2_I u128 spu2_shlqbi(u128 a, u128 b) { const uint32x4_t x = spu2__ld(a); return spu2__st(spu2__qbl(x, vextq_u32(x, vdupq_n_u32(0), 1), spu2__w0(b) & 7u)); }
SPU2_I u128 spu2_rotqmbi(u128 a, u128 b) { return spu2__st(spu2__qbr(spu2__ld(a), (0u - spu2__w0(b)) & 7u)); }
SPU2_I u128 spu2_rotqbii(u128 a, int i) { const uint32x4_t x = spu2__ld(a); return spu2__st(spu2__qbl(x, vextq_u32(x, x, 1), (uint32_t)i & 7u)); }
SPU2_I u128 spu2_shlqbii(u128 a, int i) { const uint32x4_t x = spu2__ld(a); return spu2__st(spu2__qbl(x, vextq_u32(x, vdupq_n_u32(0), 1), (uint32_t)i & 7u)); }
SPU2_I u128 spu2_rotqmbii(u128 a, int i) { return spu2__st(spu2__qbr(spu2__ld(a), (0u - (uint32_t)i) & 7u)); }

/* ---- cflts / cfltu: spu_cflts's NEON fast path inline, its exact lanes out of line and cold ---- */
SPU2_COLD u128 spu2__cflts_x(u128 a, int i8) { return spu_cflts_exact(a, i8); }
SPU2_COLD u128 spu2__cfltu_x(u128 a, int i8) { return spu_cfltu_exact(a, i8); }
SPU2_I u128 spu2_cflts(u128 a, int i8) {
    const int scale = 173 - (i8 & 0xFF);
    const uint32x4_t x = spu2__ld(a);
    const uint32x4_t e = vandq_u32(vshrq_n_u32(x, 23), vdupq_n_u32(0xFF));
    if (__builtin_expect(scale < 0 || scale > 127 || vmaxvq_u32(e) == 0xFF, 0)) return spu2__cflts_x(a, i8);
    const float32x4_t f = vmulq_f32(vreinterpretq_f32_u32(x), vreinterpretq_f32_u32(vdupq_n_u32((uint32_t)(127 + scale) << 23)));
    return spu2__st(vbicq_u32(vreinterpretq_u32_s32(vcvtq_s32_f32(f)), vceqzq_u32(e)));
}
SPU2_I u128 spu2_cfltu(u128 a, int i8) {
    const int scale = 173 - (i8 & 0xFF);
    const uint32x4_t x = spu2__ld(a);
    const uint32x4_t e = vandq_u32(vshrq_n_u32(x, 23), vdupq_n_u32(0xFF));
    if (__builtin_expect(scale < 0 || scale > 127 || vmaxvq_u32(e) == 0xFF, 0)) return spu2__cfltu_x(a, i8);
    const float32x4_t f = vmulq_f32(vreinterpretq_f32_u32(x), vreinterpretq_f32_u32(vdupq_n_u32((uint32_t)(127 + scale) << 23)));
    return spu2__st(vbicq_u32(vcvtq_u32_f32(f), vceqzq_u32(e)));
}

/* ---- csflt / cuflt: spu__cflt_pack_neon, inline ---- */
SPU2_I uint32x4_t spu2__cflt_pack(uint32x4_t sign, uint32x4_t mag, int i8) {
    const uint32x4_t lz = vclzq_u32(mag);
    const int32x4_t biased = vsubq_s32(vdupq_n_s32((i8 & 0xFF) + 3), vreinterpretq_s32_u32(lz));
    const uint32x4_t norm = vshlq_u32(mag, vreinterpretq_s32_u32(lz));
    const uint32x4_t frac = vandq_u32(vshrq_n_u32(norm, 8), vdupq_n_u32(0x7FFFFFu));
    uint32x4_t res = vorrq_u32(sign, vorrq_u32(vshlq_n_u32(vreinterpretq_u32_s32(biased), 23), frac));
    res = vbslq_u32(vcgtq_s32(biased, vdupq_n_s32(255)), vorrq_u32(sign, vdupq_n_u32(0x7FFFFFFFu)), res);
    return vbicq_u32(res, vorrq_u32(vceqzq_u32(mag), vcltq_s32(biased, vdupq_n_s32(1))));
}
SPU2_I u128 spu2_csflt(u128 a, int i8) {
    const uint32x4_t x = spu2__ld(a);
    const uint32x4_t sign = vandq_u32(x, vdupq_n_u32(0x80000000u));
    const uint32x4_t mag = vreinterpretq_u32_s32(vabsq_s32(vreinterpretq_s32_u32(x)));   /* INT_MIN stays 0x80000000 */
    return spu2__st(spu2__cflt_pack(sign, mag, i8));
}
SPU2_I u128 spu2_cuflt(u128 a, int i8) { return spu2__st(spu2__cflt_pack(vdupq_n_u32(0), spu2__ld(a), i8)); }

/* ---- fi: spu_fi's NEON form, inline ---- */
SPU2_I u128 spu2_fi(u128 a, u128 b) {
    const uint32x4_t est  = spu2__ld(b);
    const uint32x4_t y    = vandq_u32(spu2__ld(a), vdupq_n_u32(0x7FFFFu));
    const uint32x4_t hi   = vshlq_n_u32(vandq_u32(vshrq_n_u32(est, 10), vdupq_n_u32(0x1FFFu)), 19);
    const uint32x4_t p    = vmulq_u32(vandq_u32(est, vdupq_n_u32(0x3FFu)), y);
    const uint32x4_t d    = vsubq_u32(hi, p);
    const uint32x4_t brw  = vcltq_u32(hi, p);
    const uint32x4_t frac = vandq_u32(vbslq_u32(brw, vshrq_n_u32(d, 8), vshrq_n_u32(d, 9)), vdupq_n_u32(0x7FFFFFu));
    const uint32x4_t e    = vandq_u32(vshrq_n_u32(est, 23), vdupq_n_u32(0xFFu));
    const uint32x4_t e2   = vaddq_u32(e, brw);
    const uint32x4_t zero = vorrq_u32(vceqzq_u32(e), vceqzq_u32(e2));
    const uint32x4_t res  = vorrq_u32(vandq_u32(est, vdupq_n_u32(0x80000000u)), vorrq_u32(vshlq_n_u32(e2, 23), frac));
    return spu2__st(vbicq_u32(res, zero));
}

/* ---- frest / frsqest: the fraction from a byte-plane table lookup (TBL), no lane round trips ----
 * frest's 32 fractions are 23 bits (every entry is below 2^23): three 32-byte planes (bits 0-7, 8-15, 16-22), each looked up with TBL2 by the
 * index in byte 0 of each word (the other bytes' indices are >= 0x80 and give 0). frsqest's 64 entries: TBL4. */
static const uint8_t spu2__frest_planes[3][32] __attribute__((aligned(16))) = {
#define SPU2_B(k, s) (uint8_t)(spu_frest_fraction_lut[k] >> (s))
#define SPU2_ROW(s) { SPU2_B(0,s), SPU2_B(1,s), SPU2_B(2,s), SPU2_B(3,s), SPU2_B(4,s), SPU2_B(5,s), SPU2_B(6,s), SPU2_B(7,s), \
    SPU2_B(8,s), SPU2_B(9,s), SPU2_B(10,s), SPU2_B(11,s), SPU2_B(12,s), SPU2_B(13,s), SPU2_B(14,s), SPU2_B(15,s), \
    SPU2_B(16,s), SPU2_B(17,s), SPU2_B(18,s), SPU2_B(19,s), SPU2_B(20,s), SPU2_B(21,s), SPU2_B(22,s), SPU2_B(23,s), \
    SPU2_B(24,s), SPU2_B(25,s), SPU2_B(26,s), SPU2_B(27,s), SPU2_B(28,s), SPU2_B(29,s), SPU2_B(30,s), SPU2_B(31,s) }
    SPU2_ROW(0), SPU2_ROW(8), SPU2_ROW(16)
#undef SPU2_ROW
#undef SPU2_B
};
SPU2_I u128 spu2_frest(u128 a) {
    const uint32x4_t A = spu2__ld(a);
    const uint32x4_t sg = vandq_u32(A, vdupq_n_u32(0x80000000u));
    const uint32x4_t e = vandq_u32(vshrq_n_u32(A, 23), vdupq_n_u32(0xFFu));
    const uint32x4_t re = vbslq_u32(vceqzq_u32(e), vdupq_n_u32(255u), vqsubq_u32(vdupq_n_u32(253u), e));
    /* byte 0 of each word: the index; bytes 1-3: 0x80 (TBL -> 0) */
    const uint8x16_t ix = vreinterpretq_u8_u32(vorrq_u32(vandq_u32(vshrq_n_u32(A, 18), vdupq_n_u32(0x1Fu)), vdupq_n_u32(0x80808000u)));
    uint8x16x2_t t;
    t.val[0] = vld1q_u8(spu2__frest_planes[0]); t.val[1] = vld1q_u8(spu2__frest_planes[0] + 16);
    const uint32x4_t f0 = vreinterpretq_u32_u8(vqtbl2q_u8(t, ix));
    t.val[0] = vld1q_u8(spu2__frest_planes[1]); t.val[1] = vld1q_u8(spu2__frest_planes[1] + 16);
    const uint32x4_t f1 = vreinterpretq_u32_u8(vqtbl2q_u8(t, ix));
    t.val[0] = vld1q_u8(spu2__frest_planes[2]); t.val[1] = vld1q_u8(spu2__frest_planes[2] + 16);
    const uint32x4_t f2 = vreinterpretq_u32_u8(vqtbl2q_u8(t, ix));
    const uint32x4_t fr = vorrq_u32(f0, vorrq_u32(vshlq_n_u32(f1, 8), vshlq_n_u32(f2, 16)));
    return spu2__st(vorrq_u32(sg, vorrq_u32(vshlq_n_u32(re, 23), fr)));
}
static const uint8_t spu2__frsqest_planes[3][64] __attribute__((aligned(16))) = {
#define SPU2_B(k, s) (uint8_t)(spu_frsqest_fraction_lut[k] >> (s))
#define SPU2_R8(k, s) SPU2_B(k,s), SPU2_B(k+1,s), SPU2_B(k+2,s), SPU2_B(k+3,s), SPU2_B(k+4,s), SPU2_B(k+5,s), SPU2_B(k+6,s), SPU2_B(k+7,s)
#define SPU2_ROW(s) { SPU2_R8(0,s), SPU2_R8(8,s), SPU2_R8(16,s), SPU2_R8(24,s), SPU2_R8(32,s), SPU2_R8(40,s), SPU2_R8(48,s), SPU2_R8(56,s) }
    SPU2_ROW(0), SPU2_ROW(8), SPU2_ROW(16)
#undef SPU2_ROW
#undef SPU2_R8
#undef SPU2_B
};
SPU2_I u128 spu2_frsqest(u128 a) {
    const uint32x4_t A = spu2__ld(a);
    const uint32x4_t e = vandq_u32(vshrq_n_u32(A, 23), vdupq_n_u32(0xFFu));
    uint32x4_t re = vsubq_u32(vdupq_n_u32(190u), vshrq_n_u32(vaddq_u32(e, vdupq_n_u32(1u)), 1));
    re = vbslq_u32(vceqzq_u32(e), vdupq_n_u32(0xFFu), re);
    const uint8x16_t ix = vreinterpretq_u8_u32(vorrq_u32(vandq_u32(vshrq_n_u32(A, 18), vdupq_n_u32(0x3Fu)), vdupq_n_u32(0x80808000u)));
    uint8x16x4_t t;
    t.val[0] = vld1q_u8(spu2__frsqest_planes[0]);      t.val[1] = vld1q_u8(spu2__frsqest_planes[0] + 16);
    t.val[2] = vld1q_u8(spu2__frsqest_planes[0] + 32); t.val[3] = vld1q_u8(spu2__frsqest_planes[0] + 48);
    const uint32x4_t f0 = vreinterpretq_u32_u8(vqtbl4q_u8(t, ix));
    t.val[0] = vld1q_u8(spu2__frsqest_planes[1]);      t.val[1] = vld1q_u8(spu2__frsqest_planes[1] + 16);
    t.val[2] = vld1q_u8(spu2__frsqest_planes[1] + 32); t.val[3] = vld1q_u8(spu2__frsqest_planes[1] + 48);
    const uint32x4_t f1 = vreinterpretq_u32_u8(vqtbl4q_u8(t, ix));
    t.val[0] = vld1q_u8(spu2__frsqest_planes[2]);      t.val[1] = vld1q_u8(spu2__frsqest_planes[2] + 16);
    t.val[2] = vld1q_u8(spu2__frsqest_planes[2] + 32); t.val[3] = vld1q_u8(spu2__frsqest_planes[2] + 48);
    const uint32x4_t f2 = vreinterpretq_u32_u8(vqtbl4q_u8(t, ix));
    const uint32x4_t fr = vorrq_u32(f0, vorrq_u32(vshlq_n_u32(f1, 8), vshlq_n_u32(f2, 16)));
    return spu2__st(vorrq_u32(vshlq_n_u32(re, 23), fr));
}
/* the lane-gather forms, always inline (no table registers: for code where vector registers are scarce) */
SPU2_I u128 spu2_frest_g(u128 a) {
    const uint32x4_t A = spu2__ld(a);
    const uint32x4_t sg = vandq_u32(A, vdupq_n_u32(0x80000000u));
    const uint32x4_t e = vandq_u32(vshrq_n_u32(A, 23), vdupq_n_u32(0xFFu));
    const uint32x4_t re = vbslq_u32(vceqzq_u32(e), vdupq_n_u32(255u), vqsubq_u32(vdupq_n_u32(253u), e));
    const uint32x4_t idx = vandq_u32(vshrq_n_u32(A, 18), vdupq_n_u32(0x1Fu));
    uint32x4_t fr = vdupq_n_u32(0);
    fr = vld1q_lane_u32(&spu_frest_fraction_lut[vgetq_lane_u32(idx, 0)], fr, 0);
    fr = vld1q_lane_u32(&spu_frest_fraction_lut[vgetq_lane_u32(idx, 1)], fr, 1);
    fr = vld1q_lane_u32(&spu_frest_fraction_lut[vgetq_lane_u32(idx, 2)], fr, 2);
    fr = vld1q_lane_u32(&spu_frest_fraction_lut[vgetq_lane_u32(idx, 3)], fr, 3);
    return spu2__st(vorrq_u32(sg, vorrq_u32(vshlq_n_u32(re, 23), vandq_u32(fr, vdupq_n_u32(0x7FFFFFu)))));
}
SPU2_I u128 spu2_frsqest_g(u128 a) {
    const uint32x4_t A = spu2__ld(a);
    const uint32x4_t e = vandq_u32(vshrq_n_u32(A, 23), vdupq_n_u32(0xFFu));
    uint32x4_t re = vsubq_u32(vdupq_n_u32(190u), vshrq_n_u32(vaddq_u32(e, vdupq_n_u32(1u)), 1));
    re = vbslq_u32(vceqzq_u32(e), vdupq_n_u32(0xFFu), re);
    const uint32x4_t idx = vandq_u32(vshrq_n_u32(A, 18), vdupq_n_u32(0x3Fu));
    uint32x4_t fr = vdupq_n_u32(0);
    fr = vld1q_lane_u32(&spu_frsqest_fraction_lut[vgetq_lane_u32(idx, 0)], fr, 0);
    fr = vld1q_lane_u32(&spu_frsqest_fraction_lut[vgetq_lane_u32(idx, 1)], fr, 1);
    fr = vld1q_lane_u32(&spu_frsqest_fraction_lut[vgetq_lane_u32(idx, 2)], fr, 2);
    fr = vld1q_lane_u32(&spu_frsqest_fraction_lut[vgetq_lane_u32(idx, 3)], fr, 3);
    return spu2__st(vorrq_u32(vshlq_n_u32(re, 23), vandq_u32(fr, vdupq_n_u32(0x7FFFFFu))));
}

#endif /* aarch64 NEON */
#endif /* SPU_HELPERS_V2_H */
