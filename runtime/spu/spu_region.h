/*
 * spu_region.h -- operations for whole SPU functions compiled by
 * tools/spu_regions.py.
 *
 * spu_lifter.py emits one C function per branch target and keeps every SPU
 * register in the context. spu_regions.py compiles a whole SPU function (from
 * a call target to its returns) into one C function that keeps registers in C
 * locals, and computes single precision in the host's own single precision:
 *
 *   MXCSR is set to round toward zero, flush to zero and denormals are zero
 *   for as long as region code runs. Then addps, mulps and the fused
 *   multiply-adds give the SPU's result bit for bit -- truncation of the exact
 *   value, results below 2^-126 to zero, denormal operands as zero -- with two
 *   exceptions:
 *     - a result or an operand with biased exponent 255 (an ordinary binade on
 *       the SPU, Inf/NaN here). An operand like that gives a result that is
 *       not below FLT_MAX, and so does a result that leaves the range (it is
 *       cut to FLT_MAX). So a result whose magnitude is FLT_MAX or more is
 *       computed again by the exact integer path (spr_x_*, the one spu_fa and
 *       friends fall back to);
 *     - a zero result may be -0 here and is +0 on the SPU. SPR_CANON makes
 *       it +0. Between single precision operations that is not needed, since a
 *       zero operand's sign only reaches a zero result's sign. It is done to a
 *       result, never to a value from memory, whose -0 is what it says.
 *   Compares use the host's compares when both operands are below FLT_MAX.
 *
 * The compiled file does nothing without AVX2 and FMA: its hooks return 0 and
 * the lifted code runs as before. Compile it with -frounding-math, so that no
 * operation is moved across a change of MXCSR or folded with the wrong
 * rounding.
 *
 * On AArch64 (clang, or GCC 12 or later for its __builtin_shufflevector;
 * SPU_REGIONS_NEON from the build, with the same flags) the SSE operations
 * below are spu_region_neon.h's, in NEON, and MXCSR is FPCR: RMode toward zero
 * with FZ is the SPU's arithmetic as RC 3 with FTZ and DAZ is.
 */
#ifndef SPU_REGION_H
#define SPU_REGION_H

#include "spu_context.h"
#ifndef SPU_CH_NO_INLINE
#define SPU_CH_NO_INLINE   /* declares spu_wrch/spu_rdch below; its latches are inline already */
#endif
#include "spu_helpers.h"

#if defined(__AVX2__) && defined(__FMA__) && defined(__x86_64__) && !defined(SPU_SCALAR_HELPERS) && !defined(PS3RECOMP_NO_SPU_REGIONS)
#define SPU_REGIONS_OK 1
#include <immintrin.h>
#include <cpuid.h>
#define SPR_VREG "+x"
#elif defined(__aarch64__) && (defined(__clang__) || __GNUC__ >= 12) && defined(SPU_REGIONS_NEON) && \
      !defined(SPU_SCALAR_HELPERS) && !defined(PS3RECOMP_NO_SPU_REGIONS)
#define SPU_REGIONS_OK 1
#include "spu_region_neon.h"
#define SPR_VREG "+w"
#endif

#if SPU_REGIONS_OK
typedef __m128i V;
#define SPR_I  static inline __attribute__((always_inline))
#define SPR_COLD static __attribute__((noinline, cold, unused))
/* the exact float paths (spr_x_*): with SPU_HELPERS_V2 they keep the caller's q8-q31 (preserve_all), so the region
 * around a call of one need not keep its vectors on the stack for it */
#if defined(SPU_HELPERS_V2) && defined(__clang__) && !defined(SPU_HELPERS_V2_NO_PA)
#define SPR_XCOLD static __attribute__((noinline, cold, preserve_all, unused))
#else
#define SPR_XCOLD SPR_COLD
#endif
#define SPR_UNLIKELY(x) __builtin_expect(!!(x), 0)

SPR_I V    spr_v(u128 a) { V v; memcpy(&v, &a, 16); return v; }
SPR_I u128 spr_u(V a)    { u128 r; memcpy(&r, &a, 16); return r; }
SPR_I __m128 spr_f(V a)  { return _mm_castsi128_ps(a); }
SPR_I V    spr_i(__m128 a) { return _mm_castps_si128(a); }
SPR_I uint32_t spr_w0(V a) { return (uint32_t)_mm_cvtsi128_si32(a); }
SPR_I V spr_c(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
    return _mm_setr_epi32((int)w0, (int)w1, (int)w2, (int)w3);
}
/* a scalar whose other lanes nothing reads */
SPR_I V spr_s(uint32_t w) { return _mm_cvtsi32_si128((int)w); }
/* lane k */
#define spr_wk(a, k) ((uint32_t)_mm_extract_epi32((a), (k)))
/* every lane the scalar */
SPR_I V spr_splat(uint32_t w) { return _mm_set1_epi32((int)w); }

/* ---- rounding mode ---- */
#define SPR_CSR_RZ 0xFFC0u              /* all exceptions masked, toward zero, FTZ, DAZ */
#define SPR_CSR_FIELDS 0xE040u          /* the fields that differ: rounding, FTZ, DAZ */
SPR_I void spr_csr(uint32_t v) { __asm__ volatile("" ::: "memory"); _mm_setcsr(v); __asm__ volatile("" ::: "memory"); }

/* ---- local store ---- */
SPR_I V spr_bsw(V a) {
#if defined(__aarch64__)
    return vreinterpretq_u32_u8(vrev32q_u8(vreinterpretq_u8_u32(a)));
#else
    return _mm_shuffle_epi8(a, _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12));
#endif
}
SPR_I V spr_ld(const uint8_t* ls, uint32_t a) {
    return spr_bsw(_mm_loadu_si128((const __m128i*)(ls + (a & 0x3FFF0u))));
}
SPR_I void spr_st(uint8_t* ls, uint32_t a, V v) {
    _mm_storeu_si128((__m128i*)(ls + (a & 0x3FFF0u)), spr_bsw(v));
}
/* scalar word store: fused lq(q) + cwd/cwx(a) + shufb + st(q) */
SPR_I void spr_stw(uint8_t* ls, uint32_t q, uint32_t a, uint32_t val) {
    const uint32_t w = __builtin_bswap32(val);
    memcpy(ls + (q & 0x3FFF0u) + (a & 12u), &w, 4);
}
/* word 0 of "lqd q, then rotqby by sh": the big-endian word at q + (sh & 15); past 12 its end comes from the quadword's
 * start */
SPR_I uint32_t spr_ldw(const uint8_t* ls, uint32_t q, uint32_t sh) {
    const uint8_t* p = ls + (q & 0x3FFF0u);
    const uint32_t n = sh & 15u;
    if (__builtin_expect(n <= 12u, 1)) { uint32_t w; memcpy(&w, p + n, 4); return __builtin_bswap32(w); }
    uint64_t t; uint32_t h;                     /* bytes 8..15, then 0..3 */
    memcpy(&t, p + 8, 8); memcpy(&h, p, 4);
    t = __builtin_bswap64(t); h = __builtin_bswap32(h);
    const uint32_t k = 8u * (n - 12u);          /* 8, 16, 24 bits out of the first bytes */
    return (uint32_t)t << k | h >> (32u - k);
}
/* word k of a quadword load */
SPR_I uint32_t spr_ldk(const uint8_t* ls, uint32_t q, uint32_t k) {
    uint32_t w; memcpy(&w, ls + (q & 0x3FFF0u) + 4u * k, 4);
    return __builtin_bswap32(w);
}

/* ---- byte rotates by a variable count, as a permute of the host lanes ---- */
#define SPR_R(s, h) (char)(((((h) ^ 3) + (s)) & 15) ^ 3)
#define SPR_ROW(s) { SPR_R(s,0), SPR_R(s,1), SPR_R(s,2), SPR_R(s,3), SPR_R(s,4), SPR_R(s,5), SPR_R(s,6), SPR_R(s,7), \
                     SPR_R(s,8), SPR_R(s,9), SPR_R(s,10), SPR_R(s,11), SPR_R(s,12), SPR_R(s,13), SPR_R(s,14), SPR_R(s,15) }
static const _Alignas(16) char spr_rot_tab[16][16] = {
    SPR_ROW(0), SPR_ROW(1), SPR_ROW(2), SPR_ROW(3), SPR_ROW(4), SPR_ROW(5), SPR_ROW(6), SPR_ROW(7),
    SPR_ROW(8), SPR_ROW(9), SPR_ROW(10), SPR_ROW(11), SPR_ROW(12), SPR_ROW(13), SPR_ROW(14), SPR_ROW(15) };
SPR_I V spr_rotqby_n(V a, uint32_t n) {
#if defined(__aarch64__)
    /* spr_rot_tab entries are all in 0..15, so TBL needs no & 0x8F mask */
    return vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(a), vld1q_u8((const uint8_t*)spr_rot_tab[n & 15u])));
#else
    return _mm_shuffle_epi8(a, _mm_load_si128((const __m128i*)spr_rot_tab[n & 15u]));
#endif
}
SPR_I V spr_rotqby(V a, V b) { return spr_rotqby_n(a, spr_w0(b)); }

/* ---- insert a byte/half/word/doubleword: shufb with a mask made by cbd/chd/cwd/cdd for address `a` ---- */
static const _Alignas(16) uint32_t spr_wmask[4][4] = {
    { 0xFFFFFFFFu, 0, 0, 0 }, { 0, 0xFFFFFFFFu, 0, 0 }, { 0, 0, 0xFFFFFFFFu, 0 }, { 0, 0, 0, 0xFFFFFFFFu } };
SPR_I V spr_insw(V val, V old, uint32_t a) {
#if defined(__aarch64__)
    return vbslq_u32(vld1q_u32(spr_wmask[(a >> 2) & 3u]), vdupq_laneq_u32(val, 0), old);
#else
    return _mm_blendv_epi8(old, _mm_shuffle_epi32(val, 0), _mm_load_si128((const __m128i*)spr_wmask[(a >> 2) & 3u]));
#endif
}
SPR_I V spr_insd(V val, V old, uint32_t a) {
    const V k = (a & 8u) ? _mm_setr_epi32(0, 0, -1, -1) : _mm_setr_epi32(-1, -1, 0, 0);
#if defined(__aarch64__)
    return vbslq_u32(k, _mm_shuffle_epi32(val, 0x44), old);
#else
    return _mm_blendv_epi8(old, _mm_shuffle_epi32(val, 0x44), k);
#endif
}

/* ---- single precision ---- */
/* 2 * |r|'s bits, unsigned: FLT_MAX or more is >= SPR_LIM */
#define SPR_LIM 0xFEFFFFFEu
SPR_I V spr_mag(V r) { return _mm_add_epi32(r, r); }
SPR_I V spr_max(V a, V b) { return _mm_max_epu32(a, b); }
SPR_I int spr_bad(V m) {
#if defined(__aarch64__)
    /* the same lane mask from one CMHS, one AND and one ADDV: two instructions and a constant vector fewer */
    return (int)vaddvq_u32(vandq_u32(vcgeq_u32(m, vdupq_n_u32(SPR_LIM)), (uint32x4_t){ 1, 2, 4, 8 }));
#else
    const V k = _mm_set1_epi32((int)SPR_LIM);
    return _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_max_epu32(m, k), m)));
#endif
}
/* the same for a compare's operands: FLT_MAX itself compares as it should, what is beyond it (biased exponent 255) does not */
SPR_I int spr_badc(V m) {
#if defined(__aarch64__)
    return (int)vaddvq_u32(vandq_u32(vcgeq_u32(m, vdupq_n_u32(0xFF000000u)), (uint32x4_t){ 1, 2, 4, 8 }));
#else
    const V k = _mm_set1_epi32((int)0xFF000000u);
    return _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_max_epu32(m, k), m)));
#endif
}
/* boolean any-lane / lane-0 checks: zero vector constants on AArch64 (1 UMAXV + CMP or 1 FMOV + CMP) */
SPR_I int spr_any_bad(V m) {
#if defined(__aarch64__)
    return vmaxvq_u32(m) >= SPR_LIM;
#else
    return spr_bad(m) != 0;
#endif
}
SPR_I int spr_any_badc(V m) {
#if defined(__aarch64__)
    return vmaxvq_u32(m) >= 0xFF000000u;
#else
    return spr_badc(m) != 0;
#endif
}
SPR_I int spr_bad1(V m) {
#if defined(__aarch64__)
    return vgetq_lane_u32(m, 0) >= SPR_LIM;
#else
    return (spr_bad(m) & 1) != 0;
#endif
}
SPR_I int spr_badc1(V m) {
#if defined(__aarch64__)
    return vgetq_lane_u32(m, 0) >= 0xFF000000u;
#else
    return (spr_badc(m) & 1) != 0;
#endif
}
SPR_I V spr_canon(V r) {
#if defined(__aarch64__)
    return vbicq_u32(r, vceqzq_u32(vaddq_u32(r, r)));
#else
    return _mm_andnot_si128(_mm_cmpeq_epi32(_mm_add_epi32(r, r), _mm_setzero_si128()), r);
#endif
}
/* A value the C compiler knows nothing about. It takes floating point for IEEE's, denormals included: x * 1.0 and
 * x - 0.0 as x, x + (y & 496) as x where it sees that the mask leaves nothing, a compare and a select as minps/maxps --
 * and all of them differ here for a denormal pattern, which the SPU's arithmetic reads as zero and its selects and
 * compares leave alone. What it knows of a value comes from constants, from integer operations, from stores it
 * forwards to loads, through branches. So everything a floating point operation reads (spu_regions.py, fvec) and
 * everything it makes (here) goes through this, which is no instruction. */
SPR_I V spr_k(V c) { __asm__("" : SPR_VREG(c)); return c; }
SPR_I V spr_fa(V a, V b) { return spr_k(spr_i(_mm_add_ps(spr_f(a), spr_f(b)))); }
SPR_I V spr_fs(V a, V b) { return spr_k(spr_i(_mm_sub_ps(spr_f(a), spr_f(b)))); }
SPR_I V spr_fm(V a, V b) { return spr_k(spr_i(_mm_mul_ps(spr_f(a), spr_f(b)))); }
SPR_I V spr_fma(V a, V b, V c)  { return spr_k(spr_i(_mm_fmadd_ps(spr_f(a), spr_f(b), spr_f(c)))); }
SPR_I V spr_fms(V a, V b, V c)  { return spr_k(spr_i(_mm_fmsub_ps(spr_f(a), spr_f(b), spr_f(c)))); }
SPR_I V spr_fnms(V a, V b, V c) { return spr_k(spr_i(_mm_fnmadd_ps(spr_f(a), spr_f(b), spr_f(c)))); }
SPR_I V spr_abs(V a) { return _mm_and_si128(a, _mm_set1_epi32(0x7FFFFFFF)); }
SPR_I V spr_fcgt(V a, V b)  { return spr_k(spr_i(_mm_cmpgt_ps(spr_f(a), spr_f(b)))); }
SPR_I V spr_fceq(V a, V b)  { return spr_k(spr_i(_mm_cmpeq_ps(spr_f(a), spr_f(b)))); }
SPR_I V spr_fcmgt(V a, V b) { return spr_k(spr_i(_mm_cmpgt_ps(spr_f(spr_abs(a)), spr_f(spr_abs(b))))); }
SPR_I V spr_fcmeq(V a, V b) { return spr_k(spr_i(_mm_cmpeq_ps(spr_f(spr_abs(a)), spr_f(spr_abs(b))))); }
/* the exact forms, any operand: the host's result where it is in range, integers in the other lanes */
#define SPR_X2(name, expr) SPR_XCOLD V spr_x_##name(V a_, V b_) { const V f = spr_##name(a_, b_); const int m = spr_bad(spr_mag(f)); \
    if (!m) return f; \
    const u128 a = spr_u(a_), b = spr_u(b_); u128 r = spr_u(f); \
    for (int i = 0; i < 4; i++) if (m >> i & 1) { const uint32_t x = a._u32[i], y = b._u32[i]; r._u32[i] = (expr); } return spr_v(r); }
#define SPR_X3(name, expr) SPR_XCOLD V spr_x_##name(V a_, V b_, V c_) { const V f = spr_##name(a_, b_, c_); const int m = spr_bad(spr_mag(f)); \
    if (!m) return f; \
    const u128 a = spr_u(a_), b = spr_u(b_), c = spr_u(c_); u128 r = spr_u(f); \
    for (int i = 0; i < 4; i++) if (m >> i & 1) { const uint32_t x = a._u32[i], y = b._u32[i], z = c._u32[i]; r._u32[i] = (expr); } return spr_v(r); }
#define SPR_XC(name, expr) SPR_XCOLD V spr_x_##name(V a_, V b_) { const int m = spr_badc(spr_max(spr_mag(a_), spr_mag(b_))); const V f = spr_##name(a_, b_); \
    if (!m) return f; \
    const u128 a = spr_u(a_), b = spr_u(b_); u128 r = spr_u(f); \
    for (int i = 0; i < 4; i++) if (m >> i & 1) { const uint32_t x = a._u32[i], y = b._u32[i]; r._u32[i] = (expr); } return spr_v(r); }
/* A sum of two terms more than 26 binades apart is the larger one (same signs), or the next value toward zero from it
 * (the exact sum lies between the two, and truncation takes the lower). */
SPR_I uint32_t spr_sum_lane(uint32_t x, uint32_t y) {
    const uint32_t ex = (x >> 23) & 0xFFu, ey = (y >> 23) & 0xFFu;
    if (ex > ey + 26u && ey) return x - ((x ^ y) >> 31);
    if (ey > ex + 26u && ex) return y - ((x ^ y) >> 31);
    return spu__fa_lane(x, y);
}
SPR_X2(fa, spr_sum_lane(x, y))
SPR_X2(fs, spr_sum_lane(x, y ^ 0x80000000u))
SPR_X2(fm, spu__fm_lane(x, y))
SPR_X3(fma,  spu__fma_lane(x, y, z, 0, 0))
SPR_X3(fms,  spu__fma_lane(x, y, z, 0, 0x80000000u))
SPR_X3(fnms, spu__fma_lane(x, y, z, 0x80000000u, 0))
SPR_XC(fcgt,  spu__sf_key(x) >  spu__sf_key(y) ? 0xFFFFFFFFu : 0u)
SPR_XC(fceq,  spu__sf_key(x) == spu__sf_key(y) ? 0xFFFFFFFFu : 0u)
SPR_XC(fcmgt, spu__sf_mag(x) >  spu__sf_mag(y) ? 0xFFFFFFFFu : 0u)
SPR_XC(fcmeq, spu__sf_mag(x) == spu__sf_mag(y) ? 0xFFFFFFFFu : 0u)

/* in a stretch that is computed again: each operation checked by itself, the exact form only where it is needed */
#define SPR_R2(n) SPR_I V spr_r_##n(V a, V b) { const V r = spr_##n(a, b); return SPR_UNLIKELY(spr_any_bad(spr_mag(r))) ? spr_k(spr_x_##n(a, b)) : r; }
#define SPR_R3(n) SPR_I V spr_r_##n(V a, V b, V c) { const V r = spr_##n(a, b, c); return SPR_UNLIKELY(spr_any_bad(spr_mag(r))) ? spr_k(spr_x_##n(a, b, c)) : r; }
#define SPR_RC(n) SPR_I V spr_r_##n(V a, V b) { return SPR_UNLIKELY(spr_any_badc(spr_max(spr_mag(a), spr_mag(b)))) ? spr_k(spr_x_##n(a, b)) : spr_##n(a, b); }
SPR_R2(fa) SPR_R2(fs) SPR_R2(fm) SPR_R3(fma) SPR_R3(fms) SPR_R3(fnms) SPR_RC(fcgt) SPR_RC(fceq) SPR_RC(fcmgt) SPR_RC(fcmeq)

/* ---- everything else: spu_helpers.h, which does not depend on the rounding mode ---- */
#define SPR_H1(n) SPR_I V spr_##n(V a) { return spr_v(spu_##n(spr_u(a))); }
#define SPR_H2(n) SPR_I V spr_##n(V a, V b) { return spr_v(spu_##n(spr_u(a), spr_u(b))); }
#define SPR_H3(n) SPR_I V spr_##n(V a, V b, V c) { return spr_v(spu_##n(spr_u(a), spr_u(b), spr_u(c))); }
#define SPR_HI(n) SPR_I V spr_##n(V a, int i) { return spr_v(spu_##n(spr_u(a), i)); }
#define SPR_HK(n) SPR_I V spr_##n(int i) { return spr_v(spu_##n(i)); }
SPR_HK(il) SPR_HK(ila) SPR_HK(ilh) SPR_HK(ilhu) SPR_HK(fsmbi)
SPR_HI(iohl)
SPR_H3(addx) SPR_H3(bgx) SPR_H3(sfx) SPR_H3(cgx) SPR_H3(mpya) SPR_H3(mpyhha) SPR_H3(mpyhhau)
SPR_I V spr_a(V a, V b)  { return _mm_add_epi32(a, b); }
SPR_I V spr_sf(V a, V b) { return _mm_sub_epi32(b, a); }
SPR_I V spr_and(V a, V b) { return _mm_and_si128(a, b); }
SPR_I V spr_or(V a, V b)  { return _mm_or_si128(a, b); }
SPR_I V spr_xor(V a, V b) { return _mm_xor_si128(a, b); }
SPR_I V spr_not(V a) {
#if defined(__aarch64__)
    return vmvnq_u32(a);
#else
    return _mm_xor_si128(a, _mm_set1_epi32(-1));
#endif
}
SPR_I V spr_nor(V a, V b) { return spr_not(_mm_or_si128(a, b)); }
SPR_I V spr_nand(V a, V b) { return spr_not(_mm_and_si128(a, b)); }
SPR_I V spr_andc(V a, V b) { return _mm_andnot_si128(b, a); }
SPR_I V spr_orc(V a, V b)  {
#if defined(__aarch64__)
    return vornq_u32(a, b);
#else
    return _mm_or_si128(a, spr_not(b));
#endif
}
SPR_I V spr_eqv(V a, V b)  { return spr_not(_mm_xor_si128(a, b)); }
SPR_I V spr_ceq(V a, V b)  { return _mm_cmpeq_epi32(a, b); }
SPR_I V spr_cgt(V a, V b)  { return _mm_cmpgt_epi32(a, b); }
SPR_I V spr_clgt(V a, V b) {
#if defined(__aarch64__)
    return vcgtq_u32(a, b);
#else
    const V k = _mm_set1_epi32((int)0x80000000u);
    return _mm_cmpgt_epi32(_mm_xor_si128(a, k), _mm_xor_si128(b, k));
#endif
}
SPR_I V spr_ai(V a, int i)   { return _mm_add_epi32(a, _mm_set1_epi32(i)); }
SPR_I V spr_sfi(V a, int i)  { return _mm_sub_epi32(_mm_set1_epi32(i), a); }
SPR_I V spr_andi(V a, int i) { return _mm_and_si128(a, _mm_set1_epi32(i)); }
SPR_I V spr_ori(V a, int i)  { return _mm_or_si128(a, _mm_set1_epi32(i)); }
SPR_I V spr_xori(V a, int i) { return _mm_xor_si128(a, _mm_set1_epi32(i)); }
SPR_I V spr_ceqi(V a, int i) { return _mm_cmpeq_epi32(a, _mm_set1_epi32(i)); }
SPR_I V spr_cgti(V a, int i) { return _mm_cmpgt_epi32(a, _mm_set1_epi32(i)); }
SPR_I V spr_clgti(V a, int i) { return spr_clgt(a, _mm_set1_epi32(i)); }
SPR_I V spr_shli(V a, int i) { i &= 0x3F; return i > 31 ? _mm_setzero_si128() : _mm_slli_epi32(a, i); }
SPR_I V spr_rotmi(V a, int i) { i = (0 - i) & 0x3F; return i > 31 ? _mm_setzero_si128() : _mm_srli_epi32(a, i); }
SPR_I V spr_rotmai(V a, int i) { i = (0 - i) & 0x3F; return _mm_srai_epi32(a, i > 31 ? 31 : i); }
SPR_I V spr_roti(V a, int i) { i &= 31; return i ? _mm_or_si128(_mm_slli_epi32(a, i), _mm_srli_epi32(a, 32 - i)) : a; }
SPR_I V spr_selb(V a, V b, V c) {
#if defined(__aarch64__)
    return vbslq_u32(c, b, a);
#else
    return _mm_or_si128(_mm_andnot_si128(c, a), _mm_and_si128(c, b));
#endif
}
/* selb with a mask whose lanes are all ones or all zeros (a compare's result) */
SPR_I V spr_selw(V a, V b, V c) {
#if defined(__aarch64__)
    return vbslq_u32(c, b, a);
#else
    return spr_i(_mm_blendv_ps(spr_f(a), spr_f(b), spr_f(c)));
#endif
}
SPR_I V spr_mpy(V a, V b) {
#if defined(__aarch64__)
    return vreinterpretq_u32_s32(vmull_s16(vmovn_s32(vreinterpretq_s32_u32(a)), vmovn_s32(vreinterpretq_s32_u32(b))));
#else
    return _mm_madd_epi16(_mm_and_si128(a, _mm_set1_epi32(0xFFFF)), b);
#endif
}
SPR_I V spr_mpyu(V a, V b) {
#if defined(__aarch64__)
    return vmull_u16(vmovn_u32(a), vmovn_u32(b));
#else
    const V k = _mm_set1_epi32(0xFFFF); return _mm_mullo_epi32(_mm_and_si128(a, k), _mm_and_si128(b, k));
#endif
}
SPR_I V spr_mpyh(V a, V b) {
#if defined(__aarch64__)
    return vshlq_n_u32(vreinterpretq_u32_s32(vmull_s16(vshrn_n_s32(vreinterpretq_s32_u32(a), 16), vmovn_s32(vreinterpretq_s32_u32(b)))), 16);
#else
    return _mm_slli_epi32(_mm_mullo_epi16(_mm_srli_epi32(a, 16), b), 16);
#endif
}
SPR_I V spr_mpyi(V a, int i) {
#if defined(__aarch64__)
    return vreinterpretq_u32_s32(vmull_s16(vmovn_s32(vreinterpretq_s32_u32(a)), vdup_n_s16((int16_t)i)));
#else
    return _mm_madd_epi16(_mm_and_si128(a, _mm_set1_epi32(0xFFFF)), _mm_set1_epi32(i & 0xFFFF));
#endif
}
SPR_I V spr_mpyui(V a, int i) {
#if defined(__aarch64__)
    return vmull_u16(vmovn_u32(a), vdup_n_u16((uint16_t)i));
#else
    return _mm_mullo_epi32(_mm_and_si128(a, _mm_set1_epi32(0xFFFF)), _mm_set1_epi32(i & 0xFFFF));
#endif
}
SPR_I V spr_xsbh(V a) {
#if defined(__aarch64__)
    return vreinterpretq_u32_s16(vshrq_n_s16(vshlq_n_s16(vreinterpretq_s16_u32(a), 8), 8));
#else
    return _mm_srai_epi16(_mm_slli_epi16(a, 8), 8);
#endif
}
SPR_I V spr_xshw(V a) {
#if defined(__aarch64__)
    return vreinterpretq_u32_s32(vshrq_n_s32(vshlq_n_s32(vreinterpretq_s32_u32(a), 16), 16));
#else
    return _mm_srai_epi32(_mm_slli_epi32(a, 16), 16);
#endif
}
SPR_I V spr_ah(V a, V b)  { return _mm_add_epi16(a, b); }
SPR_I V spr_sfh(V a, V b) { return _mm_sub_epi16(b, a); }
SPR_I V spr_ahi(V a, int i) { return _mm_add_epi16(a, _mm_set1_epi16((short)i)); }
SPR_I V spr_ceqb(V a, V b) { return _mm_cmpeq_epi8(a, b); }
SPR_I V spr_ceqh(V a, V b) { return _mm_cmpeq_epi16(a, b); }
SPR_I V spr_ceqbi(V a, int i) { return _mm_cmpeq_epi8(a, _mm_set1_epi8((char)i)); }
SPR_I V spr_ceqhi(V a, int i) { return _mm_cmpeq_epi16(a, _mm_set1_epi16((short)i)); }
#if defined(__aarch64__)
SPR_I V spr_cgth(V a, V b)   { return vreinterpretq_u32_u16(vcgtq_s16(vreinterpretq_s16_u32(a), vreinterpretq_s16_u32(b))); }
SPR_I V spr_cgtb(V a, V b)   { return vreinterpretq_u32_u8(vcgtq_s8(vreinterpretq_s8_u32(a), vreinterpretq_s8_u32(b))); }
SPR_I V spr_clgth(V a, V b)  { return vreinterpretq_u32_u16(vcgtq_u16(vreinterpretq_u16_u32(a), vreinterpretq_u16_u32(b))); }
SPR_I V spr_clgtb(V a, V b)  { return vreinterpretq_u32_u8(vcgtq_u8(vreinterpretq_u8_u32(a), vreinterpretq_u8_u32(b))); }
SPR_I V spr_cgthi(V a, int i){ return vreinterpretq_u32_u16(vcgtq_s16(vreinterpretq_s16_u32(a), vdupq_n_s16((int16_t)i))); }
SPR_I V spr_cgtbi(V a, int i){ return vreinterpretq_u32_u8(vcgtq_s8(vreinterpretq_s8_u32(a), vdupq_n_s8((int8_t)i))); }
SPR_I V spr_clgthi(V a, int i){ return vreinterpretq_u32_u16(vcgtq_u16(vreinterpretq_u16_u32(a), vdupq_n_u16((uint16_t)i))); }
SPR_I V spr_clgtbi(V a, int i){ return vreinterpretq_u32_u8(vcgtq_u8(vreinterpretq_u8_u32(a), vdupq_n_u8((uint8_t)i))); }
SPR_I V spr_andhi(V a, int i){ return vandq_u32(a, vdupq_n_u32((uint32_t)(uint16_t)i * 0x00010001u)); }
SPR_I V spr_andbi(V a, int i){ return vandq_u32(a, vdupq_n_u32((uint32_t)(uint8_t)i * 0x01010101u)); }
SPR_I V spr_orhi(V a, int i) { return vorrq_u32(a, vdupq_n_u32((uint32_t)(uint16_t)i * 0x00010001u)); }
SPR_I V spr_orbi(V a, int i) { return vorrq_u32(a, vdupq_n_u32((uint32_t)(uint8_t)i * 0x01010101u)); }
SPR_I V spr_xorhi(V a, int i){ return veorq_u32(a, vdupq_n_u32((uint32_t)(uint16_t)i * 0x00010001u)); }
SPR_I V spr_xorbi(V a, int i){ return veorq_u32(a, vdupq_n_u32((uint32_t)(uint8_t)i * 0x01010101u)); }
SPR_I V spr_sfhi(V a, int i) { return vreinterpretq_u32_u16(vsubq_u16(vdupq_n_u16((uint16_t)i), vreinterpretq_u16_u32(a))); }
SPR_I V spr_mpyhh(V a, V b)  { return vreinterpretq_u32_s32(vmull_s16(vshrn_n_s32(vreinterpretq_s32_u32(a), 16), vshrn_n_s32(vreinterpretq_s32_u32(b), 16))); }
SPR_I V spr_mpyhhu(V a, V b) { return vmull_u16(vshrn_n_u32(a, 16), vshrn_n_u32(b, 16)); }
SPR_I V spr_absdb(V a, V b)  { return vreinterpretq_u32_u8(vabdq_u8(vreinterpretq_u8_u32(a), vreinterpretq_u8_u32(b))); }
SPR_I V spr_avgb(V a, V b)   { return vreinterpretq_u32_u8(vrhaddq_u8(vreinterpretq_u8_u32(a), vreinterpretq_u8_u32(b))); }
SPR_I V spr_clz(V a)         { return vclzq_u32(a); }
SPR_I V spr_cntb(V a)        { return vreinterpretq_u32_u8(vcntq_u8(vreinterpretq_u8_u32(a))); }
SPR_I V spr_gb(V a) {
    const uint32x4_t b = vsubq_u32(vdupq_n_u32(0u), vandq_u32(a, vdupq_n_u32(1u)));
    const uint32_t m = vaddvq_u32(vandq_u32(b, (uint32x4_t){ 8u, 4u, 2u, 1u }));
    return vsetq_lane_u32(m, vdupq_n_u32(0u), 0);
}
SPR_I V spr_fsm(V a) { return vtstq_u32(vdupq_laneq_u32(a, 0), (uint32x4_t){ 8u, 4u, 2u, 1u }); }
SPR_I V spr_shl(V a, V b)    { return vshlq_u32(a, vreinterpretq_s32_u32(vandq_u32(b, vdupq_n_u32(0x3Fu)))); }
SPR_I V spr_rotm(V a, V b)   { return vshlq_u32(a, vnegq_s32(vreinterpretq_s32_u32(vandq_u32(vsubq_u32(vdupq_n_u32(0u), b), vdupq_n_u32(0x3Fu))))); }
SPR_I V spr_rotma(V a, V b)  { return vreinterpretq_u32_s32(vshlq_s32(vreinterpretq_s32_u32(a), vnegq_s32(vreinterpretq_s32_u32(vandq_u32(vsubq_u32(vdupq_n_u32(0u), b), vdupq_n_u32(0x3Fu)))))); }
/* Under SPR_CSR_RZ (FPCR = FZ | RZ), AArch64 SCVTF/UCVTF matches SPU csflt/cuflt bit-for-bit for i8 in [123..155]
 * (0..32 fractional bits) and [156..173] (exact power-of-two scale, never overflows or underflows). */
SPR_I V spr_csflt(V a, int i8) {
    const int k = i8 & 0xFF;
    if (__builtin_constant_p(i8) && k == 155)
        return vreinterpretq_u32_f32(vcvtq_f32_s32(vreinterpretq_s32_u32(a)));
    if (__builtin_constant_p(i8) && k >= 123 && k <= 173) {
        const float32x4_t f = vcvtq_f32_s32(vreinterpretq_s32_u32(a));
        return vreinterpretq_u32_f32(vmulq_f32(f, vreinterpretq_f32_u32(vdupq_n_u32((uint32_t)(127 + (k - 155)) << 23))));
    }
    return spr_v(spu_csflt(spr_u(a), i8));
}
SPR_I V spr_cuflt(V a, int i8) {
    const int k = i8 & 0xFF;
    if (__builtin_constant_p(i8) && k == 155)
        return vreinterpretq_u32_f32(vcvtq_f32_u32(a));
    if (__builtin_constant_p(i8) && k >= 123 && k <= 173) {
        const float32x4_t f = vcvtq_f32_u32(a);
        return vreinterpretq_u32_f32(vmulq_f32(f, vreinterpretq_f32_u32(vdupq_n_u32((uint32_t)(127 + (k - 155)) << 23))));
    }
    return spr_v(spu_cuflt(spr_u(a), i8));
}
/* Under SPR_CSR_RZ (FPCR = FZ | RZ), AArch64 FCVTZS/FCVTZU matches SPU cflts/cfltu bit-for-bit
 * for all finite floats (exp in 0..254) and i8 in [46..255]: subnormals flush to 0, overflow under
 * RZ saturates to +/-FLT_MAX which FCVTZS/FCVTZU saturates identically to SPU. Exp-255 falls back. */
SPR_I V spr_cflts(V a, int i8) {
    const int k = i8 & 0xFF;
    if (__builtin_constant_p(i8) && k >= 46) {
        if (!SPR_UNLIKELY(spr_any_badc(spr_mag(a)))) {
            float32x4_t f = vreinterpretq_f32_u32(a);
            if (k != 173)
                f = vmulq_f32(f, vreinterpretq_f32_u32(vdupq_n_u32((uint32_t)(127 + (173 - k)) << 23)));
            return vreinterpretq_u32_s32(vcvtq_s32_f32(f));
        }
    }
    return spr_v(spu_cflts_exact(spr_u(a), i8));
}
SPR_I V spr_cfltu(V a, int i8) {
    const int k = i8 & 0xFF;
    if (__builtin_constant_p(i8) && k >= 46) {
        if (!SPR_UNLIKELY(spr_any_badc(spr_mag(a)))) {
            float32x4_t f = vreinterpretq_f32_u32(a);
            if (k != 173)
                f = vmulq_f32(f, vreinterpretq_f32_u32(vdupq_n_u32((uint32_t)(127 + (173 - k)) << 23)));
            return vcvtq_u32_f32(f);
        }
    }
    return spr_v(spu_cfltu_exact(spr_u(a), i8));
}
/* Pure-NEON frest / frsqest / fi (zero GPR roundtrips, zero scalar lane loads, bit-exact for all 2^32) */
static const uint8_t spr_frest_b0[32] = {
    0xE0, 0xA6, 0x72, 0x40, 0x12, 0xEA, 0xC4, 0xA0, 0x7E, 0x62, 0x44, 0x2A, 0x12, 0xFA, 0xE4, 0xD2,
    0xBE, 0xAC, 0x9A, 0x8E, 0x76, 0x76, 0x5A, 0x5A, 0x43, 0x43, 0x2D, 0x2D, 0x1A, 0x1A, 0x07, 0x07
};
static const uint8_t spr_frest_b1[32] = {
    0xFB, 0x87, 0xEF, 0x8B, 0x8B, 0x3A, 0x92, 0x4A, 0xCA, 0x92, 0x0A, 0xD6, 0x2E, 0xFD, 0x15, 0xF1,
    0xA9, 0x85, 0xD5, 0xBD, 0x85, 0x85, 0xAD, 0xAD, 0x45, 0x45, 0x39, 0x39, 0x85, 0x85, 0x1D, 0x1D
};
static const uint8_t spr_frest_b2[32] = {
    0x7F, 0x7F, 0x70, 0x70, 0x63, 0x63, 0x57, 0x57, 0x4C, 0x4C, 0x43, 0x42, 0x3A, 0x39, 0x32, 0x31,
    0x2A, 0x2A, 0x23, 0x23, 0x1D, 0x1D, 0x17, 0x17, 0x12, 0x12, 0x0D, 0x0D, 0x08, 0x08, 0x04, 0x04
};
static const uint8_t spr_frsq_b0[64] = {
    0x60, 0x54, 0x3D, 0x3D, 0x23, 0x23, 0x0D, 0x0D, 0xF9, 0xF9, 0xE9, 0xE9, 0xD9, 0xD9, 0xCB, 0xCB,
    0xC0, 0xC0, 0xB3, 0xB3, 0xAA, 0xAA, 0xA1, 0xA1, 0x98, 0x98, 0x91, 0x91, 0x89, 0x89, 0x83, 0x83,
    0xF4, 0xDE, 0xC8, 0xBA, 0x9C, 0x9C, 0x7C, 0x7C, 0x61, 0x61, 0x49, 0x49, 0x33, 0x33, 0x1F, 0x1F,
    0x0F, 0x0F, 0xFE, 0xFE, 0xF0, 0xF0, 0xE4, 0xE4, 0xD7, 0xD7, 0xCC, 0xCC, 0xC3, 0xC3, 0xBA, 0xBA
};
static const uint8_t spr_frsq_b1[64] = {
    0x01, 0xE9, 0x99, 0x99, 0xA5, 0xA5, 0x19, 0x19, 0xE4, 0xE4, 0x00, 0x00, 0x5C, 0x5C, 0xF8, 0xF8,
    0xCC, 0xCC, 0xCC, 0xCC, 0x00, 0x00, 0x58, 0x58, 0xD4, 0xD4, 0x74, 0x74, 0x30, 0x30, 0x0C, 0x0C,
    0xFD, 0xD1, 0x59, 0x3D, 0x55, 0x55, 0xE5, 0xE5, 0xF5, 0xF5, 0x71, 0x71, 0x4D, 0x4D, 0x81, 0x81,
    0x05, 0x05, 0xC8, 0xC8, 0xD0, 0xD0, 0x10, 0x10, 0x80, 0x80, 0x24, 0x24, 0xF4, 0xF4, 0xE8, 0xE8
};
static const uint8_t spr_frsq_b2[64] = {
    0x35, 0x34, 0x2F, 0x2F, 0x2A, 0x2A, 0x26, 0x26, 0x21, 0x21, 0x1E, 0x1E, 0x1A, 0x1A, 0x16, 0x16,
    0x13, 0x13, 0x10, 0x10, 0x0E, 0x0E, 0x0B, 0x0B, 0x08, 0x08, 0x06, 0x06, 0x04, 0x04, 0x02, 0x02,
    0x7F, 0x7F, 0x78, 0x78, 0x71, 0x71, 0x6A, 0x6A, 0x64, 0x64, 0x5F, 0x5F, 0x5A, 0x5A, 0x55, 0x55,
    0x51, 0x51, 0x4C, 0x4C, 0x48, 0x48, 0x45, 0x45, 0x41, 0x41, 0x3E, 0x3E, 0x3A, 0x3A, 0x37, 0x37
};
SPR_I V spr_frest(V a) {
    const uint32x4_t sg = vandq_u32(a, vdupq_n_u32(0x80000000u));
    const uint32x4_t e  = vandq_u32(vshrq_n_u32(a, 23), vdupq_n_u32(0xFFu));
    const uint32x4_t re = vbslq_u32(vceqzq_u32(e), vdupq_n_u32(255u), vqsubq_u32(vdupq_n_u32(253u), e));
    const uint8x16_t ib = vreinterpretq_u8_u32(vorrq_u32(vandq_u32(vshrq_n_u32(a, 18), vdupq_n_u32(0x1Fu)), vdupq_n_u32(0xFFFFFF00u)));
    uint32x4_t fr = vreinterpretq_u32_u8(vqtbl2q_u8(vld1q_u8_x2(spr_frest_b0), ib));
    fr = vsliq_n_u32(fr, vreinterpretq_u32_u8(vqtbl2q_u8(vld1q_u8_x2(spr_frest_b1), ib)), 8);
    fr = vsliq_n_u32(fr, vreinterpretq_u32_u8(vqtbl2q_u8(vld1q_u8_x2(spr_frest_b2), ib)), 16);
    return vorrq_u32(sg, vorrq_u32(vshlq_n_u32(re, 23), fr));
}
SPR_I V spr_frsqest(V a) {
    const uint32x4_t e  = vandq_u32(vshrq_n_u32(a, 23), vdupq_n_u32(0xFFu));
    uint32x4_t re = vsubq_u32(vdupq_n_u32(190u), vshrq_n_u32(vaddq_u32(e, vdupq_n_u32(1u)), 1));
    re = vbslq_u32(vceqzq_u32(e), vdupq_n_u32(0xFFu), re);
    const uint8x16_t ib = vreinterpretq_u8_u32(vorrq_u32(vandq_u32(vshrq_n_u32(a, 18), vdupq_n_u32(0x3Fu)), vdupq_n_u32(0xFFFFFF00u)));
    uint32x4_t fr = vreinterpretq_u32_u8(vqtbl4q_u8(vld1q_u8_x4(spr_frsq_b0), ib));
    fr = vsliq_n_u32(fr, vreinterpretq_u32_u8(vqtbl4q_u8(vld1q_u8_x4(spr_frsq_b1), ib)), 8);
    fr = vsliq_n_u32(fr, vreinterpretq_u32_u8(vqtbl4q_u8(vld1q_u8_x4(spr_frsq_b2), ib)), 16);
    return vorrq_u32(vshlq_n_u32(re, 23), fr);
}
SPR_I V spr_fi(V a, V b) {
    const uint32x4_t y    = vandq_u32(a, vdupq_n_u32(0x7FFFFu));
    const uint32x4_t hi   = vshlq_n_u32(vandq_u32(vshrq_n_u32(b, 10), vdupq_n_u32(0x1FFFu)), 19);
    const uint32x4_t p    = vmulq_u32(vandq_u32(b, vdupq_n_u32(0x3FFu)), y);
    const uint32x4_t d    = vsubq_u32(hi, p);
    const uint32x4_t brw  = vcltq_u32(hi, p);
    const uint32x4_t frac = vandq_u32(vbslq_u32(brw, vshrq_n_u32(d, 8), vshrq_n_u32(d, 9)), vdupq_n_u32(0x7FFFFFu));
    const uint32x4_t e    = vandq_u32(vshrq_n_u32(b, 23), vdupq_n_u32(0xFFu));
    const uint32x4_t e2   = vaddq_u32(e, brw);
    const uint32x4_t zero = vorrq_u32(vceqzq_u32(e), vceqzq_u32(e2));
    return vbicq_u32(vorrq_u32(vandq_u32(b, vdupq_n_u32(0x80000000u)), vorrq_u32(vshlq_n_u32(e2, 23), frac)), zero);
}
/* Lean direct-NEON shufb (vbic 0x60 maps >=0x80 out-of-range so tbl2 zeros automatically; 5 fewer ops) */
SPR_I V spr_shufb(V a, V b, V c) {
    uint8x16x2_t t;
    t.val[0] = vrev32q_u8(vreinterpretq_u8_u32(a));
    t.val[1] = vrev32q_u8(vreinterpretq_u8_u32(b));
    const uint8x16_t p  = vrev32q_u8(vreinterpretq_u8_u32(c));
    const uint8x16_t r  = vqtbl2q_u8(t, vbicq_u8(p, vdupq_n_u8(0x60u)));
    const uint8x16_t c0 = vcgeq_u8(p, vdupq_n_u8(0xC0u));
    const uint8x16_t e0 = vcgeq_u8(p, vdupq_n_u8(0xE0u));
    const uint8x16_t fl = vbicq_u8(c0, vandq_u8(e0, vdupq_n_u8(0x7Fu)));
    return vreinterpretq_u32_u8(vrev32q_u8(vorrq_u8(r, fl)));
}
/* Single-source shufb(a, a, c): 1-cycle vqtbl1q_u8 + single vrev32 */
SPR_I V spr_shufb1(V a, V c) {
    const uint8x16_t t  = vrev32q_u8(vreinterpretq_u8_u32(a));
    const uint8x16_t p  = vrev32q_u8(vreinterpretq_u8_u32(c));
    const uint8x16_t r  = vqtbl1q_u8(t, vbicq_u8(p, vdupq_n_u8(0x70u)));
    const uint8x16_t c0 = vcgeq_u8(p, vdupq_n_u8(0xC0u));
    const uint8x16_t e0 = vcgeq_u8(p, vdupq_n_u8(0xE0u));
    const uint8x16_t fl = vbicq_u8(c0, vandq_u8(e0, vdupq_n_u8(0x7Fu)));
    return vreinterpretq_u32_u8(vrev32q_u8(vorrq_u8(r, fl)));
}
/* 1-cycle table loads for cbd / chd / cwd / cdd and cbx / chx / cwx / cdx */
static const uint32_t spr_cwd_tbl[4][4] = {
    { 0x00010203u, 0x14151617u, 0x18191A1Bu, 0x1C1D1E1Fu },
    { 0x10111213u, 0x00010203u, 0x18191A1Bu, 0x1C1D1E1Fu },
    { 0x10111213u, 0x14151617u, 0x00010203u, 0x1C1D1E1Fu },
    { 0x10111213u, 0x14151617u, 0x18191A1Bu, 0x00010203u }
};
static const uint32_t spr_cdd_tbl[2][4] = {
    { 0x00010203u, 0x04050607u, 0x18191A1Bu, 0x1C1D1E1Fu },
    { 0x10111213u, 0x14151617u, 0x00010203u, 0x04050607u }
};
static const uint32_t spr_chd_tbl[8][4] = {
    { 0x02031213u, 0x14151617u, 0x18191A1Bu, 0x1C1D1E1Fu },
    { 0x10110203u, 0x14151617u, 0x18191A1Bu, 0x1C1D1E1Fu },
    { 0x10111213u, 0x02031617u, 0x18191A1Bu, 0x1C1D1E1Fu },
    { 0x10111213u, 0x14150203u, 0x18191A1Bu, 0x1C1D1E1Fu },
    { 0x10111213u, 0x14151617u, 0x02031A1Bu, 0x1C1D1E1Fu },
    { 0x10111213u, 0x14151617u, 0x18190203u, 0x1C1D1E1Fu },
    { 0x10111213u, 0x14151617u, 0x18191A1Bu, 0x02031E1Fu },
    { 0x10111213u, 0x14151617u, 0x18191A1Bu, 0x1C1D0203u }
};
static const uint32_t spr_cbd_tbl[16][4] = {
    { 0x03111213u, 0x14151617u, 0x18191A1Bu, 0x1C1D1E1Fu },
    { 0x10031213u, 0x14151617u, 0x18191A1Bu, 0x1C1D1E1Fu },
    { 0x10110313u, 0x14151617u, 0x18191A1Bu, 0x1C1D1E1Fu },
    { 0x10111203u, 0x14151617u, 0x18191A1Bu, 0x1C1D1E1Fu },
    { 0x10111213u, 0x03151617u, 0x18191A1Bu, 0x1C1D1E1Fu },
    { 0x10111213u, 0x14031617u, 0x18191A1Bu, 0x1C1D1E1Fu },
    { 0x10111213u, 0x14150317u, 0x18191A1Bu, 0x1C1D1E1Fu },
    { 0x10111213u, 0x14151603u, 0x18191A1Bu, 0x1C1D1E1Fu },
    { 0x10111213u, 0x14151617u, 0x03191A1Bu, 0x1C1D1E1Fu },
    { 0x10111213u, 0x14151617u, 0x18031A1Bu, 0x1C1D1E1Fu },
    { 0x10111213u, 0x14151617u, 0x1819031Bu, 0x1C1D1E1Fu },
    { 0x10111213u, 0x14151617u, 0x18191A03u, 0x1C1D1E1Fu },
    { 0x10111213u, 0x14151617u, 0x18191A1Bu, 0x031D1E1Fu },
    { 0x10111213u, 0x14151617u, 0x18191A1Bu, 0x1C031E1Fu },
    { 0x10111213u, 0x14151617u, 0x18191A1Bu, 0x1C1D031Fu },
    { 0x10111213u, 0x14151617u, 0x18191A1Bu, 0x1C1D1E03u }
};
SPR_I V spr_cwd(V a, int i) { return vld1q_u32(spr_cwd_tbl[((vgetq_lane_u32(a, 0) + (uint32_t)i) >> 2) & 3u]); }
SPR_I V spr_cdd(V a, int i) { return vld1q_u32(spr_cdd_tbl[((vgetq_lane_u32(a, 0) + (uint32_t)i) >> 3) & 1u]); }
SPR_I V spr_chd(V a, int i) { return vld1q_u32(spr_chd_tbl[((vgetq_lane_u32(a, 0) + (uint32_t)i) >> 1) & 7u]); }
SPR_I V spr_cbd(V a, int i) { return vld1q_u32(spr_cbd_tbl[(vgetq_lane_u32(a, 0) + (uint32_t)i) & 15u]); }
SPR_I V spr_cwx(V a, V b)   { return vld1q_u32(spr_cwd_tbl[((vgetq_lane_u32(a, 0) + vgetq_lane_u32(b, 0)) >> 2) & 3u]); }
SPR_I V spr_cdx(V a, V b)   { return vld1q_u32(spr_cdd_tbl[((vgetq_lane_u32(a, 0) + vgetq_lane_u32(b, 0)) >> 3) & 1u]); }
SPR_I V spr_chx(V a, V b)   { return vld1q_u32(spr_chd_tbl[((vgetq_lane_u32(a, 0) + vgetq_lane_u32(b, 0)) >> 1) & 7u]); }
SPR_I V spr_cbx(V a, V b)   { return vld1q_u32(spr_cbd_tbl[(vgetq_lane_u32(a, 0) + vgetq_lane_u32(b, 0)) & 15u]); }
/* Direct-NEON quadword byte shifts/rotates & halfword shifts */
static const uint8_t spr_iota_u8[16] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
SPR_I V spr_rotqbyi(V a, int i) {
    const uint32_t n = (uint32_t)i & 15u;
    if (n == 0u) return a;
    if (n == 4u) return vextq_u32(a, a, 1);
    if (n == 8u) return vextq_u32(a, a, 2);
    if (n == 12u) return vextq_u32(a, a, 3);
    const uint8x16_t b = vrev32q_u8(vreinterpretq_u8_u32(a));
    return vreinterpretq_u32_u8(vrev32q_u8(vqtbl1q_u8(b, vandq_u8(vaddq_u8(vld1q_u8(spr_iota_u8), vdupq_n_u8((uint8_t)n)), vdupq_n_u8(15u)))));
}
SPR_I V spr_shlqbyi(V a, int i) {
    const uint32_t n = (uint32_t)i & 31u;
    if (n == 0u) return a;
    if (n >= 16u) return vdupq_n_u32(0u);
    if (n == 4u) return vextq_u32(a, vdupq_n_u32(0u), 1);
    if (n == 8u) return vextq_u32(a, vdupq_n_u32(0u), 2);
    if (n == 12u) return vextq_u32(a, vdupq_n_u32(0u), 3);
    const uint8x16_t b = vrev32q_u8(vreinterpretq_u8_u32(a));
    return vreinterpretq_u32_u8(vrev32q_u8(vqtbl1q_u8(b, vaddq_u8(vld1q_u8(spr_iota_u8), vdupq_n_u8((uint8_t)n)))));
}
SPR_I V spr_rotqmbyi(V a, int i) {
    const uint32_t n = (0u - (uint32_t)i) & 31u;
    if (n == 0u) return a;
    if (n >= 16u) return vdupq_n_u32(0u);
    if (n == 4u) return vextq_u32(vdupq_n_u32(0u), a, 3);
    if (n == 8u) return vextq_u32(vdupq_n_u32(0u), a, 2);
    if (n == 12u) return vextq_u32(vdupq_n_u32(0u), a, 1);
    const uint8x16_t b = vrev32q_u8(vreinterpretq_u8_u32(a));
    return vreinterpretq_u32_u8(vrev32q_u8(vqtbl1q_u8(b, vsubq_u8(vld1q_u8(spr_iota_u8), vdupq_n_u8((uint8_t)n)))));
}
SPR_I V spr_shlqby(V a, V b) {
    const uint8_t n = (uint8_t)(vgetq_lane_u32(b, 0) & 31u);
    const uint8x16_t x = vrev32q_u8(vreinterpretq_u8_u32(a));
    return vreinterpretq_u32_u8(vrev32q_u8(vqtbl1q_u8(x, vaddq_u8(vld1q_u8(spr_iota_u8), vdupq_n_u8(n)))));
}
SPR_I V spr_rotqmby(V a, V b) {
    const uint8_t n = (uint8_t)((0u - vgetq_lane_u32(b, 0)) & 31u);
    const uint8x16_t x = vrev32q_u8(vreinterpretq_u8_u32(a));
    return vreinterpretq_u32_u8(vrev32q_u8(vqtbl1q_u8(x, vsubq_u8(vld1q_u8(spr_iota_u8), vdupq_n_u8(n)))));
}
SPR_I V spr_shlhi(V a, int i) {
    const int sh = i & 31;
    return sh > 15 ? vdupq_n_u32(0u) : vreinterpretq_u32_u16(vshlq_u16(vreinterpretq_u16_u32(a), vdupq_n_s16((int16_t)sh)));
}
SPR_I V spr_rothmi(V a, int i) {
    const int sh = (0 - i) & 31;
    return sh > 15 ? vdupq_n_u32(0u) : vreinterpretq_u32_u16(vshlq_u16(vreinterpretq_u16_u32(a), vdupq_n_s16((int16_t)(-sh))));
}
SPR_I V spr_rotmhi(V a, int i) { return spr_rothmi(a, i); }
SPR_I V spr_rotmahi(V a, int i) {
    const int sh = (0 - i) & 31;
    return vreinterpretq_u32_s16(vshlq_s16(vreinterpretq_s16_u32(a), vdupq_n_s16((int16_t)(-(sh > 15 ? 15 : sh)))));
}
SPR_I V spr_rothi(V a, int i) {
    const int sh = i & 15;
    if (!sh) return a;
    const uint16x8_t h = vreinterpretq_u16_u32(a);
    return vreinterpretq_u32_u16(vorrq_u16(vshlq_u16(h, vdupq_n_s16((int16_t)sh)), vshlq_u16(h, vdupq_n_s16((int16_t)(sh - 16)))));
}
#else
SPR_H2(cgth) SPR_H2(cgtb) SPR_H2(clgth) SPR_H2(clgtb)
SPR_HI(sfhi) SPR_HI(clgtbi) SPR_HI(clgthi) SPR_HI(cgthi) SPR_HI(cgtbi)
SPR_HI(andhi) SPR_HI(andbi) SPR_HI(orhi) SPR_HI(orbi) SPR_HI(xorhi) SPR_HI(xorbi)
SPR_H2(mpyhh) SPR_H2(mpyhhu) SPR_H2(absdb) SPR_H2(avgb)
SPR_H1(clz) SPR_H1(cntb) SPR_H1(gb) SPR_H1(fsm)
SPR_H2(shl) SPR_H2(rotm) SPR_H2(rotma)
SPR_HI(csflt) SPR_HI(cuflt) SPR_HI(cflts) SPR_HI(cfltu)
SPR_H1(frest) SPR_H1(frsqest) SPR_H2(fi)
SPR_H3(shufb) SPR_I V spr_shufb1(V a, V c) { return spr_shufb(a, a, c); }
SPR_HI(cbd) SPR_HI(chd) SPR_HI(cwd) SPR_HI(cdd)
SPR_H2(cbx) SPR_H2(chx) SPR_H2(cwx) SPR_H2(cdx)
SPR_HI(rotqbyi) SPR_HI(shlqbyi) SPR_HI(rotqmbyi) SPR_H2(shlqby) SPR_H2(rotqmby)
SPR_HI(shlhi) SPR_HI(rothi) SPR_HI(rotmhi) SPR_HI(rotmahi) SPR_HI(rothmi)
#endif
SPR_H2(mpys) SPR_H2(cg) SPR_H2(bg) SPR_H2(sumb)
SPR_H2(shlh) SPR_H2(rot) SPR_H2(roth) SPR_H2(shlqbi) SPR_H2(rotqbi)
SPR_H2(shlqbybi) SPR_H2(rotqbybi) SPR_H2(rothm) SPR_H2(rothma)
SPR_H2(rotqmbi) SPR_H2(rotqmbybi)
SPR_H1(gbh) SPR_H1(gbb)
SPR_H1(xswd) SPR_H1(orx) SPR_H1(fsmh) SPR_H1(fsmb)
SPR_HI(shlqbii) SPR_HI(rotqbii)
SPR_HI(rotqmbii)
SPR_H1(fesd)
/* double precision rounds to nearest, with denormals: the caller's MXCSR for the one operation */
#define SPR_D1(n) SPR_COLD V spr_##n(uint32_t csr, V a) { spr_csr(csr); const V r = spr_v(spu_##n(spr_u(a))); spr_csr(SPR_CSR_RZ); return r; }
#define SPR_D2(n) SPR_COLD V spr_##n(uint32_t csr, V a, V b) { spr_csr(csr); const V r = spr_v(spu_##n(spr_u(a), spr_u(b))); spr_csr(SPR_CSR_RZ); return r; }
#define SPR_D3(n) SPR_COLD V spr_##n(uint32_t csr, V a, V b, V c) { spr_csr(csr); const V r = spr_v(spu_##n(spr_u(a), spr_u(b), spr_u(c))); spr_csr(SPR_CSR_RZ); return r; }
SPR_D1(frds) SPR_D2(dfa) SPR_D2(dfs) SPR_D2(dfm) SPR_D3(dfma) SPR_D3(dfms) SPR_D3(dfnms) SPR_D3(dfnma)

/* ---- one lane, as an integer ---- */
SPR_I uint32_t spr_b(int c) { return 0u - (uint32_t)c; }
SPR_I uint32_t spr_shl1(uint32_t a, uint32_t n) { n &= 0x3F; return n > 31 ? 0 : a << n; }
SPR_I uint32_t spr_rot1(uint32_t a, uint32_t n) { n &= 31; return n ? a << n | a >> (32 - n) : a; }
SPR_I uint32_t spr_rotm1(uint32_t a, uint32_t n) { n = (0u - n) & 0x3F; return n > 31 ? 0 : a >> n; }
SPR_I uint32_t spr_rotma1(uint32_t a, uint32_t n) { n = (0u - n) & 0x3F; return (uint32_t)((int32_t)a >> (n > 31 ? 31 : n)); }
SPR_I uint32_t spr_clz1(uint32_t a) { return a ? (uint32_t)__builtin_clz(a) : 32u; }
SPR_I uint32_t spr_xsbh1(uint32_t a) { return (uint32_t)(uint16_t)(int16_t)(int8_t)a | (uint32_t)(uint16_t)(int16_t)(int8_t)(a >> 16) << 16; }
SPR_I uint32_t spr_ceqbi1(uint32_t a, uint32_t i) {
    const uint32_t y = a ^ (i & 0xFFu) * 0x01010101u;
    return ((~(((y & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | y) & 0x80808080u) >> 7) * 0xFFu;
}
SPR_I uint32_t spr_ceqhi1(uint32_t a, uint32_t i) {
    const uint32_t y = a ^ (i & 0xFFFFu) * 0x00010001u;
    return ((~(((y & 0x7FFF7FFFu) + 0x7FFF7FFFu) | y) & 0x80008000u) >> 15) * 0xFFFFu;
}
SPR_I uint32_t spr_ahi1(uint32_t a, uint32_t i) { return ((a + (i & 0xFFFFu)) & 0xFFFFu) | ((a & 0xFFFF0000u) + (i << 16)); }
SPR_I V spr_insw1(uint32_t val, V old, uint32_t a) {
#if defined(__aarch64__)
    return vbslq_u32(vld1q_u32(spr_wmask[(a >> 2) & 3u]), vdupq_n_u32(val), old);
#else
    return _mm_blendv_epi8(old, _mm_set1_epi32((int)val), _mm_load_si128((const __m128i*)spr_wmask[(a >> 2) & 3u]));
#endif
}

/* ---- out of line exits ---- */
SPR_COLD void spr_halt(spu_context* ctx, uint32_t csr, uint32_t pc, const char* what) {
    extern void spu_halt(spu_context*);
    spr_csr(csr);
    fprintf(stderr, "[spu] HALT-ASSERT %s pc=0x%05X img=%d\n", what, pc, ctx->image_id);
    ctx->pc = pc;
    ctx->status = SPU_STATUS_STOPPED_BY_HALT;
    spu_halt(ctx);
    abort();                            /* spu_halt does not return */
}
/* a callee that came back with a transfer pending, or to the wrong address */
/* rdch MFC_RdTagStat: what the last WrTagUpdate left in the context. The runtime's
 * function only for a context that is told to stop (it does not come back then).
 * SPR_TAG_STATUS_CALL: always the function, for tests that have their own. */
u128 spu_rdch(spu_context* ctx, uint32_t channel);
#ifndef SPR_TAG_STATUS_CALL
SPR_COLD V spr_tag_status_slow(spu_context* ctx, uint32_t csr) {
    const uint32_t now = _mm_getcsr(); spr_csr(csr);
    const u128 r = spu_rdch(ctx, MFC_RdTagStat); spr_csr(now); return spr_v(r); }
SPR_I V spr_tag_status(spu_context* ctx, uint32_t csr) {
    return SPR_UNLIKELY(ctx->stop_request) ? spr_tag_status_slow(ctx, csr) : spr_s(ctx->mfc_tag_status); }
#else
SPR_I V spr_tag_status(spu_context* ctx, uint32_t csr) {
    const uint32_t now = _mm_getcsr(); spr_csr(csr);
    const u128 r = spu_rdch(ctx, MFC_RdTagStat); spr_csr(now); return spr_v(r); }
#endif
SPR_COLD void spr_drain(spu_context* ctx, uint32_t csr, uint32_t ret) {
    spr_csr(csr);
    spu_drain_call(ctx, ret);
    spr_csr(SPR_CSR_RZ);
}
void spu_indirect_branch(spu_context* ctx);
void spu_wrch(spu_context* ctx, uint32_t channel, u128 value);
/* PS3_SPURT bit 5 (SPURT_DIRECT): the regions' MFC_Cmd and MFC_WrTagUpdate
 * writes (their other MFC channels are stores already) enter the runtime
 * directly. SPR_WRCH_CALL: always the function, for tests that have their own. */
#ifndef SPR_WRCH_CALL
SPR_I void spr_wrch_direct(spu_context* ctx, uint32_t channel, u128 value) {
    if (__builtin_constant_p(channel) && (g_spurt_on & SPURT_DIRECT)) {
        if (channel == MFC_Cmd) { spu_wrch_mfc_cmd(ctx, value._u32[0]); return; }
        if (channel == MFC_WrTagUpdate) { spu_wrch_tag_update(ctx, value._u32[0]); return; }
    }
    spu_wrch(ctx, channel, value);
}
#define spu_wrch(c, ch, v) spr_wrch_direct((c), (ch), (v))
#endif
uint32_t spu_rchcnt(spu_context* ctx, uint32_t channel);
void spu_stop(spu_context* ctx);
void spu_halt(spu_context* ctx);

/* which blocks ran, for the tests (SPU_REGION_COVER) */
#ifdef SPU_REGION_COVER
extern uint8_t spr_cov[0x10000];
extern uint64_t spr_slow_n;
#define SPR_SLOW spr_slow_n++
#define SPR_BLOCK(a) spr_cov[(a) >> 2] = 1
#else
#define SPR_BLOCK(a) (void)0
#endif

/* a stretch of code computed again by the exact forms (the tests count them) */
#ifndef SPR_SLOW
#define SPR_SLOW (void)0
#endif

#define SPR_TRAMP 0xFFFFFFFFu           /* a region function's result: a transfer is pending */

#endif /* AVX2 and FMA, or AArch64 */

/* PS3_SPU_REGIONS=0 turns every region off (the lifted code runs). One definition for the program, as spu_context.h's
 * gates are. */
SPU_GATE int g_spu_regions = -1;        /* -1 unread */
static inline void spu_regions_init(void) {
    const char* e = getenv("PS3_SPU_REGIONS");
    int on = !(e && e[0] == '0' && !e[1]);
#if SPU_REGIONS_OK && defined(__x86_64__)
    /* a build for newer processors on an older one: AVX2, FMA, and a system that saves the wide registers */
    unsigned a = 0, b = 0, c = 0, d = 0, b7 = 0, lo = 0, hi = 0;
    if (__get_cpuid(1, &a, &b, &c, &d) && (c >> 12 & 1) && (c >> 27 & 1) && __get_cpuid_count(7, 0, &a, &b7, &d, &d) && (b7 >> 5 & 1))
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    if ((lo & 6u) != 6u) on = 0;
#endif
    g_spu_regions = on;
}

/* PS3_SPU_REGIONS_SKIP=a,b / PS3_SPU_REGIONS_ONLY=a,b: the images whose name holds one of the comma-separated
 * strings run the lifted code / the only images that run regions. To find which image's regions misbehave. */
static inline int spu_regions_list_has(const char* list, const char* name) {
    for (const char* p = list; p && *p; ) {
        const char* q = strchr(p, ',');
        size_t n = q ? (size_t)(q - p) : strlen(p);
        if (n) {
            char t[64];
            if (n >= sizeof t) n = sizeof t - 1;
            memcpy(t, p, n);
            t[n] = 0;
            if (strstr(name, t)) return 1;
        }
        p = q ? q + 1 : NULL;
    }
    return 0;
}
static inline int spu_regions_image_on(const char* name) {
    const char* only = getenv("PS3_SPU_REGIONS_ONLY");
    if (only && *only && !spu_regions_list_has(only, name)) return 0;
    return !spu_regions_list_has(getenv("PS3_SPU_REGIONS_SKIP"), name);
}
/* PS3_SPU_REGIONS_FUNCS=name:lo-hi,lo-hi;name2:lo-hi (hex): in an image whose name holds `name`, only the regions of
 * functions starting in one of the ranges run. Images not named are not affected. To find the function. */
static inline int spu_regions_hook_on(const char* name, uint32_t addr) {
    const char* e = getenv("PS3_SPU_REGIONS_FUNCS");
    for (const char* p = e; p && *p; ) {
        const char* end = strchr(p, ';');
        size_t len = end ? (size_t)(end - p) : strlen(p);
        const char* c = memchr(p, ':', len);
        if (c) {
            char t[64];
            size_t n = (size_t)(c - p) < sizeof t - 1 ? (size_t)(c - p) : sizeof t - 1;
            memcpy(t, p, n);
            t[n] = 0;
            if (n && strstr(name, t)) {
                for (const char* r = c + 1; r < p + len; ) {
                    char* q;
                    unsigned long lo = strtoul(r, &q, 16), hi = lo;
                    if (*q == '-') hi = strtoul(q + 1, &q, 16);
                    if (addr >= lo && addr <= hi) return 1;
                    r = (*q == ',') ? q + 1 : p + len;
                }
                return 0;
            }
        }
        p = end ? end + 1 : NULL;
    }
    return 1;
}
/* A quad a region was compiled with as a constant no longer holds that value: the image's regions stand aside (the
 * hooks return 0) until it does again. Said once per image: a region that ran on past such a write was wrong. */
static __attribute__((cold, noinline)) void spu_regions_const_changed(int* on, const char* name, const spu_context* ctx, uint32_t a) {
    if (*on != 1) return;
    *on = 2;
    fprintf(stderr, "[spu-region] %s: constant at LS 0x%05X changed (pc=0x%05X img=%d): its regions stand aside\n",
            name, a, (uint32_t)ctx->pc & SPU_LS_MASK, ctx->image_id);
}

#endif /* SPU_REGION_H */
