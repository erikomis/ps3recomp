/* SPU_APPROX_FLOAT's operand and result filters (spu__ax_in, spu__ax_out in spu_helpers.h) must give
 * the same bits as the forms they replaced, kept here as the reference: the operand filter for every
 * 32-bit word (all 2^32, in each lane position), the result filter for every 32-bit float except the
 * NaNs, which no approximate operation can produce from filtered operands; then the six arithmetic
 * helpers against the reference composition on random and edge operands. Build on arm64:
 *   cc -O2 -fno-strict-aliasing -fwrapv -DSPU_APPROX_FLOAT -I.. -I../../../include test_spu_approx_inout.c -o t && ./t [N]
 * -DPLANT_BUG compares against a reference with another clamp value: the test must then fail. */
#ifndef SPU_APPROX_FLOAT
#  define SPU_APPROX_FLOAT 1
#endif
#include "../spu_helpers.h"
#include <stdio.h>
#include <stdlib.h>
#if !defined(__ARM_NEON)
int main(void) { printf("test_spu_approx_inout: skipped (no NEON)\n"); return 0; }
#else
#ifdef PLANT_BUG
#  define REF_SAT 0x7F7FFFFEu
#else
#  define REF_SAT 0x7F7FFFFFu
#endif
static uint32x4_t ref_flush(uint32x4_t x) { return vandq_u32(x, vtstq_u32(x, vdupq_n_u32(0x7F800000u))); }
static uint32x4_t ref_in(u128 a) {
    const uint32x4_t x = vld1q_u32(a._u32), e = vdupq_n_u32(0x7F800000u);
    const uint32x4_t big = vceqq_u32(vandq_u32(x, e), e);
    const uint32x4_t sat = vorrq_u32(vandq_u32(x, vdupq_n_u32(0x80000000u)), vdupq_n_u32(REF_SAT));
    return ref_flush(vbslq_u32(big, sat, x));
}
static u128 ref_out(float32x4_t r) {
    const float32x4_t m = vdupq_n_f32(0x1.fffffep127f);
    u128 o; vst1q_u32(o._u32, ref_flush(vreinterpretq_u32_f32(vmaxq_f32(vminq_f32(r, m), vnegq_f32(m))))); return o;
}
#define F(x) vreinterpretq_f32_u32(x)
static u128 ref_op(int op, u128 a, u128 b, u128 c) {
    const float32x4_t x = F(ref_in(a)), y = F(ref_in(b)), z = F(ref_in(c));
    switch (op) {
    case 0: return ref_out(vaddq_f32(x, y));
    case 1: return ref_out(vsubq_f32(x, y));
    case 2: return ref_out(vmulq_f32(x, y));
    case 3: return ref_out(vfmaq_f32(z, x, y));
    case 4: return ref_out(vfmaq_f32(vnegq_f32(z), x, y));
    default: return ref_out(vfmsq_f32(z, x, y));
    }
}
static u128 new_op(int op, u128 a, u128 b, u128 c) {
    switch (op) {
    case 0: return spu_fa_lean(a, b);
    case 1: return spu_fs_lean(a, b);
    case 2: return spu_fm_lean(a, b);
    case 3: return spu_fma_lean(a, b, c);
    case 4: return spu_fms_lean(a, b, c);
    default: return spu_fnms_lean(a, b, c);
    }
}
static uint64_t s_rng = 0x9E3779B97F4A7C15ull;
static uint32_t rnd32(void) { s_rng ^= s_rng << 13; s_rng ^= s_rng >> 7; s_rng ^= s_rng << 17; return (uint32_t)(s_rng >> 16); }
static uint32_t rnd_word(void) {
    static const uint32_t edge[] = { 0, 0x80000000u, 1, 0x007FFFFFu, 0x00800000u, 0x807FFFFFu, 0x80800000u, 0x7F7FFFFFu,
                                     0x7F800000u, 0xFF800000u, 0x7F800001u, 0x7FFFFFFFu, 0xFFFFFFFFu, 0xFF7FFFFFu,
                                     0x3F800000u, 0xBF800000u };
    const uint32_t r = rnd32();
    switch (r & 7) {
    case 0: return edge[(r >> 3) & 15];
    case 1: return (rnd32() & 0x807FFFFFu) | ((r >> 8 & 1 ? 0xFFu : 0xFEu) << 23);   /* top binades */
    case 2: return (rnd32() & 0x807FFFFFu) | ((r >> 8 & 1) << 23);                   /* denormals and the first binade */
    case 3: return (rnd32() & 0x807FFFFFu) | ((0x70u + (r >> 8 & 31)) << 23);       /* around 1.0 */
    default: return rnd32();
    }
}
int main(int argc, char** argv)
{
    const unsigned long long n = argc > 1 ? strtoull(argv[1], 0, 0) : 20000000ull;
    unsigned long long bad = 0, cnt = 0;
    /* every word, four at a time, each word passing through every lane position */
    for (uint64_t w = 0; w < 0x100000000ull; w += 4) {
        u128 a, o, rr; uint32_t t[4];
        for (int rot = 0; rot < 4; rot += 3) {
            for (int i = 0; i < 4; i++) a._u32[(i + rot) & 3] = (uint32_t)(w + i);
            vst1q_u32(t, ref_in(a)); vst1q_u32(o._u32, spu__ax_in(a));
            if (memcmp(t, o._u32, 16) && bad++ < 8) printf("in  MISMATCH %08X: new %08X ref %08X\n", a._u32[0], o._u32[0], t[0]);
            /* the result filter: skip a vector that holds a NaN */
            int nan = 0;
            for (int i = 0; i < 4; i++) nan |= (a._u32[i] & 0x7FFFFFFFu) > 0x7F800000u;
            if (!nan) {
                rr = ref_out(vld1q_f32(a._f32)); o = spu__ax_out(vld1q_f32(a._f32));
                if (memcmp(&rr, &o, 16) && bad++ < 8) printf("out MISMATCH %08X: new %08X ref %08X\n", a._u32[0], o._u32[0], rr._u32[0]);
            }
            cnt++;
        }
    }
    for (unsigned long long it = 0; it < n; it++) {
        u128 a, b, c;
        for (int i = 0; i < 4; i++) { a._u32[i] = rnd_word(); b._u32[i] = rnd_word(); c._u32[i] = rnd_word(); }
        for (int op = 0; op < 6; op++) {
            const u128 x = new_op(op, a, b, c), y = ref_op(op, a, b, c);
            if (memcmp(&x, &y, 16) && bad++ < 8)
                printf("op%d MISMATCH a=%08X b=%08X c=%08X: new %08X ref %08X\n", op, a._u32[0], b._u32[0], c._u32[0], x._u32[0], y._u32[0]);
            cnt++;
        }
    }
    printf("test_spu_approx_inout: %llu vectors, %llu mismatches\n", cnt, bad);
    return bad != 0;
}
#endif
