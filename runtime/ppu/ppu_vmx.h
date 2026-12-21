/* ppu_vmx.h -- exact VMX (AltiVec) semantics for lifted PPU code.
 *
 * Vector registers are held big-endian (byte 0 = the most significant byte,
 * element 0 = the leftmost element), exactly as lvx loads them. Every helper
 * computes into a temporary first, so the destination may alias any source.
 *
 * Semantics follow PowerISA 2.02 VMX as RPCS3's PPU interpreter implements it
 * with its accuracy options on (the oracle of tests/conformance/ppu):
 *   - saturating ops OR the SAT bit (VSCR 0x00000001) into *vscr;
 *   - VSCR[NJ] (0x00010000) flushes denormal float inputs and results to zero;
 *   - a NaN operand propagates (A, then B, then C) with its quiet bit set; a NaN
 *     produced from non-NaN operands is the default QNaN 0x7FC00000.
 * Each helper is the whole instruction, so the lifter emits one call per op.
 */
#ifndef PPU_VMX_H
#define PPU_VMX_H

#include <stdint.h>
#include <string.h>
#include <math.h>
#if defined(__aarch64__) && !defined(VMX_NO_NEON)
#include <arm_neon.h>
#elif defined(__FMA__) && defined(__SSE4_1__) && (defined(__x86_64__) || defined(__i386__)) && !defined(VMX_NO_SSE)
#include <immintrin.h>
#define VMX_SIMD_SSE_FMA 1
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define VMX_SAT 0x00000001u
#define VMX_NJ  0x00010000u
#define VMX_INL static inline

/* ---- element access (big-endian) ---- */
VMX_INL uint16_t vmx_h(const uint8_t* v, int i) { return (uint16_t)(v[2 * i] << 8 | v[2 * i + 1]); }
VMX_INL uint32_t vmx_w(const uint8_t* v, int i) {
    return (uint32_t)v[4 * i] << 24 | (uint32_t)v[4 * i + 1] << 16 | (uint32_t)v[4 * i + 2] << 8 | v[4 * i + 3];
}
VMX_INL void vmx_sh(uint8_t* v, int i, uint16_t x) { v[2 * i] = (uint8_t)(x >> 8); v[2 * i + 1] = (uint8_t)x; }
VMX_INL void vmx_sw(uint8_t* v, int i, uint32_t x) {
    v[4 * i] = (uint8_t)(x >> 24); v[4 * i + 1] = (uint8_t)(x >> 16); v[4 * i + 2] = (uint8_t)(x >> 8); v[4 * i + 3] = (uint8_t)x;
}
VMX_INL float    vmx_f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
VMX_INL uint32_t vmx_u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

#define VMX_D  void* d_
#define VMX_A  const void* a_
#define VMX_B  const void* b_
#define VMX_C  const void* c_
#define VMX_ARGS_PREP const uint8_t* a = (const uint8_t*)a_; (void)a; \
    const uint8_t* b = (const uint8_t*)b_; (void)b; uint8_t r[16]
#define VMX_OUT memcpy(d_, r, 16)

/* ---- saturation ---- */
VMX_INL int32_t vmx_sat_s(int64_t x, int64_t lo, int64_t hi, uint32_t* vscr) {
    if (x < lo) { *vscr |= VMX_SAT; return (int32_t)lo; }
    if (x > hi) { *vscr |= VMX_SAT; return (int32_t)hi; }
    return (int32_t)x;
}
VMX_INL uint32_t vmx_sat_u(int64_t x, int64_t hi, uint32_t* vscr) {
    if (x < 0) { *vscr |= VMX_SAT; return 0; }
    if (x > hi) { *vscr |= VMX_SAT; return (uint32_t)hi; }
    return (uint32_t)x;
}

/* ---- float helpers ---- */
#ifndef PPU_FP_AUDIT_INC
#ifdef PPU_FP_AUDIT
extern uint64_t ppu_fp_audit[16];
#define PPU_FP_AUDIT_INC(i) __atomic_fetch_add(&ppu_fp_audit[i], 1, __ATOMIC_RELAXED)
#else
#define PPU_FP_AUDIT_INC(i) ((void)0)
#endif
#endif
VMX_INL uint32_t vmx_flush(uint32_t x, uint32_t vscr) {
#ifdef PPU_FP_AUDIT
    if ((x & 0x7F800000u) == 0 && (x & 0x007FFFFFu) != 0) PPU_FP_AUDIT_INC(vscr & VMX_NJ ? 8 : 9);
#endif
    return ((vscr & VMX_NJ) && (x & 0x7F800000u) == 0) ? (x & 0x80000000u) : x;
}
VMX_INL int vmx_isnan(uint32_t x) { return (x & 0x7FFFFFFFu) > 0x7F800000u; }
VMX_INL uint32_t vmx_fix(uint32_t r) { return vmx_isnan(r) ? 0x7FC00000u : r; }
/* NaN precedence: A, B (quieted), else the fixed result */
VMX_INL uint32_t vmx_vnan2(uint32_t r, uint32_t a, uint32_t b) {
    if (vmx_isnan(a)) return a | 0x7FC00000u;
    if (vmx_isnan(b)) return b | 0x7FC00000u;
    return vmx_fix(r);
}
VMX_INL uint32_t vmx_vnan1(uint32_t r, uint32_t b) {
    if (vmx_isnan(b)) return b | 0x7FC00000u;
    return vmx_fix(r);
}

/* ======================================================================
 * integer element-wise
 * ==================================================================== */

#define VMX_BIN(name, cnt, get, set, expr) \
VMX_INL void name(VMX_D, VMX_A, VMX_B) { VMX_ARGS_PREP; \
    for (int i = 0; i < cnt; i++) { uint64_t x = get(a, i), y = get(b, i); (void)x; (void)y; set(r, i, expr); } VMX_OUT; }
VMX_INL uint8_t vmx_b(const uint8_t* v, int i) { return v[i]; }
VMX_INL void vmx_sb(uint8_t* v, int i, uint8_t x) { v[i] = x; }

/* rotates / shifts: count from the low bits of the matching element of B */
VMX_BIN(vmx_vrlb_c, 16, vmx_b, vmx_sb, (uint8_t)((x << (y & 7)) | (x >> ((8 - (y & 7)) & 7))))
VMX_BIN(vmx_vrlh_c, 8, vmx_h, vmx_sh, (uint16_t)((x << (y & 15)) | (x >> ((16 - (y & 15)) & 15))))
VMX_BIN(vmx_vrlw_c, 4, vmx_w, vmx_sw, (uint32_t)((x << (y & 31)) | (x >> ((32 - (y & 31)) & 31))))
VMX_BIN(vmx_vslb_c, 16, vmx_b, vmx_sb, (uint8_t)(x << (y & 7)))
VMX_BIN(vmx_vslh_c, 8, vmx_h, vmx_sh, (uint16_t)(x << (y & 15)))
VMX_BIN(vmx_vslw_c, 4, vmx_w, vmx_sw, (uint32_t)(x << (y & 31)))
VMX_BIN(vmx_vsrb_c, 16, vmx_b, vmx_sb, (uint8_t)(x >> (y & 7)))
VMX_BIN(vmx_vsrh_c, 8, vmx_h, vmx_sh, (uint16_t)(x >> (y & 15)))
VMX_BIN(vmx_vsrw_c, 4, vmx_w, vmx_sw, (uint32_t)(x >> (y & 31)))
VMX_BIN(vmx_vsrab_c, 16, vmx_b, vmx_sb, (uint8_t)((int8_t)x >> (y & 7)))
VMX_BIN(vmx_vsrah_c, 8, vmx_h, vmx_sh, (uint16_t)((int16_t)x >> (y & 15)))
VMX_BIN(vmx_vsraw_c, 4, vmx_w, vmx_sw, (uint32_t)((int32_t)x >> (y & 31)))
#if defined(__aarch64__) && !defined(VMX_NO_NEON)
VMX_INL void vmx_vrlb(VMX_D, VMX_A, VMX_B) {
    const uint8x16_t x = vld1q_u8((const uint8_t*)a_);
    const int8x16_t n = vreinterpretq_s8_u8(vandq_u8(vld1q_u8((const uint8_t*)b_), vdupq_n_u8(7)));
    vst1q_u8((uint8_t*)d_, vorrq_u8(vshlq_u8(x, n), vshlq_u8(x, vsubq_s8(n, vdupq_n_s8(8))))); }
VMX_INL void vmx_vrlh(VMX_D, VMX_A, VMX_B) {
    const uint16x8_t x = vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)a_)));
    const int16x8_t n = vreinterpretq_s16_u16(vandq_u16(vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)b_))), vdupq_n_u16(15)));
    vst1q_u8((uint8_t*)d_, vrev16q_u8(vreinterpretq_u8_u16(vorrq_u16(vshlq_u16(x, n), vshlq_u16(x, vsubq_s16(n, vdupq_n_s16(16))))))); }
VMX_INL void vmx_vrlw(VMX_D, VMX_A, VMX_B) {
    const uint32x4_t x = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)a_)));
    const int32x4_t n = vreinterpretq_s32_u32(vandq_u32(vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)b_))), vdupq_n_u32(31)));
    vst1q_u8((uint8_t*)d_, vrev32q_u8(vreinterpretq_u8_u32(vorrq_u32(vshlq_u32(x, n), vshlq_u32(x, vsubq_s32(n, vdupq_n_s32(32))))))); }
VMX_INL void vmx_vslb(VMX_D, VMX_A, VMX_B) {
    vst1q_u8((uint8_t*)d_, vshlq_u8(vld1q_u8((const uint8_t*)a_), vreinterpretq_s8_u8(vandq_u8(vld1q_u8((const uint8_t*)b_), vdupq_n_u8(7))))); }
VMX_INL void vmx_vslh(VMX_D, VMX_A, VMX_B) {
    const uint16x8_t x = vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)a_)));
    const int16x8_t n = vreinterpretq_s16_u16(vandq_u16(vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)b_))), vdupq_n_u16(15)));
    vst1q_u8((uint8_t*)d_, vrev16q_u8(vreinterpretq_u8_u16(vshlq_u16(x, n)))); }
VMX_INL void vmx_vslw(VMX_D, VMX_A, VMX_B) {
    const uint32x4_t x = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)a_)));
    const int32x4_t n = vreinterpretq_s32_u32(vandq_u32(vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)b_))), vdupq_n_u32(31)));
    vst1q_u8((uint8_t*)d_, vrev32q_u8(vreinterpretq_u8_u32(vshlq_u32(x, n)))); }
VMX_INL void vmx_vsrb(VMX_D, VMX_A, VMX_B) {
    vst1q_u8((uint8_t*)d_, vshlq_u8(vld1q_u8((const uint8_t*)a_), vnegq_s8(vreinterpretq_s8_u8(vandq_u8(vld1q_u8((const uint8_t*)b_), vdupq_n_u8(7)))))); }
VMX_INL void vmx_vsrh(VMX_D, VMX_A, VMX_B) {
    const uint16x8_t x = vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)a_)));
    const int16x8_t n = vnegq_s16(vreinterpretq_s16_u16(vandq_u16(vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)b_))), vdupq_n_u16(15))));
    vst1q_u8((uint8_t*)d_, vrev16q_u8(vreinterpretq_u8_u16(vshlq_u16(x, n)))); }
VMX_INL void vmx_vsrw(VMX_D, VMX_A, VMX_B) {
    const uint32x4_t x = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)a_)));
    const int32x4_t n = vnegq_s32(vreinterpretq_s32_u32(vandq_u32(vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)b_))), vdupq_n_u32(31))));
    vst1q_u8((uint8_t*)d_, vrev32q_u8(vreinterpretq_u8_u32(vshlq_u32(x, n)))); }
VMX_INL void vmx_vsrab(VMX_D, VMX_A, VMX_B) {
    vst1q_s8((int8_t*)d_, vshlq_s8(vld1q_s8((const int8_t*)a_), vnegq_s8(vreinterpretq_s8_u8(vandq_u8(vld1q_u8((const uint8_t*)b_), vdupq_n_u8(7)))))); }
VMX_INL void vmx_vsrah(VMX_D, VMX_A, VMX_B) {
    const int16x8_t x = vreinterpretq_s16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)a_)));
    const int16x8_t n = vnegq_s16(vreinterpretq_s16_u16(vandq_u16(vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)b_))), vdupq_n_u16(15))));
    vst1q_u8((uint8_t*)d_, vrev16q_u8(vreinterpretq_u8_s16(vshlq_s16(x, n)))); }
VMX_INL void vmx_vsraw(VMX_D, VMX_A, VMX_B) {
    const int32x4_t x = vreinterpretq_s32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)a_)));
    const int32x4_t n = vnegq_s32(vreinterpretq_s32_u32(vandq_u32(vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)b_))), vdupq_n_u32(31))));
    vst1q_u8((uint8_t*)d_, vrev32q_u8(vreinterpretq_u8_s32(vshlq_s32(x, n)))); }
#else
VMX_INL void vmx_vrlb(VMX_D, VMX_A, VMX_B)  { vmx_vrlb_c(d_, a_, b_); }
VMX_INL void vmx_vrlh(VMX_D, VMX_A, VMX_B)  { vmx_vrlh_c(d_, a_, b_); }
VMX_INL void vmx_vrlw(VMX_D, VMX_A, VMX_B)  { vmx_vrlw_c(d_, a_, b_); }
VMX_INL void vmx_vslb(VMX_D, VMX_A, VMX_B)  { vmx_vslb_c(d_, a_, b_); }
VMX_INL void vmx_vslh(VMX_D, VMX_A, VMX_B)  { vmx_vslh_c(d_, a_, b_); }
VMX_INL void vmx_vslw(VMX_D, VMX_A, VMX_B)  { vmx_vslw_c(d_, a_, b_); }
VMX_INL void vmx_vsrb(VMX_D, VMX_A, VMX_B)  { vmx_vsrb_c(d_, a_, b_); }
VMX_INL void vmx_vsrh(VMX_D, VMX_A, VMX_B)  { vmx_vsrh_c(d_, a_, b_); }
VMX_INL void vmx_vsrw(VMX_D, VMX_A, VMX_B)  { vmx_vsrw_c(d_, a_, b_); }
VMX_INL void vmx_vsrab(VMX_D, VMX_A, VMX_B) { vmx_vsrab_c(d_, a_, b_); }
VMX_INL void vmx_vsrah(VMX_D, VMX_A, VMX_B) { vmx_vsrah_c(d_, a_, b_); }
VMX_INL void vmx_vsraw(VMX_D, VMX_A, VMX_B) { vmx_vsraw_c(d_, a_, b_); }
#endif

/* averages: (a + b + 1) >> 1 without overflow */
VMX_BIN(vmx_vavgub_c, 16, vmx_b, vmx_sb, (uint8_t)((x + y + 1) >> 1))
VMX_BIN(vmx_vavguh_c, 8, vmx_h, vmx_sh, (uint16_t)((x + y + 1) >> 1))
VMX_BIN(vmx_vavguw_c, 4, vmx_w, vmx_sw, (uint32_t)((x + y + 1) >> 1))
VMX_BIN(vmx_vavgsb_c, 16, vmx_b, vmx_sb, (uint8_t)(((int64_t)(int8_t)x + (int8_t)y + 1) >> 1))
VMX_BIN(vmx_vavgsh_c, 8, vmx_h, vmx_sh, (uint16_t)(((int64_t)(int16_t)x + (int16_t)y + 1) >> 1))
VMX_BIN(vmx_vavgsw_c, 4, vmx_w, vmx_sw, (uint32_t)(((int64_t)(int32_t)x + (int32_t)y + 1) >> 1))
#if defined(__aarch64__) && !defined(VMX_NO_NEON)
VMX_INL void vmx_vavgub(VMX_D, VMX_A, VMX_B) { vst1q_u8((uint8_t*)d_, vrhaddq_u8(vld1q_u8((const uint8_t*)a_), vld1q_u8((const uint8_t*)b_))); }
VMX_INL void vmx_vavgsb(VMX_D, VMX_A, VMX_B) { vst1q_s8((int8_t*)d_, vrhaddq_s8(vld1q_s8((const int8_t*)a_), vld1q_s8((const int8_t*)b_))); }
VMX_INL void vmx_vavguh(VMX_D, VMX_A, VMX_B) {
    const uint16x8_t x = vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)a_))),
                     y = vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)b_)));
    vst1q_u8((uint8_t*)d_, vrev16q_u8(vreinterpretq_u8_u16(vrhaddq_u16(x, y)))); }
VMX_INL void vmx_vavgsh(VMX_D, VMX_A, VMX_B) {
    const int16x8_t x = vreinterpretq_s16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)a_))),
                    y = vreinterpretq_s16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)b_)));
    vst1q_u8((uint8_t*)d_, vrev16q_u8(vreinterpretq_u8_s16(vrhaddq_s16(x, y)))); }
VMX_INL void vmx_vavguw(VMX_D, VMX_A, VMX_B) {
    const uint32x4_t x = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)a_))),
                     y = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)b_)));
    vst1q_u8((uint8_t*)d_, vrev32q_u8(vreinterpretq_u8_u32(vrhaddq_u32(x, y)))); }
VMX_INL void vmx_vavgsw(VMX_D, VMX_A, VMX_B) {
    const int32x4_t x = vreinterpretq_s32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)a_))),
                    y = vreinterpretq_s32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)b_)));
    vst1q_u8((uint8_t*)d_, vrev32q_u8(vreinterpretq_u8_s32(vrhaddq_s32(x, y)))); }
#else
VMX_INL void vmx_vavgub(VMX_D, VMX_A, VMX_B) { vmx_vavgub_c(d_, a_, b_); }
VMX_INL void vmx_vavguh(VMX_D, VMX_A, VMX_B) { vmx_vavguh_c(d_, a_, b_); }
VMX_INL void vmx_vavguw(VMX_D, VMX_A, VMX_B) { vmx_vavguw_c(d_, a_, b_); }
VMX_INL void vmx_vavgsb(VMX_D, VMX_A, VMX_B) { vmx_vavgsb_c(d_, a_, b_); }
VMX_INL void vmx_vavgsh(VMX_D, VMX_A, VMX_B) { vmx_vavgsh_c(d_, a_, b_); }
VMX_INL void vmx_vavgsw(VMX_D, VMX_A, VMX_B) { vmx_vavgsw_c(d_, a_, b_); }
#endif

/* carry / borrow out */
VMX_BIN(vmx_vaddcuw_c, 4, vmx_w, vmx_sw, (uint32_t)((x + y) >> 32))
VMX_BIN(vmx_vsubcuw_c, 4, vmx_w, vmx_sw, (uint32_t)(x >= y))
#if defined(__aarch64__) && !defined(VMX_NO_NEON)
VMX_INL void vmx_vaddcuw(VMX_D, VMX_A, VMX_B) {
    const uint32x4_t x = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)a_))),
                     y = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)b_)));
    vst1q_u8((uint8_t*)d_, vrev32q_u8(vreinterpretq_u8_u32(vshrq_n_u32(vcltq_u32(vaddq_u32(x, y), x), 31)))); }
VMX_INL void vmx_vsubcuw(VMX_D, VMX_A, VMX_B) {
    const uint32x4_t x = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)a_))),
                     y = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)b_)));
    vst1q_u8((uint8_t*)d_, vrev32q_u8(vreinterpretq_u8_u32(vshrq_n_u32(vcgeq_u32(x, y), 31)))); }
#else
VMX_INL void vmx_vaddcuw(VMX_D, VMX_A, VMX_B) { vmx_vaddcuw_c(d_, a_, b_); }
VMX_INL void vmx_vsubcuw(VMX_D, VMX_A, VMX_B) { vmx_vsubcuw_c(d_, a_, b_); }
#endif

/* saturating add / sub */
#define VMX_SATOP(name, cnt, get, set, expr) \
VMX_INL void name(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { VMX_ARGS_PREP; \
    for (int i = 0; i < cnt; i++) { uint64_t x = get(a, i), y = get(b, i); set(r, i, expr); } VMX_OUT; }
VMX_SATOP(vmx_vaddubs_c, 16, vmx_b, vmx_sb, (uint8_t)vmx_sat_u((int64_t)x + (int64_t)y, 0xFF, vscr))
VMX_SATOP(vmx_vadduhs_c, 8, vmx_h, vmx_sh, (uint16_t)vmx_sat_u((int64_t)x + (int64_t)y, 0xFFFF, vscr))
VMX_SATOP(vmx_vadduws_c, 4, vmx_w, vmx_sw, (uint32_t)vmx_sat_u((int64_t)x + (int64_t)y, 0xFFFFFFFFll, vscr))
VMX_SATOP(vmx_vaddsbs_c, 16, vmx_b, vmx_sb, (uint8_t)vmx_sat_s((int64_t)(int8_t)x + (int8_t)y, -128, 127, vscr))
VMX_SATOP(vmx_vaddshs_c, 8, vmx_h, vmx_sh, (uint16_t)vmx_sat_s((int64_t)(int16_t)x + (int16_t)y, -32768, 32767, vscr))
VMX_SATOP(vmx_vaddsws_c, 4, vmx_w, vmx_sw, (uint32_t)vmx_sat_s((int64_t)(int32_t)x + (int32_t)y, INT32_MIN, INT32_MAX, vscr))
VMX_SATOP(vmx_vsububs_c, 16, vmx_b, vmx_sb, (uint8_t)vmx_sat_u((int64_t)x - (int64_t)y, 0xFF, vscr))
VMX_SATOP(vmx_vsubuhs_c, 8, vmx_h, vmx_sh, (uint16_t)vmx_sat_u((int64_t)x - (int64_t)y, 0xFFFF, vscr))
VMX_SATOP(vmx_vsubuws_c, 4, vmx_w, vmx_sw, (uint32_t)vmx_sat_u((int64_t)x - (int64_t)y, 0xFFFFFFFFll, vscr))
VMX_SATOP(vmx_vsubsbs_c, 16, vmx_b, vmx_sb, (uint8_t)vmx_sat_s((int64_t)(int8_t)x - (int8_t)y, -128, 127, vscr))
VMX_SATOP(vmx_vsubshs_c, 8, vmx_h, vmx_sh, (uint16_t)vmx_sat_s((int64_t)(int16_t)x - (int16_t)y, -32768, 32767, vscr))
VMX_SATOP(vmx_vsubsws_c, 4, vmx_w, vmx_sw, (uint32_t)vmx_sat_s((int64_t)(int32_t)x - (int32_t)y, INT32_MIN, INT32_MAX, vscr))
#if defined(__aarch64__) && !defined(VMX_NO_NEON)
VMX_INL void vmx_vaddubs(VMX_D, VMX_A, VMX_B, uint32_t* vscr) {
    const uint8x16_t x = vld1q_u8((const uint8_t*)a_), y = vld1q_u8((const uint8_t*)b_), s = vqaddq_u8(x, y);
    if (__builtin_expect(vmaxvq_u8(veorq_u8(vaddq_u8(x, y), s)) != 0, 0)) *vscr |= VMX_SAT;
    vst1q_u8((uint8_t*)d_, s); }
VMX_INL void vmx_vaddsbs(VMX_D, VMX_A, VMX_B, uint32_t* vscr) {
    const int8x16_t x = vld1q_s8((const int8_t*)a_), y = vld1q_s8((const int8_t*)b_), s = vqaddq_s8(x, y);
    if (__builtin_expect(vmaxvq_u8(vreinterpretq_u8_s8(veorq_s8(vaddq_s8(x, y), s))) != 0, 0)) *vscr |= VMX_SAT;
    vst1q_s8((int8_t*)d_, s); }
VMX_INL void vmx_vsububs(VMX_D, VMX_A, VMX_B, uint32_t* vscr) {
    const uint8x16_t x = vld1q_u8((const uint8_t*)a_), y = vld1q_u8((const uint8_t*)b_), s = vqsubq_u8(x, y);
    if (__builtin_expect(vmaxvq_u8(veorq_u8(vsubq_u8(x, y), s)) != 0, 0)) *vscr |= VMX_SAT;
    vst1q_u8((uint8_t*)d_, s); }
VMX_INL void vmx_vsubsbs(VMX_D, VMX_A, VMX_B, uint32_t* vscr) {
    const int8x16_t x = vld1q_s8((const int8_t*)a_), y = vld1q_s8((const int8_t*)b_), s = vqsubq_s8(x, y);
    if (__builtin_expect(vmaxvq_u8(vreinterpretq_u8_s8(veorq_s8(vsubq_s8(x, y), s))) != 0, 0)) *vscr |= VMX_SAT;
    vst1q_s8((int8_t*)d_, s); }
VMX_INL void vmx_vadduhs(VMX_D, VMX_A, VMX_B, uint32_t* vscr) {
    const uint16x8_t x = vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)a_))),
                     y = vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)b_))), s = vqaddq_u16(x, y);
    if (__builtin_expect(vmaxvq_u16(veorq_u16(vaddq_u16(x, y), s)) != 0, 0)) *vscr |= VMX_SAT;
    vst1q_u8((uint8_t*)d_, vrev16q_u8(vreinterpretq_u8_u16(s))); }
VMX_INL void vmx_vaddshs(VMX_D, VMX_A, VMX_B, uint32_t* vscr) {
    const int16x8_t x = vreinterpretq_s16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)a_))),
                    y = vreinterpretq_s16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)b_))), s = vqaddq_s16(x, y);
    if (__builtin_expect(vmaxvq_u16(vreinterpretq_u16_s16(veorq_s16(vaddq_s16(x, y), s))) != 0, 0)) *vscr |= VMX_SAT;
    vst1q_u8((uint8_t*)d_, vrev16q_u8(vreinterpretq_u8_s16(s))); }
VMX_INL void vmx_vsubuhs(VMX_D, VMX_A, VMX_B, uint32_t* vscr) {
    const uint16x8_t x = vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)a_))),
                     y = vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)b_))), s = vqsubq_u16(x, y);
    if (__builtin_expect(vmaxvq_u16(veorq_u16(vsubq_u16(x, y), s)) != 0, 0)) *vscr |= VMX_SAT;
    vst1q_u8((uint8_t*)d_, vrev16q_u8(vreinterpretq_u8_u16(s))); }
VMX_INL void vmx_vsubshs(VMX_D, VMX_A, VMX_B, uint32_t* vscr) {
    const int16x8_t x = vreinterpretq_s16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)a_))),
                    y = vreinterpretq_s16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)b_))), s = vqsubq_s16(x, y);
    if (__builtin_expect(vmaxvq_u16(vreinterpretq_u16_s16(veorq_s16(vsubq_s16(x, y), s))) != 0, 0)) *vscr |= VMX_SAT;
    vst1q_u8((uint8_t*)d_, vrev16q_u8(vreinterpretq_u8_s16(s))); }
VMX_INL void vmx_vadduws(VMX_D, VMX_A, VMX_B, uint32_t* vscr) {
    const uint32x4_t x = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)a_))),
                     y = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)b_))), s = vqaddq_u32(x, y);
    if (__builtin_expect(vmaxvq_u32(veorq_u32(vaddq_u32(x, y), s)) != 0, 0)) *vscr |= VMX_SAT;
    vst1q_u8((uint8_t*)d_, vrev32q_u8(vreinterpretq_u8_u32(s))); }
VMX_INL void vmx_vaddsws(VMX_D, VMX_A, VMX_B, uint32_t* vscr) {
    const int32x4_t x = vreinterpretq_s32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)a_))),
                    y = vreinterpretq_s32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)b_))), s = vqaddq_s32(x, y);
    if (__builtin_expect(vmaxvq_u32(vreinterpretq_u32_s32(veorq_s32(vaddq_s32(x, y), s))) != 0, 0)) *vscr |= VMX_SAT;
    vst1q_u8((uint8_t*)d_, vrev32q_u8(vreinterpretq_u8_s32(s))); }
VMX_INL void vmx_vsubuws(VMX_D, VMX_A, VMX_B, uint32_t* vscr) {
    const uint32x4_t x = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)a_))),
                     y = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)b_))), s = vqsubq_u32(x, y);
    if (__builtin_expect(vmaxvq_u32(veorq_u32(vsubq_u32(x, y), s)) != 0, 0)) *vscr |= VMX_SAT;
    vst1q_u8((uint8_t*)d_, vrev32q_u8(vreinterpretq_u8_u32(s))); }
VMX_INL void vmx_vsubsws(VMX_D, VMX_A, VMX_B, uint32_t* vscr) {
    const int32x4_t x = vreinterpretq_s32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)a_))),
                    y = vreinterpretq_s32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)b_))), s = vqsubq_s32(x, y);
    if (__builtin_expect(vmaxvq_u32(vreinterpretq_u32_s32(veorq_s32(vsubq_s32(x, y), s))) != 0, 0)) *vscr |= VMX_SAT;
    vst1q_u8((uint8_t*)d_, vrev32q_u8(vreinterpretq_u8_s32(s))); }
#else
VMX_INL void vmx_vaddubs(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { vmx_vaddubs_c(d_, a_, b_, vscr); }
VMX_INL void vmx_vadduhs(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { vmx_vadduhs_c(d_, a_, b_, vscr); }
VMX_INL void vmx_vadduws(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { vmx_vadduws_c(d_, a_, b_, vscr); }
VMX_INL void vmx_vaddsbs(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { vmx_vaddsbs_c(d_, a_, b_, vscr); }
VMX_INL void vmx_vaddshs(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { vmx_vaddshs_c(d_, a_, b_, vscr); }
VMX_INL void vmx_vaddsws(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { vmx_vaddsws_c(d_, a_, b_, vscr); }
VMX_INL void vmx_vsububs(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { vmx_vsububs_c(d_, a_, b_, vscr); }
VMX_INL void vmx_vsubuhs(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { vmx_vsubuhs_c(d_, a_, b_, vscr); }
VMX_INL void vmx_vsubuws(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { vmx_vsubuws_c(d_, a_, b_, vscr); }
VMX_INL void vmx_vsubsbs(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { vmx_vsubsbs_c(d_, a_, b_, vscr); }
VMX_INL void vmx_vsubshs(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { vmx_vsubshs_c(d_, a_, b_, vscr); }
VMX_INL void vmx_vsubsws(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { vmx_vsubsws_c(d_, a_, b_, vscr); }
#endif

/* even / odd multiplies: element i of the result is the product of source
 * element 2i (even) or 2i+1 (odd), big-endian numbering */
#define VMX_MUL(name, n, get, set, cast, par) \
VMX_INL void name(VMX_D, VMX_A, VMX_B) { VMX_ARGS_PREP; \
    for (int i = 0; i < n; i++) { int64_t x = (cast)get(a, 2 * i + par), y = (cast)get(b, 2 * i + par); set(r, i, x * y); } VMX_OUT; }
VMX_MUL(vmx_vmuleub_c, 8, vmx_b, vmx_sh, uint8_t, 0)
VMX_MUL(vmx_vmuloub_c, 8, vmx_b, vmx_sh, uint8_t, 1)
VMX_MUL(vmx_vmulesb_c, 8, vmx_b, vmx_sh, int8_t, 0)
VMX_MUL(vmx_vmulosb_c, 8, vmx_b, vmx_sh, int8_t, 1)
VMX_MUL(vmx_vmuleuh_c, 4, vmx_h, vmx_sw, uint16_t, 0)
VMX_MUL(vmx_vmulouh_c, 4, vmx_h, vmx_sw, uint16_t, 1)
VMX_MUL(vmx_vmulesh_c, 4, vmx_h, vmx_sw, int16_t, 0)
VMX_MUL(vmx_vmulosh_c, 4, vmx_h, vmx_sw, int16_t, 1)
#if defined(__aarch64__) && !defined(VMX_NO_NEON)
VMX_INL void vmx_vmuleub(VMX_D, VMX_A, VMX_B) {
    const uint8x16_t x = vld1q_u8((const uint8_t*)a_), y = vld1q_u8((const uint8_t*)b_);
    vst1q_u8((uint8_t*)d_, vrev16q_u8(vreinterpretq_u8_u16(vmull_u8(vget_low_u8(vuzp1q_u8(x, x)), vget_low_u8(vuzp1q_u8(y, y)))))); }
VMX_INL void vmx_vmuloub(VMX_D, VMX_A, VMX_B) {
    const uint8x16_t x = vld1q_u8((const uint8_t*)a_), y = vld1q_u8((const uint8_t*)b_);
    vst1q_u8((uint8_t*)d_, vrev16q_u8(vreinterpretq_u8_u16(vmull_u8(vget_low_u8(vuzp2q_u8(x, x)), vget_low_u8(vuzp2q_u8(y, y)))))); }
VMX_INL void vmx_vmulesb(VMX_D, VMX_A, VMX_B) {
    const int8x16_t x = vld1q_s8((const int8_t*)a_), y = vld1q_s8((const int8_t*)b_);
    vst1q_u8((uint8_t*)d_, vrev16q_u8(vreinterpretq_u8_s16(vmull_s8(vget_low_s8(vuzp1q_s8(x, x)), vget_low_s8(vuzp1q_s8(y, y)))))); }
VMX_INL void vmx_vmulosb(VMX_D, VMX_A, VMX_B) {
    const int8x16_t x = vld1q_s8((const int8_t*)a_), y = vld1q_s8((const int8_t*)b_);
    vst1q_u8((uint8_t*)d_, vrev16q_u8(vreinterpretq_u8_s16(vmull_s8(vget_low_s8(vuzp2q_s8(x, x)), vget_low_s8(vuzp2q_s8(y, y)))))); }
VMX_INL void vmx_vmuleuh(VMX_D, VMX_A, VMX_B) {
    const uint16x8_t x = vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)a_))),
                     y = vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)b_)));
    vst1q_u8((uint8_t*)d_, vrev32q_u8(vreinterpretq_u8_u32(vmull_u16(vget_low_u16(vuzp1q_u16(x, x)), vget_low_u16(vuzp1q_u16(y, y)))))); }
VMX_INL void vmx_vmulouh(VMX_D, VMX_A, VMX_B) {
    const uint16x8_t x = vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)a_))),
                     y = vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)b_)));
    vst1q_u8((uint8_t*)d_, vrev32q_u8(vreinterpretq_u8_u32(vmull_u16(vget_low_u16(vuzp2q_u16(x, x)), vget_low_u16(vuzp2q_u16(y, y)))))); }
VMX_INL void vmx_vmulesh(VMX_D, VMX_A, VMX_B) {
    const int16x8_t x = vreinterpretq_s16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)a_))),
                    y = vreinterpretq_s16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)b_)));
    vst1q_u8((uint8_t*)d_, vrev32q_u8(vreinterpretq_u8_s32(vmull_s16(vget_low_s16(vuzp1q_s16(x, x)), vget_low_s16(vuzp1q_s16(y, y)))))); }
VMX_INL void vmx_vmulosh(VMX_D, VMX_A, VMX_B) {
    const int16x8_t x = vreinterpretq_s16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)a_))),
                    y = vreinterpretq_s16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)b_)));
    vst1q_u8((uint8_t*)d_, vrev32q_u8(vreinterpretq_u8_s32(vmull_s16(vget_low_s16(vuzp2q_s16(x, x)), vget_low_s16(vuzp2q_s16(y, y)))))); }
#else
VMX_INL void vmx_vmuleub(VMX_D, VMX_A, VMX_B) { vmx_vmuleub_c(d_, a_, b_); }
VMX_INL void vmx_vmuloub(VMX_D, VMX_A, VMX_B) { vmx_vmuloub_c(d_, a_, b_); }
VMX_INL void vmx_vmulesb(VMX_D, VMX_A, VMX_B) { vmx_vmulesb_c(d_, a_, b_); }
VMX_INL void vmx_vmulosb(VMX_D, VMX_A, VMX_B) { vmx_vmulosb_c(d_, a_, b_); }
VMX_INL void vmx_vmuleuh(VMX_D, VMX_A, VMX_B) { vmx_vmuleuh_c(d_, a_, b_); }
VMX_INL void vmx_vmulouh(VMX_D, VMX_A, VMX_B) { vmx_vmulouh_c(d_, a_, b_); }
VMX_INL void vmx_vmulesh(VMX_D, VMX_A, VMX_B) { vmx_vmulesh_c(d_, a_, b_); }
VMX_INL void vmx_vmulosh(VMX_D, VMX_A, VMX_B) { vmx_vmulosh_c(d_, a_, b_); }
#endif

/* ---- multiply-add / multiply-sum (VA-form) ---- */
VMX_INL void vmx_vmhaddshs(VMX_D, VMX_A, VMX_B, VMX_C, uint32_t* vscr) { VMX_ARGS_PREP; const uint8_t* c = (const uint8_t*)c_;
    for (int i = 0; i < 8; i++) {
        int64_t p = ((int64_t)(int16_t)vmx_h(a, i) * (int16_t)vmx_h(b, i)) >> 15;
        vmx_sh(r, i, (uint16_t)vmx_sat_s(p + (int16_t)vmx_h(c, i), -32768, 32767, vscr));
    } VMX_OUT; }
VMX_INL void vmx_vmhraddshs(VMX_D, VMX_A, VMX_B, VMX_C, uint32_t* vscr) { VMX_ARGS_PREP; const uint8_t* c = (const uint8_t*)c_;
    for (int i = 0; i < 8; i++) {
        int64_t p = ((int64_t)(int16_t)vmx_h(a, i) * (int16_t)vmx_h(b, i) + 0x4000) >> 15;
        vmx_sh(r, i, (uint16_t)vmx_sat_s(p + (int16_t)vmx_h(c, i), -32768, 32767, vscr));
    } VMX_OUT; }
VMX_INL void vmx_vmladduhm_c(VMX_D, VMX_A, VMX_B, VMX_C) { VMX_ARGS_PREP; const uint8_t* c = (const uint8_t*)c_;
    for (int i = 0; i < 8; i++) vmx_sh(r, i, (uint16_t)(vmx_h(a, i) * vmx_h(b, i) + vmx_h(c, i))); VMX_OUT; }
#if defined(__aarch64__) && !defined(VMX_NO_NEON)
VMX_INL void vmx_vmladduhm(VMX_D, VMX_A, VMX_B, VMX_C) {
    const uint16x8_t x = vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)a_))),
                     y = vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)b_))),
                     z = vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)c_)));
    vst1q_u8((uint8_t*)d_, vrev16q_u8(vreinterpretq_u8_u16(vmlaq_u16(z, x, y)))); }
#else
VMX_INL void vmx_vmladduhm(VMX_D, VMX_A, VMX_B, VMX_C) { vmx_vmladduhm_c(d_, a_, b_, c_); }
#endif
VMX_INL void vmx_vmsumubm_c(VMX_D, VMX_A, VMX_B, VMX_C) { VMX_ARGS_PREP; const uint8_t* c = (const uint8_t*)c_;
    for (int i = 0; i < 4; i++) { uint32_t s = vmx_w(c, i);
        for (int j = 0; j < 4; j++) s += (uint32_t)a[4 * i + j] * b[4 * i + j];
        vmx_sw(r, i, s); } VMX_OUT; }
VMX_INL void vmx_vmsummbm_c(VMX_D, VMX_A, VMX_B, VMX_C) { VMX_ARGS_PREP; const uint8_t* c = (const uint8_t*)c_;
    for (int i = 0; i < 4; i++) { uint32_t s = vmx_w(c, i);
        for (int j = 0; j < 4; j++) s += (uint32_t)((int32_t)(int8_t)a[4 * i + j] * (int32_t)b[4 * i + j]);
        vmx_sw(r, i, s); } VMX_OUT; }
VMX_INL void vmx_vmsumuhm_c(VMX_D, VMX_A, VMX_B, VMX_C) { VMX_ARGS_PREP; const uint8_t* c = (const uint8_t*)c_;
    for (int i = 0; i < 4; i++) vmx_sw(r, i, vmx_w(c, i) + (uint32_t)vmx_h(a, 2 * i) * vmx_h(b, 2 * i)
                                                        + (uint32_t)vmx_h(a, 2 * i + 1) * vmx_h(b, 2 * i + 1));
    VMX_OUT; }
VMX_INL void vmx_vmsumuhs(VMX_D, VMX_A, VMX_B, VMX_C, uint32_t* vscr) { VMX_ARGS_PREP; const uint8_t* c = (const uint8_t*)c_;
    for (int i = 0; i < 4; i++) {
        int64_t s = (int64_t)vmx_w(c, i) + (int64_t)vmx_h(a, 2 * i) * vmx_h(b, 2 * i)
                  + (int64_t)vmx_h(a, 2 * i + 1) * vmx_h(b, 2 * i + 1);
        vmx_sw(r, i, vmx_sat_u(s, 0xFFFFFFFFll, vscr)); } VMX_OUT; }
VMX_INL void vmx_vmsumshm_c(VMX_D, VMX_A, VMX_B, VMX_C) { VMX_ARGS_PREP; const uint8_t* c = (const uint8_t*)c_;
    for (int i = 0; i < 4; i++) vmx_sw(r, i, (uint32_t)((int32_t)vmx_w(c, i)
        + (int32_t)(int16_t)vmx_h(a, 2 * i) * (int16_t)vmx_h(b, 2 * i)
        + (int32_t)(int16_t)vmx_h(a, 2 * i + 1) * (int16_t)vmx_h(b, 2 * i + 1)));
    VMX_OUT; }
#if defined(__aarch64__) && !defined(VMX_NO_NEON)
VMX_INL void vmx_vmsumubm(VMX_D, VMX_A, VMX_B, VMX_C) {
    const uint8x16_t x = vld1q_u8((const uint8_t*)a_), y = vld1q_u8((const uint8_t*)b_);
    const uint32x4_t c = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)c_)));
    const uint32x4_t lo = vpaddlq_u16(vmull_u8(vget_low_u8(x), vget_low_u8(y)));
    const uint32x4_t hi = vpaddlq_u16(vmull_high_u8(x, y));
    vst1q_u8((uint8_t*)d_, vrev32q_u8(vreinterpretq_u8_u32(vaddq_u32(c, vpaddq_u32(lo, hi))))); }
VMX_INL void vmx_vmsummbm(VMX_D, VMX_A, VMX_B, VMX_C) {
    const int8x16_t x = vld1q_s8((const int8_t*)a_);
    const uint8x16_t y = vld1q_u8((const uint8_t*)b_);
    const int32x4_t c = vreinterpretq_s32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)c_)));
    const int32x4_t lo = vpaddlq_s16(vmulq_s16(vmovl_s8(vget_low_s8(x)), vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(y)))));
    const int32x4_t hi = vpaddlq_s16(vmulq_s16(vmovl_high_s8(x), vreinterpretq_s16_u16(vmovl_high_u8(y))));
    vst1q_u8((uint8_t*)d_, vrev32q_u8(vreinterpretq_u8_s32(vaddq_s32(c, vpaddq_s32(lo, hi))))); }
VMX_INL void vmx_vmsumuhm(VMX_D, VMX_A, VMX_B, VMX_C) {
    const uint16x8_t x = vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)a_))),
                     y = vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)b_)));
    const uint32x4_t c = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)c_)));
    const uint32x4_t lo = vmull_u16(vget_low_u16(x), vget_low_u16(y));
    const uint32x4_t hi = vmull_high_u16(x, y);
    vst1q_u8((uint8_t*)d_, vrev32q_u8(vreinterpretq_u8_u32(vaddq_u32(c, vpaddq_u32(lo, hi))))); }
VMX_INL void vmx_vmsumshm(VMX_D, VMX_A, VMX_B, VMX_C) {
    const int16x8_t x = vreinterpretq_s16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)a_))),
                    y = vreinterpretq_s16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)b_)));
    const int32x4_t c = vreinterpretq_s32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)c_)));
    const int32x4_t lo = vmull_s16(vget_low_s16(x), vget_low_s16(y));
    const int32x4_t hi = vmull_high_s16(x, y);
    vst1q_u8((uint8_t*)d_, vrev32q_u8(vreinterpretq_u8_s32(vaddq_s32(c, vpaddq_s32(lo, hi))))); }
#else
VMX_INL void vmx_vmsumubm(VMX_D, VMX_A, VMX_B, VMX_C) { vmx_vmsumubm_c(d_, a_, b_, c_); }
VMX_INL void vmx_vmsummbm(VMX_D, VMX_A, VMX_B, VMX_C) { vmx_vmsummbm_c(d_, a_, b_, c_); }
VMX_INL void vmx_vmsumuhm(VMX_D, VMX_A, VMX_B, VMX_C) { vmx_vmsumuhm_c(d_, a_, b_, c_); }
VMX_INL void vmx_vmsumshm(VMX_D, VMX_A, VMX_B, VMX_C) { vmx_vmsumshm_c(d_, a_, b_, c_); }
#endif
VMX_INL void vmx_vmsumshs(VMX_D, VMX_A, VMX_B, VMX_C, uint32_t* vscr) { VMX_ARGS_PREP; const uint8_t* c = (const uint8_t*)c_;
    for (int i = 0; i < 4; i++) {
        int64_t s = (int64_t)(int32_t)vmx_w(c, i) + (int64_t)(int16_t)vmx_h(a, 2 * i) * (int16_t)vmx_h(b, 2 * i)
                  + (int64_t)(int16_t)vmx_h(a, 2 * i + 1) * (int16_t)vmx_h(b, 2 * i + 1);
        vmx_sw(r, i, (uint32_t)vmx_sat_s(s, INT32_MIN, INT32_MAX, vscr)); } VMX_OUT; }

/* ---- sums across ---- */
VMX_INL void vmx_vsum4ubs(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { VMX_ARGS_PREP;
    for (int i = 0; i < 4; i++) { int64_t s = vmx_w(b, i);
        for (int j = 0; j < 4; j++) s += a[4 * i + j];
        vmx_sw(r, i, vmx_sat_u(s, 0xFFFFFFFFll, vscr)); } VMX_OUT; }
VMX_INL void vmx_vsum4sbs(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { VMX_ARGS_PREP;
    for (int i = 0; i < 4; i++) { int64_t s = (int32_t)vmx_w(b, i);
        for (int j = 0; j < 4; j++) s += (int8_t)a[4 * i + j];
        vmx_sw(r, i, (uint32_t)vmx_sat_s(s, INT32_MIN, INT32_MAX, vscr)); } VMX_OUT; }
VMX_INL void vmx_vsum4shs(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { VMX_ARGS_PREP;
    for (int i = 0; i < 4; i++) {
        int64_t s = (int64_t)(int32_t)vmx_w(b, i) + (int16_t)vmx_h(a, 2 * i) + (int16_t)vmx_h(a, 2 * i + 1);
        vmx_sw(r, i, (uint32_t)vmx_sat_s(s, INT32_MIN, INT32_MAX, vscr)); } VMX_OUT; }
VMX_INL void vmx_vsum2sws(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { VMX_ARGS_PREP;
    memset(r, 0, 16);
    for (int i = 0; i < 2; i++) {
        int64_t s = (int64_t)(int32_t)vmx_w(a, 2 * i) + (int32_t)vmx_w(a, 2 * i + 1) + (int32_t)vmx_w(b, 2 * i + 1);
        vmx_sw(r, 2 * i + 1, (uint32_t)vmx_sat_s(s, INT32_MIN, INT32_MAX, vscr)); } VMX_OUT; }
VMX_INL void vmx_vsumsws(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { VMX_ARGS_PREP;
    memset(r, 0, 16);
    int64_t s = (int32_t)vmx_w(b, 3);
    for (int i = 0; i < 4; i++) s += (int32_t)vmx_w(a, i);
    vmx_sw(r, 3, (uint32_t)vmx_sat_s(s, INT32_MIN, INT32_MAX, vscr)); VMX_OUT; }

/* ---- packs: A's elements fill the high half, B's the low half ---- */
#define VMX_PACK(name, n, get, set, conv) \
VMX_INL void name(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { VMX_ARGS_PREP; (void)vscr; \
    for (int i = 0; i < n; i++) { int64_t x = get(a, i); set(r, i, conv); } \
    for (int i = 0; i < n; i++) { int64_t x = get(b, i); set(r, n + i, conv); } VMX_OUT; }
VMX_PACK(vmx_vpkuhum_c, 8, vmx_h, vmx_sb, (uint8_t)x)
VMX_PACK(vmx_vpkuwum_c, 4, vmx_w, vmx_sh, (uint16_t)x)
#if defined(__aarch64__) && !defined(VMX_NO_NEON)
VMX_INL void vmx_vpkuhum(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { (void)vscr;
    vst1q_u8((uint8_t*)d_, vuzp2q_u8(vld1q_u8((const uint8_t*)a_), vld1q_u8((const uint8_t*)b_))); }
VMX_INL void vmx_vpkuwum(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { (void)vscr;
    vst1q_u8((uint8_t*)d_, vreinterpretq_u8_u16(vuzp2q_u16(vreinterpretq_u16_u8(vld1q_u8((const uint8_t*)a_)),
                                                           vreinterpretq_u16_u8(vld1q_u8((const uint8_t*)b_))))); }
#else
VMX_INL void vmx_vpkuhum(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { vmx_vpkuhum_c(d_, a_, b_, vscr); }
VMX_INL void vmx_vpkuwum(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { vmx_vpkuwum_c(d_, a_, b_, vscr); }
#endif
VMX_PACK(vmx_vpkuhus_c, 8, vmx_h, vmx_sb, (uint8_t)vmx_sat_u(x, 0xFF, vscr))
VMX_PACK(vmx_vpkuwus_c, 4, vmx_w, vmx_sh, (uint16_t)vmx_sat_u(x, 0xFFFF, vscr))
VMX_PACK(vmx_vpkshus_c, 8, vmx_h, vmx_sb, (uint8_t)vmx_sat_u((int16_t)x, 0xFF, vscr))
VMX_PACK(vmx_vpkswus_c, 4, vmx_w, vmx_sh, (uint16_t)vmx_sat_u((int32_t)x, 0xFFFF, vscr))
VMX_PACK(vmx_vpkshss_c, 8, vmx_h, vmx_sb, (uint8_t)vmx_sat_s((int16_t)x, -128, 127, vscr))
VMX_PACK(vmx_vpkswss_c, 4, vmx_w, vmx_sh, (uint16_t)vmx_sat_s((int32_t)x, -32768, 32767, vscr))
#if defined(__aarch64__) && !defined(VMX_NO_NEON)
VMX_INL void vmx_vpkuhus(VMX_D, VMX_A, VMX_B, uint32_t* vscr) {
    const uint16x8_t x = vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)a_))),
                     y = vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)b_)));
    if (__builtin_expect(vmaxvq_u16(vorrq_u16(x, y)) > 0xFFu, 0)) *vscr |= VMX_SAT;
    vst1q_u8((uint8_t*)d_, vcombine_u8(vqmovn_u16(x), vqmovn_u16(y))); }
VMX_INL void vmx_vpkuwus(VMX_D, VMX_A, VMX_B, uint32_t* vscr) {
    const uint32x4_t x = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)a_))),
                     y = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)b_)));
    if (__builtin_expect(vmaxvq_u32(vorrq_u32(x, y)) > 0xFFFFu, 0)) *vscr |= VMX_SAT;
    vst1q_u8((uint8_t*)d_, vrev16q_u8(vreinterpretq_u8_u16(vcombine_u16(vqmovn_u32(x), vqmovn_u32(y))))); }
VMX_INL void vmx_vpkshus(VMX_D, VMX_A, VMX_B, uint32_t* vscr) {
    const int16x8_t x = vreinterpretq_s16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)a_))),
                    y = vreinterpretq_s16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)b_)));
    if (__builtin_expect(vminvq_s16(vminq_s16(x, y)) < 0 || vmaxvq_s16(vmaxq_s16(x, y)) > 255, 0)) *vscr |= VMX_SAT;
    vst1q_u8((uint8_t*)d_, vcombine_u8(vqmovun_s16(x), vqmovun_s16(y))); }
VMX_INL void vmx_vpkswus(VMX_D, VMX_A, VMX_B, uint32_t* vscr) {
    const int32x4_t x = vreinterpretq_s32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)a_))),
                    y = vreinterpretq_s32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)b_)));
    if (__builtin_expect(vminvq_s32(vminq_s32(x, y)) < 0 || vmaxvq_s32(vmaxq_s32(x, y)) > 65535, 0)) *vscr |= VMX_SAT;
    vst1q_u8((uint8_t*)d_, vrev16q_u8(vreinterpretq_u8_u16(vcombine_u16(vqmovun_s32(x), vqmovun_s32(y))))); }
VMX_INL void vmx_vpkshss(VMX_D, VMX_A, VMX_B, uint32_t* vscr) {
    const int16x8_t x = vreinterpretq_s16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)a_))),
                    y = vreinterpretq_s16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)b_)));
    if (__builtin_expect(vminvq_s16(vminq_s16(x, y)) < -128 || vmaxvq_s16(vmaxq_s16(x, y)) > 127, 0)) *vscr |= VMX_SAT;
    vst1q_s8((int8_t*)d_, vcombine_s8(vqmovn_s16(x), vqmovn_s16(y))); }
VMX_INL void vmx_vpkswss(VMX_D, VMX_A, VMX_B, uint32_t* vscr) {
    const int32x4_t x = vreinterpretq_s32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)a_))),
                    y = vreinterpretq_s32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)b_)));
    if (__builtin_expect(vminvq_s32(vminq_s32(x, y)) < -32768 || vmaxvq_s32(vmaxq_s32(x, y)) > 32767, 0)) *vscr |= VMX_SAT;
    vst1q_u8((uint8_t*)d_, vrev16q_u8(vreinterpretq_u8_s16(vcombine_s16(vqmovn_s32(x), vqmovn_s32(y))))); }
#else
VMX_INL void vmx_vpkuhus(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { vmx_vpkuhus_c(d_, a_, b_, vscr); }
VMX_INL void vmx_vpkuwus(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { vmx_vpkuwus_c(d_, a_, b_, vscr); }
VMX_INL void vmx_vpkshus(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { vmx_vpkshus_c(d_, a_, b_, vscr); }
VMX_INL void vmx_vpkswus(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { vmx_vpkswus_c(d_, a_, b_, vscr); }
VMX_INL void vmx_vpkshss(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { vmx_vpkshss_c(d_, a_, b_, vscr); }
VMX_INL void vmx_vpkswss(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { vmx_vpkswss_c(d_, a_, b_, vscr); }
#endif
VMX_PACK(vmx_vpkpx, 4, vmx_w, vmx_sh, (uint16_t)(((x >> 24) & 1) << 15 | ((x >> 19) & 0x1F) << 10 |
                                                 ((x >> 11) & 0x1F) << 5 | ((x >> 3) & 0x1F)))

/* ---- unpacks (sign-extend; pixel 1:5:5:5 -> 8:8:8:8) ---- */
VMX_INL void vmx_vupkpx(VMX_D, VMX_B, int lo) { const uint8_t* b = (const uint8_t*)b_; uint8_t r[16];
    for (int i = 0; i < 4; i++) { uint16_t h = vmx_h(b, i + 4 * lo);
        r[4 * i] = (h & 0x8000) ? 0xFF : 0; r[4 * i + 1] = (h >> 10) & 0x1F;
        r[4 * i + 2] = (h >> 5) & 0x1F; r[4 * i + 3] = h & 0x1F; } VMX_OUT; }
VMX_INL void vmx_vupksb_c(VMX_D, VMX_B, int lo) { const uint8_t* b = (const uint8_t*)b_; uint8_t r[16];
    for (int i = 0; i < 8; i++) vmx_sh(r, i, (uint16_t)(int16_t)(int8_t)b[i + 8 * lo]); VMX_OUT; }
VMX_INL void vmx_vupksh_c(VMX_D, VMX_B, int lo) { const uint8_t* b = (const uint8_t*)b_; uint8_t r[16];
    for (int i = 0; i < 4; i++) vmx_sw(r, i, (uint32_t)(int32_t)(int16_t)vmx_h(b, i + 4 * lo)); VMX_OUT; }
#if defined(__aarch64__) && !defined(VMX_NO_NEON)
VMX_INL void vmx_vupksb(VMX_D, VMX_B, int lo) {
    vst1q_u8((uint8_t*)d_, vrev16q_u8(vreinterpretq_u8_s16(vmovl_s8(vld1_s8((const int8_t*)b_ + 8 * lo))))); }
VMX_INL void vmx_vupksh(VMX_D, VMX_B, int lo) {
    const int16x4_t h = vreinterpret_s16_u8(vrev16_u8(vld1_u8((const uint8_t*)b_ + 8 * lo)));
    vst1q_u8((uint8_t*)d_, vrev32q_u8(vreinterpretq_u8_s32(vmovl_s16(h)))); }
#else
VMX_INL void vmx_vupksb(VMX_D, VMX_B, int lo) { vmx_vupksb_c(d_, b_, lo); }
VMX_INL void vmx_vupksh(VMX_D, VMX_B, int lo) { vmx_vupksh_c(d_, b_, lo); }
#endif

/* ---- whole-vector shifts ---- */
/* vsl / vsr: RPCS3 shifts each byte by that byte's own count (B byte & 7),
 * funnelling bits in from the neighbour; with all counts equal (the ISA's
 * defined case) this is the 128-bit shift. */
VMX_INL void vmx_vsl(VMX_D, VMX_A, VMX_B) { VMX_ARGS_PREP;
    for (int i = 0; i < 16; i++) { int s = b[i] & 7; uint8_t nx = i < 15 ? a[i + 1] : 0;
        r[i] = (uint8_t)((a[i] << s) | (s ? nx >> (8 - s) : 0)); } VMX_OUT; }
VMX_INL void vmx_vsr(VMX_D, VMX_A, VMX_B) { VMX_ARGS_PREP;
    for (int i = 0; i < 16; i++) { int s = b[i] & 7; uint8_t pv = i > 0 ? a[i - 1] : 0;
        r[i] = (uint8_t)((a[i] >> s) | (s ? pv << (8 - s) : 0)); } VMX_OUT; }
/* vslo / vsro: by octets, count from bits 1:4 of B's last byte */
VMX_INL void vmx_vslo_c(VMX_D, VMX_A, VMX_B) { VMX_ARGS_PREP; int n = (b[15] >> 3) & 15;
    for (int i = 0; i < 16; i++) r[i] = i + n < 16 ? a[i + n] : 0; VMX_OUT; }
VMX_INL void vmx_vsro_c(VMX_D, VMX_A, VMX_B) { VMX_ARGS_PREP; int n = (b[15] >> 3) & 15;
    for (int i = 0; i < 16; i++) r[i] = i - n >= 0 ? a[i - n] : 0; VMX_OUT; }
#if defined(__aarch64__) && !defined(VMX_NO_NEON)
VMX_INL void vmx_vslo(VMX_D, VMX_A, VMX_B) {
    static const uint8_t iota[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
    const uint8_t n = (uint8_t)((((const uint8_t*)b_)[15] >> 3) & 15);
    vst1q_u8((uint8_t*)d_, vqtbl1q_u8(vld1q_u8((const uint8_t*)a_), vaddq_u8(vld1q_u8(iota), vdupq_n_u8(n)))); }
VMX_INL void vmx_vsro(VMX_D, VMX_A, VMX_B) {
    static const uint8_t iota[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
    const uint8_t n = (uint8_t)((((const uint8_t*)b_)[15] >> 3) & 15);
    vst1q_u8((uint8_t*)d_, vqtbl1q_u8(vld1q_u8((const uint8_t*)a_), vsubq_u8(vld1q_u8(iota), vdupq_n_u8(n)))); }
#else
VMX_INL void vmx_vslo(VMX_D, VMX_A, VMX_B) { vmx_vslo_c(d_, a_, b_); }
VMX_INL void vmx_vsro(VMX_D, VMX_A, VMX_B) { vmx_vsro_c(d_, a_, b_); }
#endif

/* ======================================================================
 * floating point
 * ==================================================================== */

#define VMX_FBIN(name, op, flush_in) \
VMX_INL void name(VMX_D, VMX_A, VMX_B, uint32_t vscr) { VMX_ARGS_PREP; \
    for (int i = 0; i < 4; i++) { uint32_t x = vmx_w(a, i), y = vmx_w(b, i); \
        if (flush_in) { x = vmx_flush(x, vscr); y = vmx_flush(y, vscr); } \
        uint32_t z = vmx_u(op); vmx_sw(r, i, vmx_flush(vmx_vnan2(z, x, y), vscr)); } VMX_OUT; }

VMX_INL float vmx_maxf(float x, float y) {
    if (x != x || y != y) return x + y;
    if (x == 0 && y == 0) return signbit(x) ? y : x;      /* max(-0,+0) = +0 */
    return x > y ? x : y;
}
VMX_INL float vmx_minf(float x, float y) {
    if (x != x || y != y) return x + y;
    if (x == 0 && y == 0) return signbit(x) ? x : y;      /* min(-0,+0) = -0 */
    return x < y ? x : y;
}
VMX_FBIN(vmx_vaddfp_c, vmx_f(x) + vmx_f(y), 1)
VMX_FBIN(vmx_vsubfp_c, vmx_f(x) - vmx_f(y), 1)
VMX_FBIN(vmx_vmaxfp_c, vmx_maxf(vmx_f(x), vmx_f(y)), 0)
VMX_FBIN(vmx_vminfp_c, vmx_minf(vmx_f(x), vmx_f(y)), 0)

VMX_INL void vmx_vmaddfp_c(VMX_D, VMX_A, VMX_B, VMX_C, uint32_t vscr) { VMX_ARGS_PREP; const uint8_t* c = (const uint8_t*)c_;
    for (int i = 0; i < 4; i++) {
        float x = vmx_f(vmx_flush(vmx_w(a, i), vscr)), y = vmx_f(vmx_flush(vmx_w(b, i), vscr)),
              z = vmx_f(vmx_flush(vmx_w(c, i), vscr));
        vmx_sw(r, i, vmx_flush(vmx_fix(vmx_u(fmaf(x, z, y))), vscr)); } VMX_OUT; }
VMX_INL void vmx_vnmsubfp_c(VMX_D, VMX_A, VMX_B, VMX_C, uint32_t vscr) { VMX_ARGS_PREP; const uint8_t* c = (const uint8_t*)c_;
    for (int i = 0; i < 4; i++) {
        float x = vmx_f(vmx_flush(vmx_w(a, i), vscr)), y = vmx_f(vmx_flush(vmx_w(b, i), vscr)),
              z = vmx_f(vmx_flush(vmx_w(c, i), vscr));
        vmx_sw(r, i, vmx_flush(vmx_fix(vmx_u(-fmaf(x, z, -y))), vscr)); } VMX_OUT; }

/* The four hot float ops (vmaddfp alone was ~11% of inFamous 2's main thread on
 * a phone, as an out-of-line byte-wise loop): NEON on arm64, bit-identical to
 * the scalar *_c forms above, which stay the reference (VMX_NO_NEON selects
 * them; tests/conformance checks one against the other). Same steps lane by
 * lane: NJ flush of the inputs, the IEEE op (fused for the multiply-adds),
 * NaN fix-up, NJ flush of the result. */
#if defined(__aarch64__) && !defined(VMX_NO_NEON)
#define VMX_NINL static inline __attribute__((always_inline))
VMX_NINL uint32x4_t vmx_n_ld(const void* p) { return vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)p))); }
VMX_NINL void vmx_n_st(void* p, uint32x4_t v) { vst1q_u8((uint8_t*)p, vrev32q_u8(vreinterpretq_u8_u32(v))); }
VMX_NINL uint32x4_t vmx_n_flush(uint32x4_t x, uint32_t vscr) {
    if (!(vscr & VMX_NJ)) return x;
    const uint32x4_t tiny = vceqq_u32(vandq_u32(x, vdupq_n_u32(0x7F800000u)), vdupq_n_u32(0));
    return vbslq_u32(tiny, vandq_u32(x, vdupq_n_u32(0x80000000u)), x);
}
VMX_NINL uint32x4_t vmx_n_isnan(uint32x4_t x) {
    return vcgtq_u32(vandq_u32(x, vdupq_n_u32(0x7FFFFFFFu)), vdupq_n_u32(0x7F800000u));
}
VMX_NINL uint32x4_t vmx_n_fix(uint32x4_t r) { return vbslq_u32(vmx_n_isnan(r), vdupq_n_u32(0x7FC00000u), r); }
VMX_NINL uint32x4_t vmx_n_nan2(uint32x4_t r, uint32x4_t a, uint32x4_t b) {
    const uint32x4_t q = vdupq_n_u32(0x7FC00000u);
    r = vmx_n_fix(r);
    r = vbslq_u32(vmx_n_isnan(b), vorrq_u32(b, q), r);
    return vbslq_u32(vmx_n_isnan(a), vorrq_u32(a, q), r);
}
VMX_NINL uint32x4_t vmx_n_nan1(uint32x4_t r, uint32x4_t b) {
    const uint32x4_t q = vdupq_n_u32(0x7FC00000u);
    return vbslq_u32(vmx_n_isnan(b), vorrq_u32(b, q), vmx_n_fix(r));
}
#define VMX_NF(v) vreinterpretq_f32_u32(v)
#define VMX_NU(v) vreinterpretq_u32_f32(v)
VMX_NINL void vmx_vaddfp(VMX_D, VMX_A, VMX_B, uint32_t vscr) {
    const uint32x4_t x = vmx_n_flush(vmx_n_ld(a_), vscr), y = vmx_n_flush(vmx_n_ld(b_), vscr);
    vmx_n_st(d_, vmx_n_flush(vmx_n_nan2(VMX_NU(vaddq_f32(VMX_NF(x), VMX_NF(y))), x, y), vscr)); }
VMX_NINL void vmx_vsubfp(VMX_D, VMX_A, VMX_B, uint32_t vscr) {
    const uint32x4_t x = vmx_n_flush(vmx_n_ld(a_), vscr), y = vmx_n_flush(vmx_n_ld(b_), vscr);
    vmx_n_st(d_, vmx_n_flush(vmx_n_nan2(VMX_NU(vsubq_f32(VMX_NF(x), VMX_NF(y))), x, y), vscr)); }
VMX_NINL void vmx_vmaxfp(VMX_D, VMX_A, VMX_B, uint32_t vscr) {
    const uint32x4_t x = vmx_n_ld(a_), y = vmx_n_ld(b_);
    const uint32x4_t zb = vceqq_u32(vorrq_u32(vshlq_n_u32(x, 1), vshlq_n_u32(y, 1)), vdupq_n_u32(0));
    const uint32x4_t r = vbslq_u32(zb, vandq_u32(x, y), vbslq_u32(vcgtq_f32(VMX_NF(x), VMX_NF(y)), x, y));
    vmx_n_st(d_, vmx_n_flush(vmx_n_nan2(r, x, y), vscr)); }
VMX_NINL void vmx_vminfp(VMX_D, VMX_A, VMX_B, uint32_t vscr) {
    const uint32x4_t x = vmx_n_ld(a_), y = vmx_n_ld(b_);
    const uint32x4_t zb = vceqq_u32(vorrq_u32(vshlq_n_u32(x, 1), vshlq_n_u32(y, 1)), vdupq_n_u32(0));
    const uint32x4_t r = vbslq_u32(zb, vorrq_u32(x, y), vbslq_u32(vcltq_f32(VMX_NF(x), VMX_NF(y)), x, y));
    vmx_n_st(d_, vmx_n_flush(vmx_n_nan2(r, x, y), vscr)); }
/* vmaddfp d = a*c + b; vnmsubfp d = -(a*c - b), negated after the fused op so a
 * zero result keeps the scalar form's sign. */
VMX_NINL void vmx_vmaddfp(VMX_D, VMX_A, VMX_B, VMX_C, uint32_t vscr) {
    const float32x4_t x = VMX_NF(vmx_n_flush(vmx_n_ld(a_), vscr)), y = VMX_NF(vmx_n_flush(vmx_n_ld(b_), vscr)),
                      z = VMX_NF(vmx_n_flush(vmx_n_ld(c_), vscr));
    vmx_n_st(d_, vmx_n_flush(vmx_n_fix(VMX_NU(vfmaq_f32(y, x, z))), vscr)); }
VMX_NINL void vmx_vnmsubfp(VMX_D, VMX_A, VMX_B, VMX_C, uint32_t vscr) {
    const float32x4_t x = VMX_NF(vmx_n_flush(vmx_n_ld(a_), vscr)), y = VMX_NF(vmx_n_flush(vmx_n_ld(b_), vscr)),
                      z = VMX_NF(vmx_n_flush(vmx_n_ld(c_), vscr));
    vmx_n_st(d_, vmx_n_flush(vmx_n_fix(VMX_NU(vnegq_f32(vfmaq_f32(vnegq_f32(y), x, z)))), vscr)); }
#undef VMX_NF
#undef VMX_NU
#elif defined(VMX_SIMD_SSE_FMA)
/* Four-lane SSE4.1+FMA forms for x86-64 builds (from undecuple/loom patch 2236). */
#define VMX_SINL static inline __attribute__((always_inline))
VMX_SINL __m128i vmx_s_bswap(__m128i v) {
    return _mm_shuffle_epi8(v, _mm_set_epi8(12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3));
}
VMX_SINL __m128i vmx_s_flush(__m128i x, uint32_t vscr) {
    if (!(vscr & VMX_NJ)) return x;
    const __m128i den = _mm_cmpeq_epi32(_mm_and_si128(x, _mm_set1_epi32(0x7F800000)), _mm_setzero_si128());
    return _mm_blendv_epi8(x, _mm_and_si128(x, _mm_set1_epi32((int)0x80000000u)), den);
}
VMX_SINL __m128 vmx_s_ld(const void* p, uint32_t vscr) {
    return _mm_castsi128_ps(vmx_s_flush(vmx_s_bswap(_mm_loadu_si128((const __m128i*)p)), vscr));
}
VMX_SINL void vmx_s_st(void* p, __m128 r, uint32_t vscr) {
    _mm_storeu_si128((__m128i*)p, vmx_s_bswap(vmx_s_flush(_mm_castps_si128(r), vscr)));
}
VMX_SINL __m128 vmx_s_fix(__m128 r) {
    return _mm_blendv_ps(r, _mm_castsi128_ps(_mm_set1_epi32(0x7FC00000)), _mm_cmpunord_ps(r, r));
}
VMX_SINL __m128 vmx_s_nan2(__m128 r, __m128 a, __m128 b) {
    const __m128 q = _mm_castsi128_ps(_mm_set1_epi32(0x7FC00000));
    r = vmx_s_fix(r);
    r = _mm_blendv_ps(r, _mm_or_ps(b, q), _mm_cmpunord_ps(b, b));
    return _mm_blendv_ps(r, _mm_or_ps(a, q), _mm_cmpunord_ps(a, a));
}
VMX_SINL void vmx_vaddfp(VMX_D, VMX_A, VMX_B, uint32_t vscr) {
    const __m128 a = vmx_s_ld(a_, vscr), b = vmx_s_ld(b_, vscr);
    vmx_s_st(d_, vmx_s_nan2(_mm_add_ps(a, b), a, b), vscr);
}
VMX_SINL void vmx_vsubfp(VMX_D, VMX_A, VMX_B, uint32_t vscr) {
    const __m128 a = vmx_s_ld(a_, vscr), b = vmx_s_ld(b_, vscr);
    vmx_s_st(d_, vmx_s_nan2(_mm_sub_ps(a, b), a, b), vscr);
}
VMX_SINL void vmx_vmaddfp(VMX_D, VMX_A, VMX_B, VMX_C, uint32_t vscr) {
    const __m128 a = vmx_s_ld(a_, vscr), b = vmx_s_ld(b_, vscr), c = vmx_s_ld(c_, vscr);
    vmx_s_st(d_, vmx_s_fix(_mm_fmadd_ps(a, c, b)), vscr);
}
VMX_SINL void vmx_vnmsubfp(VMX_D, VMX_A, VMX_B, VMX_C, uint32_t vscr) {
    const __m128 a = vmx_s_ld(a_, vscr), b = vmx_s_ld(b_, vscr), c = vmx_s_ld(c_, vscr);
    vmx_s_st(d_, vmx_s_fix(_mm_xor_ps(_mm_fmsub_ps(a, c, b), _mm_set1_ps(-0.0f))), vscr);
}
VMX_INL void vmx_vmaxfp(VMX_D, VMX_A, VMX_B, uint32_t vscr) { vmx_vmaxfp_c(d_, a_, b_, vscr); }
VMX_INL void vmx_vminfp(VMX_D, VMX_A, VMX_B, uint32_t vscr) { vmx_vminfp_c(d_, a_, b_, vscr); }
#else
VMX_INL void vmx_vaddfp(VMX_D, VMX_A, VMX_B, uint32_t vscr) { vmx_vaddfp_c(d_, a_, b_, vscr); }
VMX_INL void vmx_vsubfp(VMX_D, VMX_A, VMX_B, uint32_t vscr) { vmx_vsubfp_c(d_, a_, b_, vscr); }
VMX_INL void vmx_vmaxfp(VMX_D, VMX_A, VMX_B, uint32_t vscr) { vmx_vmaxfp_c(d_, a_, b_, vscr); }
VMX_INL void vmx_vminfp(VMX_D, VMX_A, VMX_B, uint32_t vscr) { vmx_vminfp_c(d_, a_, b_, vscr); }
VMX_INL void vmx_vmaddfp(VMX_D, VMX_A, VMX_B, VMX_C, uint32_t vscr) { vmx_vmaddfp_c(d_, a_, b_, c_, vscr); }
VMX_INL void vmx_vnmsubfp(VMX_D, VMX_A, VMX_B, VMX_C, uint32_t vscr) { vmx_vnmsubfp_c(d_, a_, b_, c_, vscr); }
#endif

#define VMX_FUN(name, expr, flush_in, nanmode) \
VMX_INL void name(VMX_D, VMX_B, uint32_t vscr) { const uint8_t* b = (const uint8_t*)b_; uint8_t r[16]; \
    for (int i = 0; i < 4; i++) { uint32_t y = vmx_w(b, i); if (flush_in) y = vmx_flush(y, vscr); \
        float f = vmx_f(y); uint32_t z = vmx_u(expr); \
        vmx_sw(r, i, nanmode == 2 ? vmx_flush(vmx_vnan1(z, y), vscr) : vmx_fix(z)); } VMX_OUT; }
VMX_FUN(vmx_vrefp_c, 1.0f / f, 1, 2)
VMX_FUN(vmx_vrsqrtefp_c, 1.0f / sqrtf(f), 1, 2)
#if defined(__aarch64__) && !defined(VMX_NO_NEON)
VMX_NINL void vmx_vrefp(VMX_D, VMX_B, uint32_t vscr) {
    const uint32x4_t y = vmx_n_flush(vmx_n_ld(b_), vscr);
    vmx_n_st(d_, vmx_n_flush(vmx_n_nan1(vreinterpretq_u32_f32(vdivq_f32(vdupq_n_f32(1.0f), vreinterpretq_f32_u32(y))), y), vscr)); }
VMX_NINL void vmx_vrsqrtefp(VMX_D, VMX_B, uint32_t vscr) {
    const uint32x4_t y = vmx_n_flush(vmx_n_ld(b_), vscr);
    vmx_n_st(d_, vmx_n_flush(vmx_n_nan1(vreinterpretq_u32_f32(vdivq_f32(vdupq_n_f32(1.0f), vsqrtq_f32(vreinterpretq_f32_u32(y)))), y), vscr)); }
#else
VMX_INL void vmx_vrefp(VMX_D, VMX_B, uint32_t vscr) { vmx_vrefp_c(d_, b_, vscr); }
VMX_INL void vmx_vrsqrtefp(VMX_D, VMX_B, uint32_t vscr) { vmx_vrsqrtefp_c(d_, b_, vscr); }
#endif
VMX_FUN(vmx_vexptefp, exp2f(f), 0, 1)
VMX_FUN(vmx_vlogefp, log2f(f), 0, 1)
VMX_FUN(vmx_vrfin_c, nearbyintf(f), 0, 2)      /* host default rounding: to nearest even */
VMX_FUN(vmx_vrfiz_c, truncf(f), 0, 2)
VMX_FUN(vmx_vrfip_c, ceilf(f), 1, 2)
VMX_FUN(vmx_vrfim_c, floorf(f), 1, 2)
#if defined(__aarch64__) && !defined(VMX_NO_NEON)
VMX_NINL void vmx_vrfin(VMX_D, VMX_B, uint32_t vscr) {
    const uint32x4_t y = vmx_n_ld(b_);
    vmx_n_st(d_, vmx_n_flush(vmx_n_nan1(vreinterpretq_u32_f32(vrndnq_f32(vreinterpretq_f32_u32(y))), y), vscr)); }
VMX_NINL void vmx_vrfiz(VMX_D, VMX_B, uint32_t vscr) {
    const uint32x4_t y = vmx_n_ld(b_);
    vmx_n_st(d_, vmx_n_flush(vmx_n_nan1(vreinterpretq_u32_f32(vrndq_f32(vreinterpretq_f32_u32(y))), y), vscr)); }
VMX_NINL void vmx_vrfip(VMX_D, VMX_B, uint32_t vscr) {
    const uint32x4_t y = vmx_n_flush(vmx_n_ld(b_), vscr);
    vmx_n_st(d_, vmx_n_flush(vmx_n_nan1(vreinterpretq_u32_f32(vrndpq_f32(vreinterpretq_f32_u32(y))), y), vscr)); }
VMX_NINL void vmx_vrfim(VMX_D, VMX_B, uint32_t vscr) {
    const uint32x4_t y = vmx_n_flush(vmx_n_ld(b_), vscr);
    vmx_n_st(d_, vmx_n_flush(vmx_n_nan1(vreinterpretq_u32_f32(vrndmq_f32(vreinterpretq_f32_u32(y))), y), vscr)); }
#else
VMX_INL void vmx_vrfin(VMX_D, VMX_B, uint32_t vscr) { vmx_vrfin_c(d_, b_, vscr); }
VMX_INL void vmx_vrfiz(VMX_D, VMX_B, uint32_t vscr) { vmx_vrfiz_c(d_, b_, vscr); }
VMX_INL void vmx_vrfip(VMX_D, VMX_B, uint32_t vscr) { vmx_vrfip_c(d_, b_, vscr); }
VMX_INL void vmx_vrfim(VMX_D, VMX_B, uint32_t vscr) { vmx_vrfim_c(d_, b_, vscr); }
#endif

/* int <-> float with a 2^uimm scale */
VMX_INL void vmx_vcfux_c(VMX_D, VMX_B, unsigned uimm) { const uint8_t* b = (const uint8_t*)b_; uint8_t r[16];
    for (int i = 0; i < 4; i++) vmx_sw(r, i, vmx_u(ldexpf((float)vmx_w(b, i), -(int)uimm))); VMX_OUT; }
VMX_INL void vmx_vcfsx_c(VMX_D, VMX_B, unsigned uimm) { const uint8_t* b = (const uint8_t*)b_; uint8_t r[16];
    for (int i = 0; i < 4; i++) vmx_sw(r, i, vmx_u(ldexpf((float)(int32_t)vmx_w(b, i), -(int)uimm))); VMX_OUT; }
VMX_INL void vmx_vctsxs_c(VMX_D, VMX_B, unsigned uimm, uint32_t* vscr) { const uint8_t* b = (const uint8_t*)b_; uint8_t r[16];
    for (int i = 0; i < 4; i++) { float f = vmx_f(vmx_w(b, i)) * ldexpf(1.0f, (int)uimm); int32_t v;
        if (f != f) v = 0;
        else if (f < -2147483648.0f) { v = INT32_MIN; *vscr |= VMX_SAT; }
        else if (f >= 2147483648.0f) { v = INT32_MAX; *vscr |= VMX_SAT; }
        else v = (int32_t)f;
        vmx_sw(r, i, (uint32_t)v); } VMX_OUT; }
VMX_INL void vmx_vctuxs_c(VMX_D, VMX_B, unsigned uimm, uint32_t* vscr) { const uint8_t* b = (const uint8_t*)b_; uint8_t r[16];
    for (int i = 0; i < 4; i++) { float f = vmx_f(vmx_w(b, i)) * ldexpf(1.0f, (int)uimm); uint32_t v;
        if (f != f) v = 0;
        else if (f < 0.0f) { v = 0; *vscr |= VMX_SAT; }
        else if (f >= 4294967296.0f) { v = 0xFFFFFFFFu; *vscr |= VMX_SAT; }
        else v = (uint32_t)f;
        vmx_sw(r, i, v); } VMX_OUT; }
#if defined(__aarch64__) && !defined(VMX_NO_NEON)
VMX_NINL void vmx_vcfux(VMX_D, VMX_B, unsigned uimm) {
    const float sc = (uimm <= 126u) ? vmx_f((127u - uimm) << 23) : ldexpf(1.0f, -(int)uimm);
    vmx_n_st(d_, vreinterpretq_u32_f32(vmulq_f32(vcvtq_f32_u32(vmx_n_ld(b_)), vdupq_n_f32(sc)))); }
VMX_NINL void vmx_vcfsx(VMX_D, VMX_B, unsigned uimm) {
    const float sc = (uimm <= 126u) ? vmx_f((127u - uimm) << 23) : ldexpf(1.0f, -(int)uimm);
    vmx_n_st(d_, vreinterpretq_u32_f32(vmulq_f32(vcvtq_f32_s32(vreinterpretq_s32_u32(vmx_n_ld(b_))), vdupq_n_f32(sc)))); }
VMX_NINL void vmx_vctsxs(VMX_D, VMX_B, unsigned uimm, uint32_t* vscr) {
    const float sc = (uimm <= 127u) ? vmx_f((127u + uimm) << 23) : ldexpf(1.0f, (int)uimm);
    const float32x4_t f = vmulq_f32(vreinterpretq_f32_u32(vmx_n_ld(b_)), vdupq_n_f32(sc));
    const uint32x4_t sat = vorrq_u32(vcltq_f32(f, vdupq_n_f32(-2147483648.0f)), vcgeq_f32(f, vdupq_n_f32(2147483648.0f)));
    if (__builtin_expect(vmaxvq_u32(sat) != 0, 0)) *vscr |= VMX_SAT;
    vmx_n_st(d_, vreinterpretq_u32_s32(vcvtq_s32_f32(f))); }
VMX_NINL void vmx_vctuxs(VMX_D, VMX_B, unsigned uimm, uint32_t* vscr) {
    const float sc = (uimm <= 127u) ? vmx_f((127u + uimm) << 23) : ldexpf(1.0f, (int)uimm);
    const float32x4_t f = vmulq_f32(vreinterpretq_f32_u32(vmx_n_ld(b_)), vdupq_n_f32(sc));
    const uint32x4_t sat = vorrq_u32(vcltq_f32(f, vdupq_n_f32(0.0f)), vcgeq_f32(f, vdupq_n_f32(4294967296.0f)));
    if (__builtin_expect(vmaxvq_u32(sat) != 0, 0)) *vscr |= VMX_SAT;
    vmx_n_st(d_, vcvtq_u32_f32(f)); }
#else
VMX_INL void vmx_vcfux(VMX_D, VMX_B, unsigned uimm) { vmx_vcfux_c(d_, b_, uimm); }
VMX_INL void vmx_vcfsx(VMX_D, VMX_B, unsigned uimm) { vmx_vcfsx_c(d_, b_, uimm); }
VMX_INL void vmx_vctsxs(VMX_D, VMX_B, unsigned uimm, uint32_t* vscr) { vmx_vctsxs_c(d_, b_, uimm, vscr); }
VMX_INL void vmx_vctuxs(VMX_D, VMX_B, unsigned uimm, uint32_t* vscr) { vmx_vctuxs_c(d_, b_, uimm, vscr); }
#endif

/* ---- compares; record forms return the CR6 nibble [all, 0, none, 0] ---- */
#define VMX_CMP(name, cnt, get, set, test) \
VMX_INL uint32_t name(VMX_D, VMX_A, VMX_B) { VMX_ARGS_PREP; int all = 1, none = 1; \
    for (int i = 0; i < cnt; i++) { uint64_t x = get(a, i), y = get(b, i); (void)x; (void)y; int t = (test); \
        all &= t; none &= !t; set(r, i, t ? ~0ull : 0); } VMX_OUT; return (uint32_t)(all << 3 | none << 1); }
VMX_INL void vmx_sb64(uint8_t* v, int i, uint64_t x) { v[i] = (uint8_t)x; }
VMX_INL void vmx_sh64(uint8_t* v, int i, uint64_t x) { vmx_sh(v, i, (uint16_t)x); }
VMX_INL void vmx_sw64(uint8_t* v, int i, uint64_t x) { vmx_sw(v, i, (uint32_t)x); }
VMX_CMP(vmx_vcmpequb_c, 16, vmx_b, vmx_sb64, x == y)
VMX_CMP(vmx_vcmpequh_c, 8, vmx_h, vmx_sh64, x == y)
VMX_CMP(vmx_vcmpequw_c, 4, vmx_w, vmx_sw64, x == y)
VMX_CMP(vmx_vcmpgtub_c, 16, vmx_b, vmx_sb64, x > y)
VMX_CMP(vmx_vcmpgtuh_c, 8, vmx_h, vmx_sh64, x > y)
VMX_CMP(vmx_vcmpgtuw_c, 4, vmx_w, vmx_sw64, x > y)
VMX_CMP(vmx_vcmpgtsb_c, 16, vmx_b, vmx_sb64, (int8_t)x > (int8_t)y)
VMX_CMP(vmx_vcmpgtsh_c, 8, vmx_h, vmx_sh64, (int16_t)x > (int16_t)y)
VMX_CMP(vmx_vcmpgtsw_c, 4, vmx_w, vmx_sw64, (int32_t)x > (int32_t)y)
#if defined(__aarch64__) && !defined(VMX_NO_NEON)
VMX_NINL uint32_t vmx_n_cmp8_ret(void* d_, uint8x16_t t) {
    vst1q_u8((uint8_t*)d_, t);
    return (uint32_t)((vminvq_u8(t) != 0) << 3 | (vmaxvq_u8(t) == 0) << 1);
}
VMX_NINL uint32_t vmx_n_cmp16_ret(void* d_, uint16x8_t t) {
    vst1q_u8((uint8_t*)d_, vreinterpretq_u8_u16(t));
    return (uint32_t)((vminvq_u16(t) != 0) << 3 | (vmaxvq_u16(t) == 0) << 1);
}
VMX_NINL uint32_t vmx_vcmpequb(VMX_D, VMX_A, VMX_B) {
    return vmx_n_cmp8_ret(d_, vceqq_u8(vld1q_u8((const uint8_t*)a_), vld1q_u8((const uint8_t*)b_))); }
VMX_NINL uint32_t vmx_vcmpgtub(VMX_D, VMX_A, VMX_B) {
    return vmx_n_cmp8_ret(d_, vcgtq_u8(vld1q_u8((const uint8_t*)a_), vld1q_u8((const uint8_t*)b_))); }
VMX_NINL uint32_t vmx_vcmpgtsb(VMX_D, VMX_A, VMX_B) {
    return vmx_n_cmp8_ret(d_, vcgtq_s8(vld1q_s8((const int8_t*)a_), vld1q_s8((const int8_t*)b_))); }
VMX_NINL uint32_t vmx_vcmpequh(VMX_D, VMX_A, VMX_B) {
    return vmx_n_cmp16_ret(d_, vceqq_u16(vreinterpretq_u16_u8(vld1q_u8((const uint8_t*)a_)), vreinterpretq_u16_u8(vld1q_u8((const uint8_t*)b_)))); }
VMX_NINL uint32_t vmx_vcmpgtuh(VMX_D, VMX_A, VMX_B) {
    return vmx_n_cmp16_ret(d_, vcgtq_u16(vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)a_))), vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)b_))))); }
VMX_NINL uint32_t vmx_vcmpgtsh(VMX_D, VMX_A, VMX_B) {
    return vmx_n_cmp16_ret(d_, vcgtq_s16(vreinterpretq_s16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)a_))), vreinterpretq_s16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)b_))))); }
VMX_NINL uint32_t vmx_vcmpequw(VMX_D, VMX_A, VMX_B) {
    const uint32x4_t t = vceqq_u32(vreinterpretq_u32_u8(vld1q_u8((const uint8_t*)a_)), vreinterpretq_u32_u8(vld1q_u8((const uint8_t*)b_)));
    vst1q_u8((uint8_t*)d_, vreinterpretq_u8_u32(t));
    return (uint32_t)((vminvq_u32(t) != 0) << 3 | (vmaxvq_u32(t) == 0) << 1); }
VMX_NINL uint32_t vmx_vcmpgtuw(VMX_D, VMX_A, VMX_B) {
    const uint32x4_t t = vcgtq_u32(vmx_n_ld(a_), vmx_n_ld(b_));
    vst1q_u8((uint8_t*)d_, vreinterpretq_u8_u32(t));
    return (uint32_t)((vminvq_u32(t) != 0) << 3 | (vmaxvq_u32(t) == 0) << 1); }
VMX_NINL uint32_t vmx_vcmpgtsw(VMX_D, VMX_A, VMX_B) {
    const uint32x4_t t = vcgtq_s32(vreinterpretq_s32_u32(vmx_n_ld(a_)), vreinterpretq_s32_u32(vmx_n_ld(b_)));
    vst1q_u8((uint8_t*)d_, vreinterpretq_u8_u32(t));
    return (uint32_t)((vminvq_u32(t) != 0) << 3 | (vmaxvq_u32(t) == 0) << 1); }
#else
VMX_INL uint32_t vmx_vcmpequb(VMX_D, VMX_A, VMX_B) { return vmx_vcmpequb_c(d_, a_, b_); }
VMX_INL uint32_t vmx_vcmpequh(VMX_D, VMX_A, VMX_B) { return vmx_vcmpequh_c(d_, a_, b_); }
VMX_INL uint32_t vmx_vcmpequw(VMX_D, VMX_A, VMX_B) { return vmx_vcmpequw_c(d_, a_, b_); }
VMX_INL uint32_t vmx_vcmpgtub(VMX_D, VMX_A, VMX_B) { return vmx_vcmpgtub_c(d_, a_, b_); }
VMX_INL uint32_t vmx_vcmpgtuh(VMX_D, VMX_A, VMX_B) { return vmx_vcmpgtuh_c(d_, a_, b_); }
VMX_INL uint32_t vmx_vcmpgtuw(VMX_D, VMX_A, VMX_B) { return vmx_vcmpgtuw_c(d_, a_, b_); }
VMX_INL uint32_t vmx_vcmpgtsb(VMX_D, VMX_A, VMX_B) { return vmx_vcmpgtsb_c(d_, a_, b_); }
VMX_INL uint32_t vmx_vcmpgtsh(VMX_D, VMX_A, VMX_B) { return vmx_vcmpgtsh_c(d_, a_, b_); }
VMX_INL uint32_t vmx_vcmpgtsw(VMX_D, VMX_A, VMX_B) { return vmx_vcmpgtsw_c(d_, a_, b_); }
#endif
/* Float compares: VSCR[NJ] flushes denormal operands to signed zero here too
 * (AltiVec PEM; RPCS3's interpreter compares them unflushed). */
VMX_INL float vmx_fcmp_in(uint32_t x, uint32_t vscr) {
    uint32_t f = vmx_flush(x, vscr);
#ifdef PPU_FP_AUDIT
    PPU_FP_AUDIT_INC(6); if (f != x) PPU_FP_AUDIT_INC(7);
#endif
    return vmx_f(f);
}
#define VMX_CMPF(name, test) \
VMX_INL uint32_t name(VMX_D, VMX_A, VMX_B, uint32_t vscr) { VMX_ARGS_PREP; int all = 1, none = 1; \
    for (int i = 0; i < 4; i++) { float x = vmx_fcmp_in(vmx_w(a, i), vscr), y = vmx_fcmp_in(vmx_w(b, i), vscr); \
        int t = (test); all &= t; none &= !t; vmx_sw(r, i, t ? ~0u : 0u); } VMX_OUT; return (uint32_t)(all << 3 | none << 1); }
VMX_CMPF(vmx_vcmpeqfp_c, x == y)
VMX_CMPF(vmx_vcmpgefp_c, x >= y)
VMX_CMPF(vmx_vcmpgtfp_c, x > y)
#if defined(__aarch64__) && !defined(VMX_NO_NEON) && !defined(PPU_FP_AUDIT)
/* Four-lane NEON float compares (inspired by undecuple/loom patch 1173): bit-identical to *_c. */
VMX_NINL uint32_t vmx_n_cmp_ret(void* d_, uint32x4_t t) {
    vst1q_u8((uint8_t*)d_, vreinterpretq_u8_u32(t)); /* all-ones/zeros per lane: byte-order invariant */
    return (uint32_t)((vminvq_u32(t) != 0) << 3 | (vmaxvq_u32(t) == 0) << 1);
}
VMX_NINL uint32_t vmx_vcmpeqfp(VMX_D, VMX_A, VMX_B, uint32_t vscr) {
    const float32x4_t x = vreinterpretq_f32_u32(vmx_n_flush(vmx_n_ld(a_), vscr)),
                      y = vreinterpretq_f32_u32(vmx_n_flush(vmx_n_ld(b_), vscr));
    return vmx_n_cmp_ret(d_, vceqq_f32(x, y));
}
VMX_NINL uint32_t vmx_vcmpgefp(VMX_D, VMX_A, VMX_B, uint32_t vscr) {
    const float32x4_t x = vreinterpretq_f32_u32(vmx_n_flush(vmx_n_ld(a_), vscr)),
                      y = vreinterpretq_f32_u32(vmx_n_flush(vmx_n_ld(b_), vscr));
    return vmx_n_cmp_ret(d_, vcgeq_f32(x, y));
}
VMX_NINL uint32_t vmx_vcmpgtfp(VMX_D, VMX_A, VMX_B, uint32_t vscr) {
    const float32x4_t x = vreinterpretq_f32_u32(vmx_n_flush(vmx_n_ld(a_), vscr)),
                      y = vreinterpretq_f32_u32(vmx_n_flush(vmx_n_ld(b_), vscr));
    return vmx_n_cmp_ret(d_, vcgtq_f32(x, y));
}
#elif defined(VMX_SIMD_SSE_FMA) && !defined(PPU_FP_AUDIT)
VMX_SINL uint32_t vmx_s_cmp_ret(void* d_, __m128 t) {
    _mm_storeu_si128((__m128i*)d_, _mm_castps_si128(t));
    const int m = _mm_movemask_ps(t);
    return (uint32_t)((m == 15) << 3 | (m == 0) << 1);
}
VMX_SINL uint32_t vmx_vcmpeqfp(VMX_D, VMX_A, VMX_B, uint32_t vscr) {
    return vmx_s_cmp_ret(d_, _mm_cmpeq_ps(vmx_s_ld(a_, vscr), vmx_s_ld(b_, vscr)));
}
VMX_SINL uint32_t vmx_vcmpgefp(VMX_D, VMX_A, VMX_B, uint32_t vscr) {
    return vmx_s_cmp_ret(d_, _mm_cmpge_ps(vmx_s_ld(a_, vscr), vmx_s_ld(b_, vscr)));
}
VMX_SINL uint32_t vmx_vcmpgtfp(VMX_D, VMX_A, VMX_B, uint32_t vscr) {
    return vmx_s_cmp_ret(d_, _mm_cmpgt_ps(vmx_s_ld(a_, vscr), vmx_s_ld(b_, vscr)));
}
#else
VMX_INL uint32_t vmx_vcmpeqfp(VMX_D, VMX_A, VMX_B, uint32_t vscr) { return vmx_vcmpeqfp_c(d_, a_, b_, vscr); }
VMX_INL uint32_t vmx_vcmpgefp(VMX_D, VMX_A, VMX_B, uint32_t vscr) { return vmx_vcmpgefp_c(d_, a_, b_, vscr); }
VMX_INL uint32_t vmx_vcmpgtfp(VMX_D, VMX_A, VMX_B, uint32_t vscr) { return vmx_vcmpgtfp_c(d_, a_, b_, vscr); }
#endif
/* vcmpbfp: bit 31 = !(a <= b), bit 30 = !(a >= -b); CR6 EQ = every lane in bounds */
VMX_INL uint32_t vmx_vcmpbfp_c(VMX_D, VMX_A, VMX_B, uint32_t vscr) { VMX_ARGS_PREP; int inb = 1;
    for (int i = 0; i < 4; i++) { float x = vmx_fcmp_in(vmx_w(a, i), vscr), y = vmx_fcmp_in(vmx_w(b, i), vscr);
        uint32_t v = (!(x <= y) ? 0x80000000u : 0) | (!(x >= -y) ? 0x40000000u : 0);
        inb &= v == 0; vmx_sw(r, i, v); } VMX_OUT; return (uint32_t)(inb << 1); }
#if defined(__aarch64__) && !defined(VMX_NO_NEON) && !defined(PPU_FP_AUDIT)
VMX_NINL uint32_t vmx_vcmpbfp(VMX_D, VMX_A, VMX_B, uint32_t vscr) {
    const float32x4_t x = vreinterpretq_f32_u32(vmx_n_flush(vmx_n_ld(a_), vscr)),
                      y = vreinterpretq_f32_u32(vmx_n_flush(vmx_n_ld(b_), vscr));
    const uint32x4_t hi = vandq_u32(vmvnq_u32(vcleq_f32(x, y)), vdupq_n_u32(0x80000000u));
    const uint32x4_t lo = vandq_u32(vmvnq_u32(vcgeq_f32(x, vnegq_f32(y))), vdupq_n_u32(0x40000000u));
    const uint32x4_t v = vorrq_u32(hi, lo);
    vmx_n_st(d_, v);
    return (uint32_t)((vmaxvq_u32(v) == 0) << 1); }
#else
VMX_INL uint32_t vmx_vcmpbfp(VMX_D, VMX_A, VMX_B, uint32_t vscr) { return vmx_vcmpbfp_c(d_, a_, b_, vscr); }
#endif

#ifdef __cplusplus
}
#endif
#endif /* PPU_VMX_H */
