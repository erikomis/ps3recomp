/*
 * ps3recomp - RSX Vertex Program (NV40 ISA) → HLSL decompiler
 *
 * Translates an RSX vertex shader (NVIDIA NV40 "nvfx" vertex program, a VLIW
 * that co-issues one vector ALU op and one scalar ALU op per instruction) into
 * an HLSL vertex shader.
 *
 * Encoding reference: RPCS3 RSXVertexProgram.h (D0..D3 bitfields) + Mesa
 * nouveau nvfx_shader.h opcode tables. Words are stored little-endian (RPCS3
 * native order), 4 words / 16 bytes per instruction, no inline constants
 * (VP constants live in a separate bank), program ends at the D3.end bit.
 *
 * Self-contained: no D3D12 dependency, build/test standalone.
 */
#ifndef PS3RECOMP_RSX_VP_DECOMPILER_H
#define PS3RECOMP_RSX_VP_DECOMPILER_H

#include "ps3emu/ps3types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Number of instructions in the program at `ucode` (each 16 bytes), up to and
 * including the one with the D3.end bit, bounded by max_bytes. 0 if none. */
u32 rsx_vp_program_size_instrs(const u8* ucode, u32 max_bytes);

typedef struct rsx_vp_input_analysis {
    u32 input_mask;
    int exact;
} rsx_vp_input_analysis;

/* Report the guest input registers statically read by the program.  `exact`
 * is zero and input_mask is 0xFFFF when an unsupported opcode/control-flow
 * construct makes the result unsafe to narrow.  Returns the instruction
 * count, or -1 for invalid/non-terminated input. */
int rsx_vp_analyze_inputs(const u8* ucode, u32 max_bytes,
                          rsx_vp_input_analysis* analysis);

/* Decompile an NV40 vertex program into an HLSL vertex shader.
 *   ucode    : VP bytecode (little-endian words, as in RPCS3's shader cache).
 *   max_bytes: safety bound.
 *   out      : caller buffer for generated HLSL (NUL-terminated).
 *   out_size : size of out in bytes.
 * Returns instruction count (>=0), or -1 on error (null args / overflow).
 * Emits `VSOutput main(VSInput input)`: 16 float4 inputs (ATTR0..15), a
 * `cbuffer VPConst : register(b0)` with 512 vec4 constants + vp_posscale/
 * vp_posoffset (the RSX viewport transform mapped to D3D clip space; the
 * caller computes them per draw), SV_Position + COLOR0/1 + FOG + TEXCOORD0..7
 * varyings routed per the NV40 output register map (o0/o1/o2/o5/o7..o14).
 * Not modeled: condition-code tests and flow control (BRA/CAL/...). TXL is
 * stubbed to zero unless rsx_vp_decompile_ex receives a bound-unit mask. */
int rsx_vp_decompile(const u8* ucode, u32 max_bytes, char* out, u32 out_size);

/* Which vp_c[] rows a decompiled program can read. Every constant-typed
 * source field of every instruction up to the end flag counts, used by its
 * opcode or not -- the decompiler emits all three, so this is a superset of
 * what the shader reads. `relative` means some read is vp_c[(N + aX) & 511]
 * and any row may be read. `valid` is 0 when no end flag was found; treat the
 * whole block as read then. lo > hi means no constant is read. */
typedef struct rsx_vp_const_usage {
    u32 lo, hi;
    int relative;
    int valid;
} rsx_vp_const_usage;
int rsx_vp_analyze_constants(const u8* ucode, u32 max_bytes,
                             rsx_vp_const_usage* usage);

/* The VP slot the next program decompiled starts at (NV4097 transform
 * program start). Branch targets are absolute slots; this makes them relative
 * to the ucode pointer handed in. Defaults to 0. */
void rsx_vp_set_branch_base(u32 start_slot);

/* Bit N in vtex_mask declares NV40 2D vertex-texture unit N at t(16+N),
 * sampler sN, and turns TXL for that unit into SampleLevel(..., LOD 0).
 * Unmasked units retain the defined-zero fallback. */
int rsx_vp_decompile_ex(const u8* ucode, u32 max_bytes, u32 vtex_mask,
                        char* out, u32 out_size);

/* Compact-input variant.  The generated VSInput declares only the original
 * ATTRn semantics selected by input_mask.  The mask is checked against a
 * fresh static analysis; any uncertainty or missing referenced bit falls
 * back to all 16 inputs. */
int rsx_vp_decompile_compact_ex(
    const u8* ucode, u32 max_bytes, u32 vtex_mask, u32 input_mask,
    char* out, u32 out_size);

/* User clip planes. RSX vertex programs write the six clip distances into
 * o5.yzw and o6.yzw (o5.x is fog, o6.x the point size); which planes count,
 * and which side of each is kept, is NV4097_SET_USER_CLIP_PLANE_CONTROL
 * (0x1478) state, not program state. `ops` holds two bits per plane, plane N
 * at bits 2N..2N+1: 0 disabled, 1 ENABLE_LT (keeps d <= 0), 2 ENABLE_GE
 * (keeps d >= 0) -- RPCS3's factors -1/+1. Adds SV_ClipDistance outputs for
 * them to HLSL from rsx_vp_decompile*; a disabled plane in the same vector
 * gets 0.5 and never clips. Returns 0 (nothing to do when ops is 0), or -1
 * when the text is not in the decompiler's form or does not fit in cap. */
int rsx_vp_apply_user_clip(char* hlsl, size_t cap, u32 ops);

/* Does the program hand texcoord `tc` (0..8) to the pixel program as
 * (w * s.x, w * s.y, w) with s = (clip.xy / clip.w) * vp_c[C].xy + vp_c[C].zw,
 * clip being the position it outputs and w = clip.w? Then tc.xy / tc.z in the
 * pixel program is s interpolated linearly across the screen: an affine
 * function of the fragment's window position, the same at every fragment
 * whatever the geometry. (Perspective-correct interpolation gives
 * sum(l_i * s_i * w_i / w_i) / sum(l_i * w_i / w_i) = sum(l_i * s_i), l_i the
 * screen-space barycentrics.) With vp_c[C] = (vx / W, vy / H, tx / W, ty / H)
 * for viewport scale (vx, vy), translate (tx, ty) and a W x H texture, that
 * is the centre of the fragment's own texel: what rsx_fp_apply_fbfetch_ex's
 * RSX_FP_FBFETCH_PROJ form needs. inFAMOUS 1's decal programs end so (vp
 * B181D7E90DE37B03, D8A4FA72D63A3999, 6BD727113D5AFE6A in RPCS3's names,
 * C = 467).
 *
 * Proved on the text rsx_vp_decompile* writes, and only for the one shape:
 * the program's LAST six statements, at the top level of main, are
 *     o[0] = r[A];   r[B].x = 1 / r[A].w;          (either order)
 *     r[A].xy = r[A].xy * r[B].x;
 *     r[A].xy = r[A].xy * vp_c[C].xy + vp_c[C].zw;
 *     o[7 + tc].z = r[A].w;
 *     o[7 + tc].xy = r[A].w * r[A].xy;
 * o[0] has no other write, o[7 + tc] no other write, and the epilogue passes
 * both on whole. Returns 1 and C in *const_index (may be NULL), else 0. */
int rsx_vp_screen_texcoord(const char* hlsl, u32 tc, u32* const_index);

/* The same question without the third component: does the program hand
 * texcoord `tc` (0..8) over with tc.xy = w * s, s = (clip.xy / clip.w) *
 * vp_c[C].xy + vp_c[C].zw, clip the position it outputs and w = clip.w? Then
 * (tc * 1/w).xy in the pixel program -- what a texcoord read with the
 * perspective-correction flag decompiles to, 1/w being the fragment's own --
 * is s interpolated linearly across the screen, as above. inFAMOUS 2's
 * G-buffer decal programs make their tc3 so (C = 463 or 466), in several
 * register allocations and statement orders, so this is a data-flow check
 * rather than one fixed tail. Accepted only when, in main:
 *   - everything between the declarations and the epilogue is a block of the
 *     decompiler's form, one value and its writes;
 *   - o[7 + tc].xy has one write, unconditional: r[P].w * r[B].xy;
 *   - r[B].xy there is the unconditional write r[E].xy * vp_c[C].xy + vp_c[C].zw;
 *   - r[E].xy there is the unconditional write r[P].xy * r[D].k;
 *   - r[D].k there is the unconditional write 1 / r[P].w;
 *   - o[0] has one write, unconditional and whole: r[P];
 *   - r[P].w at the three places it is read, and r[P].xy at its one, are the
 *     values o[0] took (no write to them in between, conditional or not);
 *   - the epilogue passes o[0] on as the position with w untouched and
 *     o[7 + tc] as the texcoord.
 * Returns 1 and C in *const_index (may be NULL), else 0. */
int rsx_vp_screen_texcoord_w(const char* hlsl, u32 tc, u32* const_index);

/* Mnemonics for the vector / scalar opcode fields ("?" if unknown). */
const char* rsx_vp_vec_name(u32 op);
const char* rsx_vp_sca_name(u32 op);

#ifdef __cplusplus
}
#endif
#endif /* PS3RECOMP_RSX_VP_DECOMPILER_H */
