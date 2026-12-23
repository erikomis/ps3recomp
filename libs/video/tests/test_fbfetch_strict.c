/*
 * ps3recomp - framebuffer fetch at (tc * 1/w).xy, proven (PS3RECOMP_ENG_FBFETCH_STRICT)
 *
 * inFAMOUS 2's G-buffer decals sample the three targets they draw into at
 * (tc3 * 1/w).xy, tc3.xy = w * s from the vertex program, s = ndc.xy * c.xy +
 * c.zw. The engine may read the attachment instead of a copy, and call the
 * two equal, only when the vertex program is of that shape; these are the
 * text checks, with no GPU:
 *   rsx_vp_screen_texcoord_w                      the vertex program's side
 *   rsx_fp_apply_fbfetch_ex2 and its flags        the pixel program's side
 * and the arithmetic they stand on:
 *   a perspective-correct interpolation of w * s times the fragment's 1/w is
 *   the pixel's own centre over the target's size, in float, for random
 *   triangles (test_model).
 *
 * The vertex check is given the shape in the register allocations the game
 * uses (taken from its decal programs), then one deviation at a time, which
 * must be refused, and then every single-character change of the statements
 * the proof reads (test_mutations): each must be refused or leave the proof
 * reading the same statements.
 *
 * With a directory of raw programs (RPCS3's shaders_cache/raw: *.fp, *.vp) it
 * also decompiles every one of them and lists those the checks accept:
 *   test_fbfetch_strict <raw dir> [expected fp count] [expected vp count]
 *
 * Build, from the repository root:
 *   cc -std=gnu17 -Iinclude -Ilibs/video libs/video/tests/test_fbfetch_strict.c \
 *      libs/video/rsx_fp_decompiler.c libs/video/rsx_vp_decompiler.c -lm -o test_fbfetch_strict
 */
#include "rsx_fp_decompiler.h"
#include "rsx_vp_decompiler.h"

#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass, g_fail;
#define CHECK(cond, ...) do { if (cond) { printf("[PASS] " __VA_ARGS__); g_pass++; } \
                              else { printf("[FAIL] " __VA_ARGS__); g_fail++; } printf("\n"); } while (0)

/* ---- the pixel program ---------------------------------------------------- */

#define FP_HEAD \
    "Texture2D   rsx_tex0 : register(t0);\n" \
    "Texture2D   rsx_tex2 : register(t2);\n" \
    "Texture2D   rsx_tex3 : register(t3);\n" \
    "float4 main(PSInput input) : SV_TARGET {\n" \
    "    float4 r[48]; float4 h[48];\n" \
    "    [unroll] for (int _i = 0; _i < 48; _i++) { r[_i] = (float4)0; h[_i] = (float4)0; }\n" \
    "    { float4 _v = (float4)(rsx_tex0.Sample(rsx_samp[0], ((input.tc2).xyzw).xy)); h[2].xyzw = _v.xyzw; }\n"
#define FP_DIRECT(u, tc) \
    "    { float4 _v = (float4)(rsx_tex" #u ".Sample(rsx_samp[" #u "], (((input.tc" #tc " * _rsx_inv_w(input.position))).xyzw).xy)); h[" #u "].xyzw = _v.xyzw; }\n"
#define FP_PLAIN(u, tc) \
    "    { float4 _v = (float4)(rsx_tex" #u ".Sample(rsx_samp[" #u "], ((input.tc" #tc ").xyzw).xy)); h[" #u "].xyzw = _v.xyzw; }\n"
#define FP_TAIL \
    "    float4 _o = h[0];\n" \
    "    return (_o == _o) ? _o : (float4)0;\n" \
    "}\n"

static const u8 g_att[16] = { 0, 0, 0, 1 };
static const u8 g_sel[16][4] = { { 3, 0, 1, 2 }, { 3, 0, 1, 2 }, { 3, 0, 1, 2 }, { 3, 0, 1, 2 } };

static u32 fp_try(const char* text, u32 mask, u32 flags, rsx_fp_fbfetch_info* info, char* out, size_t out_cap)
{
    static char buf[16384];
    snprintf(buf, sizeof buf, "%s", text);
    u32 applied = 0xDEADu;
    const int r = rsx_fp_apply_fbfetch_ex2(buf, sizeof buf, mask, g_att, g_sel, flags, &applied, info);
    if (out) snprintf(out, out_cap, "%s", buf);
    return r == 0 ? applied : 0xBADu;
}

static void test_fp(void)
{
    rsx_fp_fbfetch_info in; static char out[16384];
    static const char decal[] = FP_HEAD FP_DIRECT(2, 3) FP_DIRECT(3, 3) FP_TAIL;

    u32 a = fp_try(decal, 0xCu, 0u, &in, out, sizeof out);
    CHECK(a == 0xCu && in.direct_units == 0xCu && in.direct_tcs == (1u << 3) && !in.proj_units && !in.tc_units,
          "decal shape: units 2 and 3 converted through tc3 (applied 0x%X direct 0x%X tcs 0x%X)", a, in.direct_units, in.direct_tcs);
    CHECK(strstr(out, "_rsx_fb2()") && strstr(out, "_rsx_fb3()") && !strstr(out, "rsx_tex2.Sample") &&
          strstr(out, "rsx_tex0.Sample") && strstr(out, "SubpassInput<float4> _rsx_att0") &&
          strstr(out, "SubpassInput<float4> _rsx_att1"),
          "the Samples became attachment reads (attachments 0 and 1), unit 0 is untouched");
    { static char buf[16384]; snprintf(buf, sizeof buf, "%s", decal); u32 ap = 7;
      rsx_fp_apply_fbfetch(buf, sizeof buf, 0xCu, g_att, g_sel, &ap);
      CHECK(ap == 0xCu && !strcmp(buf, out), "rsx_fp_apply_fbfetch (no flags) gives the same text as before"); }

    a = fp_try(decal, 0xCu, RSX_FP_FBFETCH_NO_DIRECT, &in, out, sizeof out);
    CHECK(a == 0u && !in.direct_units && !strcmp(out, decal), "RSX_FP_FBFETCH_NO_DIRECT: not converted, text unchanged");
    a = fp_try(decal, 0xCu, RSX_FP_FBFETCH_NO_DIRECT | RSX_FP_FBFETCH_PROJ | RSX_FP_FBFETCH_TC, &in, out, sizeof out);
    CHECK(a == 0u && !strcmp(out, decal), "... nor with the other forms allowed");

    static const char plain[] = FP_HEAD FP_PLAIN(2, 0) FP_TAIL;
    a = fp_try(plain, 0x4u, 0u, &in, out, sizeof out);
    CHECK((a == 0u && !strcmp(out, plain)) || getenv("PS3RECOMP_ENG_FBFETCH_TC"), "plain texcoord: not converted without RSX_FP_FBFETCH_TC");
    a = fp_try(plain, 0x4u, RSX_FP_FBFETCH_TC, &in, out, sizeof out);
    CHECK(a == 0x4u && in.tc_units == 0x4u && in.tc_tcs == 1u && !in.direct_units && strstr(out, "_rsx_fb2()"),
          "plain texcoord with RSX_FP_FBFETCH_TC: unit 2 through tc0 (tc units 0x%X tcs 0x%X)", in.tc_units, in.tc_tcs);
    a = fp_try(plain, 0x4u, RSX_FP_FBFETCH_TC | RSX_FP_FBFETCH_NO_DIRECT, &in, out, sizeof out);
    CHECK(a == 0x4u && in.tc_units == 0x4u, "the plain form does not depend on the direct one");

    static const char mixed[] = FP_HEAD FP_DIRECT(2, 3) FP_PLAIN(2, 0) FP_DIRECT(3, 3) FP_TAIL;
    a = fp_try(mixed, 0xCu, RSX_FP_FBFETCH_TC, &in, out, sizeof out);
    CHECK(a == 0xCu && in.direct_units == 0xCu && in.tc_units == 0x4u && in.direct_tcs == 8u && in.tc_tcs == 1u,
          "a unit read through two forms is reported under both");
    a = fp_try(mixed, 0xCu, RSX_FP_FBFETCH_TC | RSX_FP_FBFETCH_NO_DIRECT, &in, out, sizeof out);
    CHECK(a == 0u && !strcmp(out, mixed), "... and one refused form refuses the unit (and unit 3 with it here)");

    static const struct { const char* what; const char* text; } bad[] = {
        { "unit also sampled at an offset coordinate",
          FP_HEAD FP_DIRECT(2, 3)
          "    { float4 _v = (float4)(rsx_tex2.Sample(rsx_samp[2], ((r[1]).xyzw).xy)); h[4].xyzw = _v.xyzw; }\n" FP_TAIL },
        { "sampled at the texcoord's zw",
          FP_HEAD "    { float4 _v = (float4)(rsx_tex2.Sample(rsx_samp[2], (((input.tc3 * _rsx_inv_w(input.position))).zwzw).xy)); h[2].xyzw = _v.xyzw; }\n" FP_TAIL },
        { "three components taken (a cube or volume read)",
          FP_HEAD "    { float4 _v = (float4)(rsx_tex2.Sample(rsx_samp[2], (((input.tc3 * _rsx_inv_w(input.position))).xyzw).xyz)); h[2].xyzw = _v.xyzw; }\n" FP_TAIL },
        { "the texcoord without the 1/w",
          FP_HEAD FP_PLAIN(2, 3) FP_TAIL },
        { "a LOD read of the unit",
          FP_HEAD "    { float4 _v = (float4)(rsx_tex2.SampleLevel(rsx_samp[2], (((input.tc3 * _rsx_inv_w(input.position))).xyzw).xy, 0)); h[2].xyzw = _v.xyzw; }\n" FP_TAIL },
    };
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        a = fp_try(bad[i].text, 0x4u, 0u, &in, out, sizeof out);
        CHECK((a == 0u && !strcmp(out, bad[i].text)) || getenv("PS3RECOMP_ENG_FBFETCH_TC"), "refused: %s", bad[i].what);
    }
}

/* ---- the vertex program --------------------------------------------------- */

#define VP_HEAD \
    "VSOutput main(VSInput input) {\n" \
    "    float4 v[16];\n" \
    "    [unroll] for (int _k=0;_k<16;_k++) v[_k]=float4(0,0,0,1);\n" \
    "    v[0]=input.a0;\n" \
    "    float4 r[32]; float4 o[16];\n" \
    "    [unroll] for (int _i=0;_i<32;_i++) r[_i]=(float4)0;\n" \
    "    [unroll] for (int _j=0;_j<16;_j++) o[_j]=float4(0,0,0,1);\n" \
    "    int4 a0 = (int4)0; int4 a1 = (int4)0;\n" \
    "    float4 cc[2]; cc[0] = (float4)0; cc[1] = (float4)0;\n" \
    "    { float4 _v = (float4)(vp_mul(((v[0]).xxxx),((vp_c[259]).xyzw))+((r[2]).xyzw));\n        r[0].xyzw = _v.xyzw;\n    }\n" \
    "    { float4 _v = (float4)(((vp_c[466]).xyxx)+((v[8]).xyxx));\n        o[9].xy = _v.xy;\n    }\n"
#define B(expr, dst) "    { float4 _v = (float4)(" expr ");\n        " dst "\n    }\n"
/* Allocation A (vp e5afdf649f5e010e and four more): position r[0], 1/w in r[1].x, s in r[1].xy. */
#define A_RCP  B("(1.0/((r[0]).wwww).x)", "r[1].x = _v.x;")
#define A_MID  B("(vp_c[467]).xxxx", "o[9].w = _v.w;")
#define A_NDC  B("vp_mul(((r[0]).xyxx),((r[1]).xxxx))", "r[1].xy = _v.xy;")
#define A_AFF(ca, cb) B("vp_mul(((r[1]).xyxx),((vp_c[" #ca "]).xyxx))+((vp_c[" #cb "]).zwzz)", "r[1].xy = _v.xy;")
#define A_POS  B("(r[0]).xyzw", "o[0].xyzw = _v.xyzw;")
#define A_XY(o) B("vp_mul(((r[0]).wwww),((r[1]).xyxx))", "o[" #o "].xy = _v.xy;")
#define A_GOOD VP_HEAD A_RCP A_MID A_NDC A_AFF(463, 463) A_POS A_XY(10) VP_TAIL
/* Allocation B (vp d9729d6869f072c5, 6f7db495c35eff6a, ...): the position
 * goes out first, then its own register is divided and scaled in place;
 * 1/w in another register's w. */
#define B_POS  B("(r[0]).xyzw", "o[0].xyzw = _v.xyzw;")
#define B_RCP  B("(1.0/((r[0]).wwww).x)", "r[1].w = _v.w;")
#define B_MID  B("vp_mul(((r[1]).xxxx),((r[3]).xyzx))", "r[1].xyz = _v.xyz;")
#define B_NDC  B("vp_mul(((r[0]).xyxx),((r[1]).wwww))", "r[0].xy = _v.xy;")
#define B_AFF  B("vp_mul(((r[0]).xyxx),((vp_c[466]).xyxx))+((vp_c[466]).zwzz)", "r[0].xy = _v.xy;")
#define B_MID2 B("vp_mul(((r[1]).xyzx),((v[8]).zzzz))", "o[11].xyz = _v.xyz;")
#define B_XY   B("vp_mul(((r[0]).wwww),((r[0]).xyxx))", "o[10].xy = _v.xy;")
#define B_GOOD VP_HEAD B_POS B_RCP B_MID B_NDC B_AFF B_MID2 B_XY VP_TAIL
#define VP_TAIL \
    "    VSOutput Out;\n" \
    "    float4 _p = o[0];\n" \
    "    Out.pos = float4(_p.xyz * vp_posscale.xyz + _p.w * vp_posoffset.xyz, _p.w);\n" \
    "    Out.col0 = o[1]; Out.col1 = o[2]; Out.fog = o[5].xxxx;\n" \
    "    Out.t0=o[7];  Out.t1=o[8];  Out.t2=o[9];  Out.t3=o[10];\n" \
    "    Out.t4=o[11]; Out.t5=o[12]; Out.t6=o[13]; Out.t7=o[14];\n" \
    "    Out.t8=o[15]; Out.t9=o[6];\n" \
    "    return Out;\n" \
    "}\n"

static void test_vp(void)
{
    u32 c = 0;
    CHECK(rsx_vp_screen_texcoord_w(A_GOOD, 3, &c) == 1 && c == 463u, "allocation A: tc3.xy = w * s, constant %u", c);
    c = 0;
    CHECK(rsx_vp_screen_texcoord_w(B_GOOD, 3, &c) == 1 && c == 466u, "allocation B (position divided in place after it went out): constant %u", c);
    CHECK(rsx_vp_screen_texcoord_w(A_GOOD, 3, NULL) == 1, "no constant asked for");
    CHECK(rsx_vp_screen_texcoord_w(VP_HEAD A_RCP A_NDC A_AFF(31, 31) A_POS A_XY(12) VP_TAIL, 5, &c) == 1 && c == 31u,
          "the same through tc5 and constant 31");
    CHECK(rsx_vp_screen_texcoord_w(VP_HEAD A_POS A_RCP A_NDC A_AFF(463, 463) A_XY(10) VP_TAIL, 3, &c) == 1, "position written first");
    CHECK(rsx_vp_screen_texcoord_w(VP_HEAD A_RCP A_NDC A_AFF(463, 463) A_XY(10) A_POS VP_TAIL, 3, &c) == 1, "position written last");
    CHECK(rsx_vp_screen_texcoord_w(VP_HEAD A_RCP A_NDC A_AFF(463, 463) A_POS A_XY(10)
                                   B("(v[0]).xyzw", "o[10].zw = _v.zw;") VP_TAIL, 3, &c) == 1,
          "the texcoord's z and w may be written by something else");
    CHECK(rsx_vp_screen_texcoord_w(VP_HEAD A_RCP A_NDC A_AFF(463, 463) A_POS A_XY(10)
                                   B("(v[0]).xyzw", "cc[0].x = _v.x; if (cc[0].x != 0.0) r[5].x = _v.x;") VP_TAIL, 3, &c) == 1,
          "a conditional write to a register the proof does not use changes nothing");

    static const struct { const char* what; const char* text; u32 tc; } bad[] = {
        { "another texcoord asked for", A_GOOD, 2 },
        { "texcoord 2, written from a constant and an attribute", A_GOOD, 2 },
        { "scale and offset from two constants", VP_HEAD A_RCP A_NDC A_AFF(463, 464) A_POS A_XY(10) VP_TAIL, 3 },
        { "no divide by w", VP_HEAD A_RCP A_AFF(463, 463) A_POS A_XY(10) VP_TAIL, 3 },
        { "no reciprocal", VP_HEAD A_NDC A_AFF(463, 463) A_POS A_XY(10) VP_TAIL, 3 },
        { "no affine step", VP_HEAD A_RCP A_NDC A_POS A_XY(10) VP_TAIL, 3 },
        { "the affine step before the divide",
          VP_HEAD A_RCP B("vp_mul(((r[0]).xyxx),((vp_c[463]).xyxx))+((vp_c[463]).zwzz)", "r[1].xy = _v.xy;")
          B("vp_mul(((r[1]).xyxx),((r[1]).xxxx))", "r[1].xy = _v.xy;") A_POS A_XY(10) VP_TAIL, 3 },
        { "reciprocal of another register's w",
          VP_HEAD B("(1.0/((r[2]).wwww).x)", "r[1].x = _v.x;") A_NDC A_AFF(463, 463) A_POS A_XY(10) VP_TAIL, 3 },
        { "reciprocal of the position's z",
          VP_HEAD B("(1.0/((r[0]).zzzz).x)", "r[1].x = _v.x;") A_NDC A_AFF(463, 463) A_POS A_XY(10) VP_TAIL, 3 },
        { "multiplied back by the position's z",
          VP_HEAD A_RCP A_NDC A_AFF(463, 463) A_POS B("vp_mul(((r[0]).zzzz),((r[1]).xyxx))", "o[10].xy = _v.xy;") VP_TAIL, 3 },
        { "multiplied back by another register's w",
          VP_HEAD A_RCP A_NDC A_AFF(463, 463) A_POS B("vp_mul(((r[2]).wwww),((r[1]).xyxx))", "o[10].xy = _v.xy;") VP_TAIL, 3 },
        { "the divide takes the position's yx",
          VP_HEAD A_RCP B("vp_mul(((r[0]).yxxx),((r[1]).xxxx))", "r[1].xy = _v.xy;") A_AFF(463, 463) A_POS A_XY(10) VP_TAIL, 3 },
        { "the constant's zw scale and xy offset",
          VP_HEAD A_RCP A_NDC B("vp_mul(((r[1]).xyxx),((vp_c[463]).zwzz))+((vp_c[463]).xyxx)", "r[1].xy = _v.xy;") A_POS A_XY(10) VP_TAIL, 3 },
        { "an extra term in the affine step",
          VP_HEAD A_RCP A_NDC B("vp_mul(((r[1]).xyxx),((vp_c[463]).xyxx))+((vp_c[463]).zwzz)+((v[8]).xyxx)", "r[1].xy = _v.xy;") A_POS A_XY(10) VP_TAIL, 3 },
        { "the screen coordinate overwritten in x before it is used",
          VP_HEAD A_RCP A_NDC A_AFF(463, 463) B("(v[0]).xyzw", "r[1].x = _v.x;") A_POS A_XY(10) VP_TAIL, 3 },
        { "the screen coordinate conditionally overwritten",
          VP_HEAD A_RCP A_NDC A_AFF(463, 463) B("(v[0]).xyzw", "if (cc[0].x != 0.0) r[1].y = _v.y;") A_POS A_XY(10) VP_TAIL, 3 },
        { "the reciprocal overwritten before the divide",
          VP_HEAD A_RCP B("(v[0]).xyzw", "r[1].x = _v.x;") A_NDC A_AFF(463, 463) A_POS A_XY(10) VP_TAIL, 3 },
        { "the position's w moved between the reciprocal and its output",
          VP_HEAD A_RCP A_NDC A_AFF(463, 463) B("(v[0]).xyzw", "r[0].w = _v.w;") A_POS A_XY(10) VP_TAIL, 3 },
        { "the position's xy moved between the divide and its output",
          VP_HEAD A_RCP A_NDC A_AFF(463, 463) B("(v[0]).xyzw", "r[0].xy = _v.xy;") A_POS A_XY(10) VP_TAIL, 3 },
        { "the position's w conditionally moved after its output, before the product",
          VP_HEAD A_RCP A_NDC A_AFF(463, 463) A_POS B("(v[0]).xyzw", "if (cc[0].x < 0.0) r[0].w = _v.w;") A_XY(10) VP_TAIL, 3 },
        { "allocation B with the position going out after it was divided",
          VP_HEAD B_RCP B_MID B_NDC B_AFF B_POS B_XY VP_TAIL, 3 },
        { "the texcoord's xy written twice",
          VP_HEAD B("(v[0]).xyzw", "o[10].xy = _v.xy;") A_RCP A_NDC A_AFF(463, 463) A_POS A_XY(10) VP_TAIL, 3 },
        { "the texcoord's x written again later",
          VP_HEAD A_RCP A_NDC A_AFF(463, 463) A_POS A_XY(10) B("(v[0]).xyzw", "o[10].x = _v.x;") VP_TAIL, 3 },
        { "the texcoord written under a condition",
          VP_HEAD A_RCP A_NDC A_AFF(463, 463) A_POS
          B("vp_mul(((r[0]).wwww),((r[1]).xyxx))", "if (cc[0].x != 0.0) o[10].x = _v.x;\n        if (cc[0].y != 0.0) o[10].y = _v.y;") VP_TAIL, 3 },
        { "the product saturated", VP_HEAD A_RCP A_NDC A_AFF(463, 463) A_POS
          "    { float4 _v = (float4)(vp_mul(((r[0]).wwww),((r[1]).xyxx))); _v = saturate(_v);\n        o[10].xy = _v.xy;\n    }\n" VP_TAIL, 3 },
        { "the screen coordinate saturated", VP_HEAD A_RCP A_NDC
          "    { float4 _v = (float4)(vp_mul(((r[1]).xyxx),((vp_c[463]).xyxx))+((vp_c[463]).zwzz)); _v = saturate(_v);\n        r[1].xy = _v.xy;\n    }\n"
          A_POS A_XY(10) VP_TAIL, 3 },
        { "a block with a statement of another kind", VP_HEAD A_RCP A_NDC A_AFF(463, 463) A_POS A_XY(10)
          B("(v[0]).xyzw", "r[7].x = _v.x; a0 = (int4)_v;") VP_TAIL, 3 },
        { "the texcoord's xyz written by the product", VP_HEAD A_RCP A_NDC A_AFF(463, 463) A_POS
          B("vp_mul(((r[0]).wwww),((r[1]).xyxx))", "o[10].xyz = _v.xyz;") VP_TAIL, 3 },
        { "the position also written earlier",
          VP_HEAD B("(v[0]).xyzw", "o[0].z = _v.z;") A_RCP A_NDC A_AFF(463, 463) A_POS A_XY(10) VP_TAIL, 3 },
        { "the position written in part", VP_HEAD A_RCP A_NDC A_AFF(463, 463) B("(r[0]).xyzw", "o[0].xyz = _v.xyz;") A_XY(10) VP_TAIL, 3 },
        { "the position swizzled", VP_HEAD A_RCP A_NDC A_AFF(463, 463) B("(r[0]).xywz", "o[0].xyzw = _v.xyzw;") A_XY(10) VP_TAIL, 3 },
        { "position is not the divided register",
          VP_HEAD A_RCP A_NDC A_AFF(463, 463) B("(r[2]).xyzw", "o[0].xyzw = _v.xyzw;") A_XY(10) VP_TAIL, 3 },
        { "statements under a branch",
          VP_HEAD "    if (cc[0].x > 0.0) {\n" A_RCP A_NDC A_AFF(463, 463) A_POS A_XY(10) "    }\n" VP_TAIL, 3 },
        { "a branch around something else",
          VP_HEAD A_RCP A_NDC A_AFF(463, 463) "    if (cc[0].x > 0.0) {\n" B("(v[0]).xyzw", "r[7].x = _v.x;") "    }\n" A_POS A_XY(10) VP_TAIL, 3 },
        { "a statement that is not a block", VP_HEAD A_RCP A_NDC "    r[1].x = 0.5;\n" A_AFF(463, 463) A_POS A_XY(10) VP_TAIL, 3 },
        { "a register written in the declarations", "VSOutput main(VSInput input) {\n    float4 r[32]; float4 o[16];\n    r[0].w = 1.0;\n"
          A_RCP A_NDC A_AFF(463, 463) A_POS A_XY(10) VP_TAIL, 3 },
        { "texcoord 9 (not one of t0..t8)", VP_HEAD A_RCP A_NDC A_AFF(463, 463) A_POS A_XY(6) VP_TAIL, 9 },
        { "an epilogue that scales the position's w",
          VP_HEAD A_RCP A_NDC A_AFF(463, 463) A_POS A_XY(10)
          "    VSOutput Out;\n    float4 _p = o[0];\n    Out.pos = float4(_p.xyz * vp_posscale.xyz + _p.w * vp_posoffset.xyz, _p.w * 2.0);\n"
          "    Out.t3=o[10];\n    return Out;\n}\n", 3 },
        { "an epilogue that hands tc3 another output",
          VP_HEAD A_RCP A_NDC A_AFF(463, 463) A_POS A_XY(10)
          "    VSOutput Out;\n    float4 _p = o[0];\n    Out.pos = float4(_p.xyz * vp_posscale.xyz + _p.w * vp_posoffset.xyz, _p.w);\n"
          "    Out.t3=o[9];\n    return Out;\n}\n", 3 },
        { "not a vertex program", "float4 main(PSInput input) : SV_TARGET { return 0; }\n", 3 },
    };
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++)
        CHECK(rsx_vp_screen_texcoord_w(bad[i].text, bad[i].tc, &c) == 0, "refused: %s", bad[i].what);
    CHECK(rsx_vp_screen_texcoord_w(NULL, 3, &c) == 0, "refused: no text");
}

/* Every single-character change inside the statements the proof reads (and
 * the epilogue lines): digit -> another digit, component letter -> another,
 * and deletion of the character. A changed text must be refused, or -- when
 * the change makes a statement write somewhere the proof does not look, or
 * turns it into another valid proof -- accepted with a constant that the
 * changed text really names. The second case is counted and listed by kind;
 * the test fails if a mutant is accepted with the ORIGINAL constant when the
 * changed character is in one of the statements the proof reads. */
static void test_mutations(void)
{
    static const struct { const char* name; const char* text; u32 c; const char* from; } prog[] = {
        { "A", A_GOOD, 463u, "    { float4 _v = (float4)((1.0/((r[0]).wwww).x));" },
        { "B", B_GOOD, 466u, "    { float4 _v = (float4)((r[0]).xyzw);\n        o[0].xyzw" },
    };
    for (size_t p = 0; p < sizeof prog / sizeof prog[0]; p++) {
        const size_t len = strlen(prog[p].text);
        const char* start = strstr(prog[p].text, prog[p].from);
        const char* stop = strstr(prog[p].text, "    Out.col0");
        if (!start || !stop) { CHECK(0, "mutation fixture %s", prog[p].name); continue; }
        char* m = (char*)malloc(len + 2);
        u32 tried = 0, refused = 0, accepted_same = 0, accepted_other = 0;
        for (const char* q = start; q < stop; q++) {
            const size_t at = (size_t)(q - prog[p].text);
            const char ch = *q;
            if (ch == ' ' || ch == '\n') continue;       /* layout is not read */
            const char* alts = (ch >= '0' && ch <= '9') ? "0123456789"
                             : (ch == 'x' || ch == 'y' || ch == 'z' || ch == 'w') ? "xyzw"
                             : (ch == 'r' || ch == 'o' || ch == 'v') ? "rov" : "";
            for (const char* a = alts; ; a++) {
                /* *a == 0: the deletion */
                if (*a == ch) continue;
                memcpy(m, prog[p].text, len + 1);
                if (*a) m[at] = *a; else memmove(m + at, m + at + 1, len - at);
                u32 c = 0xFFFFu;
                const int ok = rsx_vp_screen_texcoord_w(m, 3, &c);
                tried++;
                if (!ok) refused++;
                else if (c == prog[p].c) {
                    accepted_same++;
                    /* Allowed only where the change is outside what the value
                     * of tc3.xy and of the position depend on: an unrelated
                     * block (A_MID / B_MID / B_MID2: other outputs and
                     * registers), "_v" declarations, or the epilogue's other
                     * outputs. Decide by the statement the character is in. */
                    const char* ls = q; while (ls > prog[p].text && ls[-1] != '\n') ls--;
                    const char* bs = q; while (bs > prog[p].text && strncmp(bs, "    { float4 _v", 15)) bs--;
                    const int in_epilogue = q >= strstr(prog[p].text, "    VSOutput Out;");
                    const int unrelated = !strncmp(bs, "    { float4 _v = (float4)((vp_c[467]).xxxx)", 43) ||
                                          !strncmp(bs, "    { float4 _v = (float4)(vp_mul(((r[1]).xxxx),((r[3]).xyzx))", 61) ||
                                          !strncmp(bs, "    { float4 _v = (float4)(vp_mul(((r[1]).xyzx),((v[8]).zzzz))", 61);
                    if (!in_epilogue && !unrelated) {
                        printf("[FAIL] mutant of %s accepted with the same constant: offset %zu '%c' -> '%c' in: %.*s\n",
                               prog[p].name, at, ch, *a ? *a : '~', (int)(strcspn(ls, "\n")), ls);
                        g_fail++;
                    }
                } else accepted_other++;
                if (!*a) break;
            }
        }
        free(m);
        CHECK(tried > 1000 && refused > tried * 3 / 4,
              "allocation %s: %u single-character mutants, %u refused, %u accepted in statements the proof does not depend on, "
              "%u accepted as a proof for another constant", prog[p].name, tried, refused, accepted_same, accepted_other);
    }
}

/* ---- the arithmetic ---------------------------------------------------------
 * A triangle with three different w, s per vertex computed as the vertex
 * program does (float: x * (1/w), * c.xy + c.zw, * w), interpolated as a
 * rasteriser does (perspective-correct: sum(l_i * a_i / w_i) / sum(l_i / w_i),
 * l the screen-space barycentrics of the pixel centre), times the fragment's
 * 1/w. For c = (vx / W, vy / H, tx / W, ty / H) the result times (W, H) must
 * be the pixel centre: the texel NEAREST picks is then the fragment's own. */
static float frand(unsigned* s) { *s = *s * 1664525u + 1013904223u; return (float)(*s >> 8) / 16777216.0f; }
static float mul0(float a, float b) { return (a == 0.0f || b == 0.0f) ? 0.0f : a * b; }

static void test_model(void)
{
    const float W = 1280.0f, H = 720.0f;
    const float vs[2] = { 640.0f, -360.0f }, vt[2] = { 640.0f, 360.0f };       /* the game's viewport */
    const float c[4] = { vs[0] / W, vs[1] / H, vt[0] / W, vt[1] / H };
    unsigned seed = 12345u;
    double worst = 0.0; u32 pixels = 0, wrong_texel = 0;
    for (int tri = 0; tri < 4000; tri++) {
        float clip[3][4], win[3][2], tcw[3][2], iw[3];
        for (int i = 0; i < 3; i++) {
            const float w = 0.05f + frand(&seed) * (tri % 4 == 0 ? 2000.0f : 40.0f);
            const float nx = frand(&seed) * 2.4f - 1.2f, ny = frand(&seed) * 2.4f - 1.2f;
            clip[i][0] = nx * w; clip[i][1] = ny * w; clip[i][3] = w;
            const float rcp = 1.0f / w;
            const float ndx = mul0(clip[i][0], rcp), ndy = mul0(clip[i][1], rcp);
            const float sx = mul0(ndx, c[0]) + c[2], sy = mul0(ndy, c[1]) + c[3];
            tcw[i][0] = mul0(w, sx); tcw[i][1] = mul0(w, sy);
            win[i][0] = (clip[i][0] / w) * vs[0] + vt[0]; win[i][1] = (clip[i][1] / w) * vs[1] + vt[1];
            iw[i] = 1.0f / w;
        }
        const double area = (double)(win[1][0] - win[0][0]) * (win[2][1] - win[0][1]) -
                            (double)(win[2][0] - win[0][0]) * (win[1][1] - win[0][1]);
        if (fabs(area) < 4.0) continue;
        for (int k = 0; k < 24; k++) {
            /* a pixel centre inside the triangle and the target */
            float l0 = frand(&seed), l1 = frand(&seed);
            if (l0 + l1 > 1.0f) { l0 = 1.0f - l0; l1 = 1.0f - l1; }
            const float gx = l0 * win[0][0] + l1 * win[1][0] + (1.0f - l0 - l1) * win[2][0];
            const float gy = l0 * win[0][1] + l1 * win[1][1] + (1.0f - l0 - l1) * win[2][1];
            const float px = floorf(gx) + 0.5f, py = floorf(gy) + 0.5f;
            if (px < 0.0f || py < 0.0f || px > W || py > H) continue;
            const double b0 = ((double)(win[1][0] - px) * (win[2][1] - py) - (double)(win[2][0] - px) * (win[1][1] - py)) / area;
            const double b1 = ((double)(win[2][0] - px) * (win[0][1] - py) - (double)(win[0][0] - px) * (win[2][1] - py)) / area;
            const double b2 = 1.0 - b0 - b1;
            if (b0 < 0.0 || b1 < 0.0 || b2 < 0.0) continue;
            const float f0 = (float)b0, f1 = (float)b1, f2 = (float)b2;
            const float den = f0 * iw[0] + f1 * iw[1] + f2 * iw[2];                       /* the fragment's 1/w */
            const float tx = (f0 * tcw[0][0] * iw[0] + f1 * tcw[1][0] * iw[1] + f2 * tcw[2][0] * iw[2]) / den;
            const float ty = (f0 * tcw[0][1] * iw[0] + f1 * tcw[1][1] * iw[1] + f2 * tcw[2][1] * iw[2]) / den;
            const float inv_w = den;                                                       /* _rsx_inv_w(input.position) */
            const float u = tx * inv_w * W, v = ty * inv_w * H;
            const double e = fmax(fabs((double)u - px), fabs((double)v - py));
            if (e > worst) worst = e;
            if (floorf(u) != floorf(px) || floorf(v) != floorf(py)) wrong_texel++;
            pixels++;
        }
    }
    CHECK(pixels > 20000 && wrong_texel == 0 && worst < 0.05,
          "model: %u fragments of random perspective triangles, (tc * 1/w).xy * (W, H) is the pixel's own centre "
          "(worst %.5f pixel, %u in another texel)", pixels, worst, wrong_texel);
    /* ... and it is NOT when the constant is off by a texel: the per-draw
     * check's tolerance (1/1024 pixel) is what keeps that case out. */
    { const float c2 = (vt[0] + 1.0f) / W; const float w = 3.0f;
      const float sx = mul0(mul0(0.25f * w, 1.0f / w), c[0]) + c2;
      const float u = mul0(w, sx) * (1.0f / w) * W;
      const float px = 0.25f * vs[0] + vt[0];
      CHECK(fabsf(u - px) > 0.9f, "model: a constant one texel off reads the neighbour (%.3f vs %.3f)", u, px); }
}

/* ---- a directory of raw programs ------------------------------------------ */

static u8 g_file[256 * 1024];
static char g_hlsl[512 * 1024];

static void test_dir(const char* dir, int want_fp, int want_vp)
{
    DIR* d = opendir(dir);
    if (!d) { printf("[FAIL] cannot open %s\n", dir); g_fail++; return; }
    struct dirent* e; char path[1024];
    int n_fp = 0, n_vp = 0, hit_fp = 0, hit_vp = 0, hit_z = 0;
    while ((e = readdir(d)) != NULL) {
        const char* n = e->d_name; const size_t L = strlen(n);
        if (L < 3) continue;
        const int isfp = !strcmp(n + L - 3, ".fp"), isvp = !strcmp(n + L - 3, ".vp");
        if (!isfp && !isvp) continue;
        snprintf(path, sizeof path, "%s/%s", dir, n);
        FILE* f = fopen(path, "rb"); if (!f) continue;
        const long sz = (long)fread(g_file, 1, sizeof g_file, f); fclose(f);
        if (isfp) {
            u32 size = rsx_fp_program_size(g_file, (u32)sz); if (!size) size = (u32)sz;
            if (rsx_fp_decompile(g_file, size, 0, g_hlsl, sizeof g_hlsl) < 0) continue;
            n_fp++;
            u32 applied = 0; rsx_fp_fbfetch_info in;
            static const u8 att[16]; static const u8 sel[16][4];
            if (rsx_fp_apply_fbfetch_ex2(g_hlsl, sizeof g_hlsl, 0xFFFFu, att, sel, 0u, &applied, &in) == 0 && in.direct_units) {
                hit_fp++;
                printf("  fp %s (%016llx): units 0x%X through (tc * 1/w), texcoords 0x%X\n", n,
                       (unsigned long long)rsx_fp_structural_hash(g_file, size, 1469598103934665603ull), in.direct_units, in.direct_tcs);
            }
        } else {
            if (rsx_vp_decompile(g_file, (u32)sz, g_hlsl, sizeof g_hlsl) < 0) continue;
            n_vp++;
            for (u32 tc = 0; tc < 9; tc++) {
                u32 c = 0;
                if (rsx_vp_screen_texcoord_w(g_hlsl, tc, &c)) { hit_vp++; printf("  vp %s: tc%u.xy = w * s, constant %u\n", n, tc, c); }
                if (rsx_vp_screen_texcoord(g_hlsl, tc, &c)) hit_z++;
            }
        }
    }
    closedir(d);
    printf("  %d pixel programs, %d read a unit at (tc * 1/w).xy only; %d vertex programs, %d (program, texcoord) proven; "
           "%d proven for the tc.xy / tc.z form\n", n_fp, hit_fp, n_vp, hit_vp, hit_z);
    if (want_fp >= 0) CHECK(hit_fp == want_fp, "pixel programs accepted: %d, expected %d", hit_fp, want_fp);
    if (want_vp >= 0) CHECK(hit_vp == want_vp, "vertex programs accepted: %d, expected %d", hit_vp, want_vp);
}

int main(int argc, char** argv)
{
    test_fp();
    test_vp();
    test_mutations();
    test_model();
    if (argc > 1) test_dir(argv[1], argc > 2 ? atoi(argv[2]) : -1, argc > 3 ? atoi(argv[3]) : -1);
    printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
