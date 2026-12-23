/*
 * ps3recomp - framebuffer fetch at tc.xy / tc.z (PS3RECOMP_ENG_FBFETCH_PROJ)
 *
 * inFAMOUS 1's hand-blended decals sample the target they draw into at
 * r[0].xy = tc2.xy / tc2.z, tc2 = (w * s, w) from the vertex program. The
 * engine may read the attachment instead of a copy only when both texts are
 * of exactly that shape; these are the two text checks, with no GPU:
 *   rsx_fp_apply_fbfetch_ex(RSX_FP_FBFETCH_PROJ)  the pixel program's side
 *   rsx_vp_screen_texcoord                        the vertex program's side
 * Each is given the shape as the decompilers write it (taken from the three
 * decal programs) and then one deviation at a time, which must be refused.
 *
 * With a directory of raw programs (RPCS3's shaders_cache/raw: *.fp, *.vp) it
 * also decompiles every one of them and lists those the checks accept. For
 * inFAMOUS 1 (NPUA80480): the three decal pixel programs through tc2 (plus a
 * light program that divides tc0, which no vertex program backs, so the pair
 * is refused) and the decals' three vertex programs, constant 467:
 *   test_fbfetch_proj <raw dir> [expected fp count] [expected vp count]
 *   test_fbfetch_proj .../NPUA80480/.../shaders_cache/raw 4 3
 *
 * Build, from the repository root:
 *   cc -std=gnu17 -Iinclude -Ilibs/video libs/video/tests/test_fbfetch_proj.c \
 *      libs/video/rsx_fp_decompiler.c libs/video/rsx_vp_decompiler.c -lm -o test_fbfetch_proj
 */
#include "rsx_fp_decompiler.h"
#include "rsx_vp_decompiler.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass, g_fail;
#define CHECK(cond, ...) do { if (cond) { printf("[PASS] " __VA_ARGS__); g_pass++; } \
                              else { printf("[FAIL] " __VA_ARGS__); g_fail++; } printf("\n"); } while (0)

/* ---- the pixel program ---------------------------------------------------- */

#define FP_HEAD \
    "Texture2D   rsx_tex0 : register(t0);\n" \
    "Texture2D   rsx_tex1 : register(t1);\n" \
    "float4 main(PSInput input) : SV_TARGET {\n" \
    "    float4 r[48]; float4 h[48];\n" \
    "    [unroll] for (int _i = 0; _i < 48; _i++) { r[_i] = (float4)0; h[_i] = (float4)0; }\n" \
    "    { float4 _v = (float4)(rsx_tex1.Sample(rsx_samp[1], ((input.tc0).xyzw).xy)); h[2].xyzw = _v.xyzw; }\n"
#define FP_DIV(tca, tcb, sw, reg) \
    "    { float4 _v = (float4)((((input.tc" #tca " * _rsx_inv_w(input.position))).xyzw) / (((input.tc" #tcb \
    " * _rsx_inv_w(input.position)))." #sw ").x); " reg ".xy = _v.xy; }\n"
#define FP_USE \
    "    { float4 _v = (float4)(rsx_tex0.Sample(rsx_samp[0], ((r[0]).xyzw).xy)); h[0].xyzw = _v.xyzw; }\n"
#define FP_TAIL \
    "    { float4 _v = (float4)(((h[2]).wwww) * ((h[1]).xyzw) + ((h[0]).xyzw)); h[0].xyzw = _v.xyzw; }\n" \
    "    float4 _o = h[0];\n" \
    "    return (_o == _o) ? _o : (float4)0;\n" \
    "}\n"

static const u8 g_att[16] = { 0 };
static const u8 g_sel[16][4] = { { 3, 0, 1, 2 }, { 3, 0, 1, 2 } };

/* Apply with the form allowed; *units, *tcs as the function reports them. */
static u32 fp_try(const char* text, u32 flags, u32* units, u32* tcs, char* out, size_t out_cap)
{
    static char buf[16384];
    snprintf(buf, sizeof buf, "%s", text);
    u32 applied = 0xDEADu;
    *units = *tcs = 0xDEADu;
    const int r = rsx_fp_apply_fbfetch_ex(buf, sizeof buf, 1u, g_att, g_sel, flags, &applied, units, tcs);
    if (out) snprintf(out, out_cap, "%s", buf);
    return r == 0 ? applied : 0xBADu;
}

static void test_fp(void)
{
    u32 units, tcs; static char out[16384];
    static const char good[] = FP_HEAD FP_DIV(2, 2, zzzz, "r[0]") FP_USE FP_TAIL;

    u32 a = fp_try(good, RSX_FP_FBFETCH_PROJ, &units, &tcs, out, sizeof out);
    CHECK(a == 1u && units == 1u && tcs == (1u << 2), "decal shape: unit 0 converted through tc2 (applied 0x%X units 0x%X tcs 0x%X)", a, units, tcs);
    CHECK(strstr(out, "_rsx_fb0()") && !strstr(out, "rsx_tex0.Sample") && strstr(out, "rsx_tex1.Sample") &&
          strstr(out, "SubpassInput<float4> _rsx_att0"), "the Sample became the attachment read, the other unit is untouched");
    CHECK(strstr(out, "r[0].xy = _v.xy;") != NULL, "the divide itself stays in the program");

    a = fp_try(good, 0u, &units, &tcs, out, sizeof out);
    CHECK(a == 0u && units == 0u && tcs == 0u && !strcmp(out, good), "without the flag: not converted, text unchanged");
    { static char buf[16384]; snprintf(buf, sizeof buf, "%s", good); u32 ap = 7;
      rsx_fp_apply_fbfetch(buf, sizeof buf, 1u, g_att, g_sel, &ap);
      CHECK(ap == 0u && !strcmp(buf, good), "rsx_fp_apply_fbfetch (no flags) is unchanged by the new form"); }

    static const struct { const char* what; const char* text; } bad[] = {
        { "register written a second time",
          FP_HEAD FP_DIV(2, 2, zzzz, "r[0]") "    { float4 _v = (float4)((h[2]).xyzw); r[0].x = _v.x; }\n" FP_USE FP_TAIL },
        { "register written a second time after the use",
          FP_HEAD FP_DIV(2, 2, zzzz, "r[0]") FP_USE "    { float4 _v = (float4)((h[2]).xyzw); r[0].y = _v.y; }\n" FP_TAIL },
        { "divide under a branch",
          FP_HEAD "    if (cc0.x > 0.0) {\n" FP_DIV(2, 2, zzzz, "r[0]") "    }\n" FP_USE FP_TAIL },
        { "divide after the use", FP_HEAD FP_USE FP_DIV(2, 2, zzzz, "r[0]") FP_TAIL },
        { "divided by w, not z", FP_HEAD FP_DIV(2, 2, wwww, "r[0]") FP_USE FP_TAIL },
        { "numerator and denominator from different texcoords", FP_HEAD FP_DIV(2, 3, zzzz, "r[0]") FP_USE FP_TAIL },
        { "divide lands in another register", FP_HEAD FP_DIV(2, 2, zzzz, "r[1]") FP_USE FP_TAIL },
        { "no divide at all", FP_HEAD FP_USE FP_TAIL },
        { "unit also sampled at another coordinate",
          FP_HEAD FP_DIV(2, 2, zzzz, "r[0]") FP_USE
          "    { float4 _v = (float4)(rsx_tex0.Sample(rsx_samp[0], ((input.tc0).xyzw).xy)); h[3].xyzw = _v.xyzw; }\n" FP_TAIL },
        { "sampled at the register's zw",
          FP_HEAD FP_DIV(2, 2, zzzz, "r[0]")
          "    { float4 _v = (float4)(rsx_tex0.Sample(rsx_samp[0], ((r[0]).zwzw).xy)); h[0].xyzw = _v.xyzw; }\n" FP_TAIL },
        { "coordinate offset after the divide",
          FP_HEAD FP_DIV(2, 2, zzzz, "r[0]")
          "    { float4 _v = (float4)(rsx_tex0.Sample(rsx_samp[0], ((r[0]).xyzw + (h[2]).xyzw).xy)); h[0].xyzw = _v.xyzw; }\n" FP_TAIL },
    };
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        a = fp_try(bad[i].text, RSX_FP_FBFETCH_PROJ, &units, &tcs, out, sizeof out);
        CHECK(a == 0u && units == 0u && !strcmp(out, bad[i].text), "refused: %s", bad[i].what);
    }
}

/* ---- the vertex program --------------------------------------------------- */

#define VP_HEAD \
    "VSOutput main(VSInput input) {\n" \
    "    float4 r[32]; float4 o[16];\n" \
    "    [unroll] for (int _i=0;_i<32;_i++) r[_i]=(float4)0;\n" \
    "    [unroll] for (int _j=0;_j<16;_j++) o[_j]=float4(0,0,0,1);\n" \
    "    { float4 _v = (float4)(vp_mul(((r[0]).wwww),((vp_c[263]).xyzw))+((r[1]).xyzw));\n        r[0].xyzw = _v.xyzw;\n    }\n" \
    "    { float4 _v = (float4)(((vp_c[466]).xyxx)+((v[8]).xyxx));\n        o[7].xy = _v.xy;\n    }\n"
#define VP_POS  "    { float4 _v = (float4)((r[0]).xyzw);\n        o[0].xyzw = _v.xyzw;\n    }\n"
#define VP_RCP  "    { float4 _v = (float4)((1.0/((r[0]).wwww).x));\n        r[1].x = _v.x;\n    }\n"
#define VP_NDC  "    { float4 _v = (float4)(vp_mul(((r[0]).xyxx),((r[1]).xxxx)));\n        r[0].xy = _v.xy;\n    }\n"
#define VP_AFF(ca, cb) \
    "    { float4 _v = (float4)(vp_mul(((r[0]).xyxx),((vp_c[" #ca "]).xyxx))+((vp_c[" #cb "]).zwzz));\n        r[0].xy = _v.xy;\n    }\n"
#define VP_Z(o)  "    { float4 _v = (float4)((r[0]).wwww);\n        o[" #o "].z = _v.z;\n    }\n"
#define VP_XY(o) "    { float4 _v = (float4)(vp_mul(((r[0]).wwww),((r[0]).xyxx)));\n        o[" #o "].xy = _v.xy;\n    }\n"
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
    CHECK(rsx_vp_screen_texcoord(VP_HEAD VP_POS VP_RCP VP_NDC VP_AFF(467, 467) VP_Z(9) VP_XY(9) VP_TAIL, 2, &c) == 1 && c == 467u,
          "decal shape, position first: tc2 = (w * s, w), constant %u", c);
    c = 0;
    CHECK(rsx_vp_screen_texcoord(VP_HEAD VP_RCP VP_POS VP_NDC VP_AFF(467, 467) VP_Z(9) VP_XY(9) VP_TAIL, 2, &c) == 1 && c == 467u,
          "decal shape, reciprocal first: constant %u", c);
    CHECK(rsx_vp_screen_texcoord(VP_HEAD VP_POS VP_RCP VP_NDC VP_AFF(31, 31) VP_Z(10) VP_XY(10) VP_TAIL, 3, &c) == 1 && c == 31u,
          "the same through tc3 and constant 31");
    CHECK(rsx_vp_screen_texcoord(VP_HEAD VP_POS VP_RCP VP_NDC VP_AFF(467, 467) VP_Z(9) VP_XY(9) VP_TAIL, 2, NULL) == 1,
          "no constant asked for");

    static const struct { const char* what; const char* text; u32 tc; } bad[] = {
        { "another texcoord asked for", VP_HEAD VP_POS VP_RCP VP_NDC VP_AFF(467, 467) VP_Z(9) VP_XY(9) VP_TAIL, 3 },
        { "texcoord 0, written from an attribute", VP_HEAD VP_POS VP_RCP VP_NDC VP_AFF(467, 467) VP_Z(9) VP_XY(9) VP_TAIL, 0 },
        { "scale and offset from two constants", VP_HEAD VP_POS VP_RCP VP_NDC VP_AFF(467, 468) VP_Z(9) VP_XY(9) VP_TAIL, 2 },
        { "no divide by w", VP_HEAD VP_POS VP_RCP VP_AFF(467, 467) VP_Z(9) VP_XY(9) VP_TAIL, 2 },
        { "no reciprocal", VP_HEAD VP_POS VP_NDC VP_AFF(467, 467) VP_Z(9) VP_XY(9) VP_TAIL, 2 },
        { "no affine step", VP_HEAD VP_POS VP_RCP VP_NDC VP_Z(9) VP_XY(9) VP_TAIL, 2 },
        { "z and xy into different outputs", VP_HEAD VP_POS VP_RCP VP_NDC VP_AFF(467, 467) VP_Z(10) VP_XY(9) VP_TAIL, 2 },
        { "a statement after the tail",
          VP_HEAD VP_POS VP_RCP VP_NDC VP_AFF(467, 467) VP_Z(9) VP_XY(9)
          "    { float4 _v = (float4)((r[0]).xyzw);\n        o[9].w = _v.w;\n    }\n" VP_TAIL, 2 },
        { "the texcoord also written earlier",
          VP_HEAD "    { float4 _v = (float4)((v[8]).xyzw);\n        o[9].w = _v.w;\n    }\n"
          VP_POS VP_RCP VP_NDC VP_AFF(467, 467) VP_Z(9) VP_XY(9) VP_TAIL, 2 },
        { "the position also written earlier",
          VP_HEAD "    { float4 _v = (float4)((v[0]).xyzw);\n        o[0].z = _v.z;\n    }\n"
          VP_POS VP_RCP VP_NDC VP_AFF(467, 467) VP_Z(9) VP_XY(9) VP_TAIL, 2 },
        { "the position moved between its output and the divide",
          VP_HEAD VP_POS "    { float4 _v = (float4)((v[0]).xyzw);\n        r[0].w = _v.w;\n    }\n"
          VP_RCP VP_NDC VP_AFF(467, 467) VP_Z(9) VP_XY(9) VP_TAIL, 2 },
        { "the tail under a branch",
          VP_HEAD "    if (cc[0].x > 0.0) {\n" VP_POS VP_RCP VP_NDC VP_AFF(467, 467) VP_Z(9) VP_XY(9) "    }\n" VP_TAIL, 2 },
        { "position is not the divided register",
          VP_HEAD "    { float4 _v = (float4)((r[2]).xyzw);\n        o[0].xyzw = _v.xyzw;\n    }\n"
          VP_RCP VP_NDC VP_AFF(467, 467) VP_Z(9) VP_XY(9) VP_TAIL, 2 },
        { "texcoord 9 (not one of t0..t8)", VP_HEAD VP_POS VP_RCP VP_NDC VP_AFF(467, 467) VP_Z(6) VP_XY(6) VP_TAIL, 9 },
        { "not a vertex program", "float4 main(PSInput input) : SV_TARGET { return 0; }\n", 2 },
    };
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++)
        CHECK(rsx_vp_screen_texcoord(bad[i].text, bad[i].tc, &c) == 0, "refused: %s", bad[i].what);
    CHECK(rsx_vp_screen_texcoord(NULL, 2, &c) == 0, "refused: no text");
}

/* ---- a directory of raw programs ------------------------------------------ */

static u8 g_file[256 * 1024];
static char g_hlsl[512 * 1024];

static void test_dir(const char* dir, int want_fp, int want_vp)
{
    DIR* d = opendir(dir);
    if (!d) { printf("[FAIL] cannot open %s\n", dir); g_fail++; return; }
    struct dirent* e; char path[1024];
    int n_fp = 0, n_vp = 0, hit_fp = 0, hit_vp = 0;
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
            u32 applied = 0, units = 0, tcs = 0;
            static const u8 att[16]; static const u8 sel[16][4];
            if (rsx_fp_apply_fbfetch_ex(g_hlsl, sizeof g_hlsl, 0xFFFFu, att, sel, RSX_FP_FBFETCH_PROJ, &applied, &units, &tcs) == 0 && units) {
                hit_fp++;
                printf("  fp %s (%016llx): units 0x%X through texcoords 0x%X\n", n,
                       (unsigned long long)rsx_fp_structural_hash(g_file, size, 1469598103934665603ull), units, tcs);
            }
        } else {
            if (rsx_vp_decompile(g_file, (u32)sz, g_hlsl, sizeof g_hlsl) < 0) continue;
            n_vp++;
            for (u32 tc = 0; tc < 9; tc++) {
                u32 c = 0;
                if (rsx_vp_screen_texcoord(g_hlsl, tc, &c)) { hit_vp++; printf("  vp %s: tc%u = (w * s, w), constant %u\n", n, tc, c); }
            }
        }
    }
    closedir(d);
    printf("  %d pixel programs, %d accepted; %d vertex programs, %d accepted\n", n_fp, hit_fp, n_vp, hit_vp);
    if (want_fp >= 0) CHECK(hit_fp == want_fp, "pixel programs accepted: %d, expected %d", hit_fp, want_fp);
    if (want_vp >= 0) CHECK(hit_vp == want_vp, "vertex programs accepted: %d, expected %d", hit_vp, want_vp);
}

int main(int argc, char** argv)
{
    test_fp();
    test_vp();
    if (argc > 1) test_dir(argv[1], argc > 2 ? atoi(argv[2]) : -1, argc > 3 ? atoi(argv[3]) : -1);
    printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
