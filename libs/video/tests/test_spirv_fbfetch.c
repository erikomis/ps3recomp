/*
 * ps3recomp - framebuffer fetch on the Vulkan shader path
 *
 * A pixel program rewritten by rsx_fp_apply_fbfetch reads its own colour
 * targets through SubpassInput variables. The Vulkan backend binds those from
 * a descriptor set of their own (binding k = colour attachment k), so the
 * SPIR-V has to say exactly that whatever binding glslang picked:
 * rsx_spirv_place_input_attachments. Checked here with no GPU:
 *   - the program translates (glslang takes the [[vk::input_attachment_index]]
 *     form the decompiler emits),
 *   - each input lands on (set, binding = its attachment index),
 *   - the textures, samplers and constants keep the bindings of the contract
 *     in rsx_shader_spirv.h,
 *   - a module with no input is left alone,
 *   - a decoration the front end left out is added.
 * -w <file> also writes the placed module, for spirv-val / spirv-dis.
 *
 * Build, from the repository root (glslang from the system):
 *   cc -std=c11 -Iinclude -Ilibs/video -c libs/video/tests/test_spirv_fbfetch.c
 *   cc -std=c11 -Iinclude -Ilibs/video -c libs/video/rsx_fp_decompiler.c
 *   c++ -std=c++17 -Iinclude -Ilibs/video -DPS3RECOMP_HAVE_SPIRV_TRANSLATION=1 \
 *       -c libs/video/rsx_shader_spirv.cpp
 *   c++ *.o -lglslang -lSPIRV -lglslang-default-resource-limits -o test_spirv_fbfetch
 */
#include "rsx_fp_decompiler.h"
#include "rsx_shader_spirv.h"

#include <stdio.h>
#include <string.h>

static int g_pass, g_fail;
#define CHECK(cond, ...) do { if (cond) { printf("[PASS] " __VA_ARGS__); g_pass++; } \
                              else { printf("[FAIL] " __VA_ARGS__); g_fail++; } printf("\n"); } while (0)

enum { OP_NAME = 5, OP_DECORATE = 71, DEC_BINDING = 33, DEC_SET = 34, DEC_INDEX = 43 };

/* The value of decoration `dec` on `id`, or -1; *count: how many there are. */
static long deco(const u32* w, u32 n, u32 id, u32 dec, u32* count)
{
    long v = -1;
    if (count) *count = 0;
    for (u32 i = 5; i < n; i += w[i] >> 16) {
        if (!(w[i] >> 16)) break;
        if ((w[i] & 0xFFFFu) == OP_DECORATE && (w[i] >> 16) >= 4 && w[i + 1] == id && w[i + 2] == dec) {
            v = (long)w[i + 3];
            if (count) (*count)++;
        }
    }
    return v;
}

static u32 id_named(const u32* w, u32 n, const char* name)
{
    for (u32 i = 5; i < n; i += w[i] >> 16) {
        if (!(w[i] >> 16)) break;
        if ((w[i] & 0xFFFFu) == OP_NAME && !strcmp((const char*)&w[i + 2], name)) return w[i + 1];
    }
    return 0;
}

/* The id carrying InputAttachmentIndex `k`, or 0. */
static u32 id_input(const u32* w, u32 n, u32 k)
{
    for (u32 i = 5; i < n; i += w[i] >> 16) {
        if (!(w[i] >> 16)) break;
        if ((w[i] & 0xFFFFu) == OP_DECORATE && (w[i] >> 16) >= 4 && w[i + 2] == DEC_INDEX && w[i + 3] == k)
            return w[i + 1];
    }
    return 0;
}

static char g_hlsl[1 << 16];
static u32  g_spv[1 << 16];
static char g_log[2048];

int main(int argc, char** argv)
{
    const char* out_path = (argc > 2 && !strcmp(argv[1], "-w")) ? argv[2] : NULL;
    if (!rsx_hlsl_to_spirv_available()) { printf("glslang not built in; nothing to test\n"); return 0; }

    /* The decal shape of test_shader_msl.c: units 2 and 3 read attachments 0
     * and 1, unit 0 is an ordinary texture, unit 1 stays one. */
    snprintf(g_hlsl, sizeof g_hlsl, "%s",
        "cbuffer PSConstants : register(b1) { float4 fp_constants[4]; };\n"
        "struct PSInput { float4 position : SV_POSITION; float4 tc2 : TEXCOORD2; float4 tc3 : TEXCOORD3; };\n"
        "struct PSOutput { float4 t0 : SV_TARGET0; float4 t1 : SV_TARGET1; };\n"
        "Texture2D    rsx_tex[16] : register(t0);\n"
        "SamplerState rsx_samp[16] : register(s0);\n"
        "float4 _rsx_inv_w(float4 p) { return (float4)(1.0 / p.w); }\n"
        "PSOutput main(PSInput input) {\n"
        "    PSOutput o;\n"
        "    float4 a = rsx_tex[2].Sample(rsx_samp[2], (((input.tc3 * _rsx_inv_w(input.position))).xyzw).xy);\n"
        "    float4 b = rsx_tex[3].Sample(rsx_samp[3], (((input.tc3 * _rsx_inv_w(input.position))).xyzw).xy);\n"
        "    float4 c = rsx_tex[0].Sample(rsx_samp[0], ((input.tc2).xyzw).xy);\n"
        "    float4 d = rsx_tex[1].Sample(rsx_samp[1], (((input.tc3 * _rsx_inv_w(input.position))).xyzw).xy)\n"
        "             + rsx_tex[1].Sample(rsx_samp[1], ((input.tc2).xyzw).xy);\n"
        "    o.t0 = lerp(a, c, 0.5) + d + fp_constants[0]; o.t1 = b;\n"
        "    return o;\n"
        "}\n");
    static char plain[sizeof g_hlsl];
    memcpy(plain, g_hlsl, sizeof plain);

    u8 att[16] = {0}, sel[16][4] = {{0}};
    att[2] = 0; att[3] = 1;
    for (int u = 0; u < 16; u++) { sel[u][0] = 3; sel[u][1] = 0; sel[u][2] = 1; sel[u][3] = 2; }
    u32 applied = 0;
    CHECK(rsx_fp_apply_fbfetch(g_hlsl, sizeof g_hlsl, 0xEu, att, sel, &applied) == 0 && applied == 0xCu,
          "units 2 and 3 converted (0x%X)", applied);

    u32 n = 0;
    const int rc = rsx_hlsl_to_spirv(g_hlsl, RSX_SHADER_STAGE_FRAGMENT, g_spv, sizeof g_spv / 4, &n, g_log, sizeof g_log);
    CHECK(rc == 0 && n > 5, "the fetching program translates to SPIR-V%s%s", rc ? ": " : "", rc ? g_log : "");
    if (rc) { printf("\n%d passed, %d failed\n", g_pass, g_fail); return 1; }

    const u32 tex = id_named(g_spv, n, "rsx_tex"), samp = id_named(g_spv, n, "rsx_samp");
    const u32 n_before = n;
    u32 mask = 0;
    CHECK(rsx_spirv_place_input_attachments(g_spv, &n, sizeof g_spv / 4, 2u, &mask) == 0 && mask == 3u,
          "attachments 0 and 1 found (mask 0x%X)", mask);
    for (u32 k = 0; k < 2; k++) {
        const u32 id = id_input(g_spv, n, k);
        u32 nb = 0, ns = 0;
        const long b = deco(g_spv, n, id, DEC_BINDING, &nb), s = deco(g_spv, n, id, DEC_SET, &ns);
        CHECK(id && b == (long)k && s == 2 && nb == 1 && ns == 1,
              "input attachment %u: set %ld binding %ld (one decoration each: %u, %u)", k, s, b, ns, nb);
    }
    CHECK(tex && deco(g_spv, n, tex, DEC_BINDING, NULL) == (long)RSX_SPIRV_TEXTURE_BINDING &&
          deco(g_spv, n, tex, DEC_SET, NULL) == 0, "the texture array stays at set 0 binding %u", RSX_SPIRV_TEXTURE_BINDING);
    CHECK(samp && deco(g_spv, n, samp, DEC_BINDING, NULL) == (long)RSX_SPIRV_SAMPLER_BINDING &&
          deco(g_spv, n, samp, DEC_SET, NULL) == 0, "the sampler array stays at set 0 binding %u", RSX_SPIRV_SAMPLER_BINDING);
    CHECK(n >= n_before && n <= n_before + 16u, "the module grew by at most the added decorations (%u -> %u words)", n_before, n);
    if (out_path) { FILE* f = fopen(out_path, "wb"); if (f) { fwrite(g_spv, 4, n, f); fclose(f); } }

    /* Idempotent, and to another set. */
    u32 n2 = n;
    CHECK(rsx_spirv_place_input_attachments(g_spv, &n2, sizeof g_spv / 4, 1u, &mask) == 0 && n2 == n && mask == 3u &&
          deco(g_spv, n, id_input(g_spv, n, 1), DEC_SET, NULL) == 1 &&
          deco(g_spv, n, id_input(g_spv, n, 1), DEC_BINDING, NULL) == 1, "placing again only rewrites (set 1)");

    /* A decoration that is not there is added: drop attachment 0's set and
     * binding by turning them into decorations of an id nothing has. */
    {
        const u32 id0 = id_input(g_spv, n, 0), bound = g_spv[3];
        for (u32 i = 5; i < n; i += g_spv[i] >> 16)
            if ((g_spv[i] & 0xFFFFu) == OP_DECORATE && g_spv[i + 1] == id0 &&
                (g_spv[i + 2] == DEC_BINDING || g_spv[i + 2] == DEC_SET)) g_spv[i + 1] = bound - 1u;
        u32 n3 = n, nb = 0, ns = 0;
        const int r3 = rsx_spirv_place_input_attachments(g_spv, &n3, sizeof g_spv / 4, 2u, &mask);
        const long b = deco(g_spv, n3, id0, DEC_BINDING, &nb), s = deco(g_spv, n3, id0, DEC_SET, &ns);
        CHECK(r3 == 0 && n3 == n + 8u && b == 0 && s == 2 && nb == 1 && ns == 1,
              "missing set and binding are added (%u -> %u words, set %ld binding %ld)", n, n3, s, b);
        u32 walked = 5; while (walked < n3 && (g_spv[walked] >> 16)) walked += g_spv[walked] >> 16;
        CHECK(walked == n3, "the module still walks instruction by instruction");
        u32 n4 = n3;
        CHECK(rsx_spirv_place_input_attachments(g_spv, &n4, n3 + 3u, 2u, &mask) == 0 && n4 == n3,
              "nothing to add: no room needed");
        for (u32 i = 5; i < n3; i += g_spv[i] >> 16)
            if ((g_spv[i] & 0xFFFFu) == OP_DECORATE && g_spv[i + 1] == id0 && g_spv[i + 2] == DEC_SET) g_spv[i + 1] = bound - 1u;
        n4 = n3;
        CHECK(rsx_spirv_place_input_attachments(g_spv, &n4, n3 + 3u, 2u, &mask) == -1,
              "no room for an added decoration is an error");
    }

    /* The same program without the rewrite reads no attachment. */
    {
        u32 m = 0;
        const int r = rsx_hlsl_to_spirv(plain, RSX_SHADER_STAGE_FRAGMENT, g_spv, sizeof g_spv / 4, &m, g_log, sizeof g_log);
        static u32 copy[sizeof g_spv / 4];
        memcpy(copy, g_spv, (size_t)m * 4u);
        u32 m2 = m; mask = 77u;
        CHECK(r == 0 && rsx_spirv_place_input_attachments(g_spv, &m2, sizeof g_spv / 4, 2u, &mask) == 0 &&
              mask == 0 && m2 == m && !memcmp(copy, g_spv, (size_t)m * 4u), "a program with no input is unchanged");
    }
    {
        u32 bad[8] = { 0x12345678u, 0, 0, 8, 0, 0, 0, 0 }, nb = 8;
        CHECK(rsx_spirv_place_input_attachments(bad, &nb, 8, 2u, &mask) == -1, "not SPIR-V is an error");
    }

    /* RSX_FP_FBFETCH_PROJ (inFAMOUS 1's decals, fp ac5d99e6374e346b): units
     * 0 and 1 read attachments 0 and 1 at r[0].xy = tc2.xy / tc2.z, unit 1
     * through the sign-expansion wrapper; unit 2 is an ordinary texture. */
    {
        snprintf(g_hlsl, sizeof g_hlsl, "%s",
            "struct PSInput { float4 position : SV_POSITION; float4 tc0 : TEXCOORD0; float4 tc2 : TEXCOORD2; };\n"
            "struct PSOutput { float4 t0 : SV_TARGET0; float4 t1 : SV_TARGET1; };\n"
            "#define _rsx_inv_w(p) (1.0 / (p).w)\n"
            "Texture2D    rsx_tex[16] : register(t0);\n"
            "SamplerState rsx_samp[16] : register(s0);\n"
            "float4 _rsx_expand_input(float4 v, uint m, bool s) { return v * 2.0 - 1.0; }\n"
            "PSOutput main(PSInput input) {\n"
            "    float4 r[48]; float4 h[48];\n"
            "    [unroll] for (int _i = 0; _i < 48; _i++) { r[_i] = (float4)0; h[_i] = (float4)0; }\n"
            "    { float4 _v = (float4)((((input.tc2 * _rsx_inv_w(input.position))).xyzw) / (((input.tc2 * _rsx_inv_w(input.position))).zzzz).x); r[0].xy = _v.xy; }\n"
            "    { float4 _v = (float4)(_rsx_expand_input(rsx_tex[1].Sample(rsx_samp[1], ((r[0]).xyzw).xy), 15u, false)); h[5].xyz = _v.xyz; }\n"
            "    { float4 _v = (float4)(rsx_tex[2].Sample(rsx_samp[2], ((input.tc0).xyzw).xy)); h[4].xyzw = _v.xyzw; }\n"
            "    { float4 _v = (float4)(rsx_tex[0].Sample(rsx_samp[0], ((r[0]).xyzw).xy)); h[0].xyzw = _v.xyzw; }\n"
            "    { float4 _v = (float4)(((h[4]).wwww) * ((h[4]).xyzw) + ((h[0]).xyzw)); h[0].xyzw = _v.xyzw; }\n"
            "    PSOutput _out;\n"
            "    _out.t0 = h[0]; _out.t1 = h[5];\n"
            "    return _out;\n"
            "}\n");
        u8 patt[16] = {0}; patt[0] = 0; patt[1] = 1;
        u32 pa = 0, pu = 0, pt = 0, pn = 0, pmask = 0;
        CHECK(rsx_fp_apply_fbfetch_ex(g_hlsl, sizeof g_hlsl, 0x3u, patt, sel, RSX_FP_FBFETCH_PROJ, &pa, &pu, &pt) == 0 &&
              pa == 0x3u && pu == 0x3u && pt == 0x4u, "tc.xy / tc.z form: units 0 and 1 converted through tc2 (0x%X, 0x%X, 0x%X)", pa, pu, pt);
        CHECK(strstr(g_hlsl, "_rsx_expand_input(_rsx_fb1(), 15u, false)") != NULL, "the expansion wrapper keeps its arguments");
        const int prc = rsx_hlsl_to_spirv(g_hlsl, RSX_SHADER_STAGE_FRAGMENT, g_spv, sizeof g_spv / 4, &pn, g_log, sizeof g_log);
        CHECK(prc == 0 && pn > 5, "that program translates to SPIR-V%s%s", prc ? ": " : "", prc ? g_log : "");
        CHECK(prc == 0 && rsx_spirv_place_input_attachments(g_spv, &pn, sizeof g_spv / 4, 2u, &pmask) == 0 && pmask == 3u,
              "and reads attachments 0 and 1 (mask 0x%X)", pmask);
    }

    printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
