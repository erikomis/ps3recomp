/* PS3RECOMP_ENG_FBFETCH_STRICT through the draw engine, with a real program
 * pair of inFAMOUS 2: when does a G-buffer decal read its three targets as
 * attachments, and when does it keep its copies?
 *
 * Needs RPCS3's raw shader cache of inFAMOUS 2 (BCUS98125): the decal pixel
 * program 7214578E17E686D7.fp (fp d85c140c710de801: units 2, 3 and 4 are the
 * three targets it draws into, read at (tc3 * 1/w).xy; units 0 and 1 its own
 * textures) and a decal vertex program, D135E5EAA70DAC12.vp (tc3.xy = w * s,
 * s = ndc.xy * c463.xy + c463.zw). The stub backend says what Vulkan with
 * VK_FBFETCH says (rsx_draw_backend.fbfetch = 2; FBF_CAP=1 in the environment
 * makes it Metal's 1), counts the copies it is asked for and keeps which
 * units each pipeline reads from attachments.
 *
 *   clang -std=gnu17 -O2 -w -DTEST_NEED_MS_NOW -I include -I libs/video -o /tmp/t_fse \
 *     libs/video/tests/test_fbfetch_strict_engine.c libs/video/rsx_draw_engine.c \
 *     libs/video/rsx_dispatch.c libs/video/rsx_vertex_compact.c \
 *     libs/video/rsx_texture_layout.c libs/video/rsx_vp_decompiler.c \
 *     libs/video/rsx_fp_decompiler.c libs/video/rsx_button_icons.c -lm
 *   R=.../cache/BCUS98125/<ppu-...>/shaders_cache/raw
 *   /tmp/t_fse $R                                     strict by default (the backend asks: 1)
 *   PS3RECOMP_ENG_FBFETCH_STRICT=2 /tmp/t_fse $R      LINEAR let through
 *   PS3RECOMP_ENG_FBFETCH_STRICT=0 /tmp/t_fse $R      the text alone decides, as before this knob
 *   PS3RECOMP_ENG_FBFETCH=0 /tmp/t_fse $R             never: copies
 *   FBF_CAP=1 /tmp/t_fse $R                           a backend that does not ask (Metal): copies unless scaled
 *   FBF_CAP=1 PS3RECOMP_ENG_FBFETCH=1 /tmp/t_fse $R   ... told to: the text alone decides, not strict
 * The knobs are read once per process: each run checks what its own setting
 * must do. Without the directory it reports SKIP and exits 77. */
#define main rsx_draw_engine_tests_main
#include "test_rsx_draw_engine.c"
#undef main

#ifdef TEST_NEED_MS_NOW
#include <time.h>
unsigned long long ps3_ms_now(void)
{
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (unsigned long long)t.tv_sec * 1000ull + (unsigned long long)t.tv_nsec / 1000000ull;
}
#endif

static int g_pass, g_fail;
#define CHECK(cond, ...) do { if (cond) { printf("[PASS] " __VA_ARGS__); g_pass++; } \
                              else { printf("[FAIL] " __VA_ARGS__); g_fail++; } printf("\n"); } while (0)

/* ---- backend --------------------------------------------------------------- */
static u32 p_next = 100;
static u32 p_copies, p_pipes, p_draws;
static struct { u32 handle; u32 fetch, samples; } p_pipe[64];   /* units 2..4: read from the attachment / still sampled */
static u32 p_bound_pipe;
static u32 p_color_snapshot(void* u, u32 s) { (void)u; (void)s; p_copies++; return ++p_next; }
static u32 p_surface_view(void* u, u32 s, u32 remap, u32 fmt) { (void)u; (void)remap; (void)fmt; return s; }
static u32 p_pipeline_create(void* u, const char* vs, const char* ps, const rsx_be_render_state* rs,
                             const rsx_vertex_layout_plan* layout, u32 stride, rsx_be_format rt, u32 rt_count)
{
    (void)u; (void)rs; (void)layout; (void)stride; (void)rt; (void)rt_count;
    if (!vs || !ps || !*vs || !*ps || p_pipes >= 64) return 0;
    p_pipe[p_pipes].handle = ++p_next;
    p_pipe[p_pipes].fetch = p_pipe[p_pipes].samples = 0;
    for (u32 k = 2; k <= 4; k++) {
        char a[32], b[32], c[32];
        snprintf(a, sizeof a, "_rsx_fb%u()", k); snprintf(b, sizeof b, "rsx_tex%u.Sample", k); snprintf(c, sizeof c, "rsx_tex[%u].Sample", k);
        if (strstr(ps, a)) p_pipe[p_pipes].fetch |= 1u << k;
        if (strstr(ps, b) || strstr(ps, c)) p_pipe[p_pipes].samples |= 1u << k;
    }
    /* the attachment each unit reads: unit 2 -> target A (0), 3 -> B (1), 4 -> C (2) */
    if (p_pipe[p_pipes].fetch == 0x1Cu &&
        !(strstr(ps, "float4 _rsx_fb2() { float4 c = _rsx_att0.SubpassLoad();") &&
          strstr(ps, "float4 _rsx_fb3() { float4 c = _rsx_att1.SubpassLoad();") &&
          strstr(ps, "float4 _rsx_fb4() { float4 c = _rsx_att2.SubpassLoad();")))
        p_pipe[p_pipes].fetch |= 0x8000u;   /* wrong attachment: never equal to 0x1C */
    return p_pipe[p_pipes++].handle;
}
static void p_bind_pipeline(void* u, u32 p) { (void)u; p_bound_pipe = p; }
static void p_draw(void* u, rsx_topology topology, const void* verts, u32 count, u32 stride,
                   const u32* indices, u32 index_count)
{ p_draws++; stub_draw(u, topology, verts, count, stride, indices, index_count); }
static int p_cap = 2;
static int p_fbfetch(void* u) { (void)u; return p_cap; }

/* The units the last draw's pipeline read from attachments (0x1C: all
 * three), with the units it still samples in the high half. */
static u32 last_fetch(void)
{
    for (u32 i = 0; i < p_pipes; i++)
        if (p_pipe[i].handle == p_bound_pipe) return p_pipe[i].fetch | (p_pipe[i].samples << 16);
    return 0xFFFFFFFFu;
}
#define FETCH_ALL 0x0000001Cu
#define COPY_ALL  0x001C0000u

/* ---- guest state ----------------------------------------------------------- */
static u8 g_buf[64 * 1024];
static long read_raw(const char* dir, const char* name)
{
    char path[1024]; snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE* f = fopen(path, "rb"); if (!f) return -1;
    const long n = (long)fread(g_buf, 1, sizeof g_buf, f); fclose(f);
    return n;
}
static void mf(u32 method, float v) { u32 w; memcpy(&w, &v, 4); m(method, w); }
static void set_const(u32 idx, float x, float y, float z, float w)
{
    m(M_VP_UPLOAD_CONST_ID, idx);
    mf(0x1F00, x); mf(0x1F04, y); mf(0x1F08, z); mf(0x1F0C, w);
}
static void set_viewport(float sx, float sy, float tx, float ty)
{
    mf(0x0A20, tx); mf(0x0A24, ty); mf(0x0A28, 0.5f); mf(0x0A2C, 0.0f);
    mf(0x0A30, sx); mf(0x0A34, sy); mf(0x0A38, 0.5f); mf(0x0A3C, 0.0f);
}
static void unit(u32 u, u32 offset, u32 dim, u32 filter)
{
    const u32 base = M_TEX_UNIT + u * 0x20u;
    m(base + 0x00, offset);
    m(base + 0x04, 2u | (2u << 4) | ((0x85u | 0x20u) << 8) | (1u << 16));
    m(base + 0x08, 0x00030303u);
    m(base + 0x0C, 0x80000000u);
    m(base + 0x10, 0xAAE4u);
    m(base + 0x14, filter);
    m(base + 0x18, (dim << 16) | dim);
    m(base + 0x1C, 0u);
}
#define F_NEAREST 0x01012000u
#define F_LINEAR  0x02022000u
#define DIM 64u
#define TARGET_A 0x00400000u
#define TARGET_B 0x00410000u
#define TARGET_C 0x00420000u

/* One decal draw; returns the copies it asked for. */
static u32 decal(void)
{
    const u32 c0 = p_copies, d0 = p_draws;
    draw_triangle();
    if (p_draws != d0 + 1u) return 99u;   /* dropped */
    return p_copies - c0;
}
static void targets_units(u32 filter)
{
    unit(2u, TARGET_A, DIM, filter); unit(3u, TARGET_B, DIM, filter); unit(4u, TARGET_C, DIM, filter);
}

int main(int argc, char** argv)
{
    if (argc < 2) { printf("SKIP: give RPCS3's shaders_cache/raw directory of BCUS98125\n"); return 77; }
    const char* e = getenv("PS3RECOMP_ENG_FBFETCH_STRICT");
    const char* f = getenv("PS3RECOMP_ENG_FBFETCH");
    const char* cap = getenv("FBF_CAP");
    if (cap) p_cap = atoi(cap);
    const int fbf = f ? atoi(f) : -1;
    /* What the engine must decide: is the fetch wanted at all, and strictly? */
    const int wanted = p_cap != 0 && (fbf > 0 || (fbf < 0 && p_cap == 2));
    const int strict = !wanted ? 0 : e ? atoi(e) : (p_cap == 2 ? 1 : 0);

    vm_base = (u8*)calloc(1, GUEST_BYTES);
    if (!vm_base) { printf("no guest memory\n"); return 2; }
    ppu_vm_size = GUEST_BYTES;
    for (u32 i = 0; i < 3 * 4; i++) { u8* p = vm_base + VTX_OFFSET + i * 4; p[0] = 0x3F; p[1] = 0x80; p[2] = 0; p[3] = 0; }

    static rsx_draw_backend be;
    be = g_stub_backend;
    be.color_snapshot = p_color_snapshot; be.surface_view = p_surface_view;
    be.pipeline_create = p_pipeline_create; be.bind_pipeline = p_bind_pipeline;
    be.draw = p_draw; be.fbfetch = p_cap < 0 ? NULL : p_fbfetch;
    memset(&stub, 0, sizeof stub);
    rsx_draw_engine_set_backend(&be);
    if (rsx_draw_engine_init(1280, 720) != 0) { printf("engine init failed\n"); return 2; }

    /* Three colour targets (the G-buffer: albedo, normals, material). */
    m(M_CONTEXT_DMA_COLOR_A, DMA_MAIN); m(M_CONTEXT_DMA_COLOR_B, DMA_MAIN); m(M_CONTEXT_DMA_COLOR_C, DMA_MAIN);
    m(0x0198, DMA_MAIN);
    m(M_SURFACE_CLIP_H, DIM << 16);
    m(M_SURFACE_CLIP_V, DIM << 16);
    m(M_COLOR_A_OFFSET, TARGET_A); m(M_COLOR_B_OFFSET, TARGET_B); m(M_COLOR_C_OFFSET, TARGET_C);
    m(M_COLOR_TARGET, 0x17u);                     /* MRT: A, B, C */
    m(M_VTXFMT, 2u | (4u << 4) | (16u << 8));
    m(M_VTXBUF_OFFSET, 0x80000000u | VTX_OFFSET);
    m(0x0A00, DIM << 16); m(0x0A04, DIM << 16);

    long n = read_raw(argv[1], "D135E5EAA70DAC12.vp");
    if (n < 16) { printf("SKIP: D135E5EAA70DAC12.vp not in %s\n", argv[1]); return 77; }
    m(0x1E9C, 0u);
    for (long i = 0; i + 4 <= n; i += 4) { u32 w; memcpy(&w, g_buf + i, 4); m(0x0B80u + (u32)(i & 12), w); }
    m(0x1EA0, 0u);
    n = read_raw(argv[1], "7214578E17E686D7.fp");
    if (n < 16) { printf("SKIP: 7214578E17E686D7.fp not in %s\n", argv[1]); return 77; }
    const u32 fp_off = 0x00300000u;
    memcpy(vm_base + fp_off, g_buf, (size_t)n);
    m(0x08E4, fp_off | 2u);

    /* An identity-ish transform so the program has numbers; the checks do
     * not depend on them. */
    for (u32 r = 256; r < 300; r++) set_const(r, (r & 3u) == 0, (r & 3u) == 1, (r & 3u) == 2, (r & 3u) == 3);
    set_const(463u, 0.5f, -0.5f, 0.5f, 0.5f);
    set_viewport(DIM * 0.5f, -(DIM * 0.5f), DIM * 0.5f, DIM * 0.5f);
    unit(0u, 0x00100000u, 8u, F_LINEAR);              /* the decal's own textures */
    unit(1u, 0x00110000u, 8u, F_LINEAR);
    targets_units(F_NEAREST);                         /* the three targets themselves */

    printf("backend fbfetch %d, PS3RECOMP_ENG_FBFETCH %s, PS3RECOMP_ENG_FBFETCH_STRICT %s: fetch %s, %s\n", p_cap,
           f ? f : "unset", e ? e : "unset", wanted ? "wanted" : "not wanted", strict ? "strict" : "not strict");
    u32 c = decal();
    if (!wanted) {
        CHECK(c == 3u && last_fetch() == COPY_ALL, "no fetch: three copies (%u copies, pipeline 0x%X)", c, last_fetch());
        for (int i = 0; i < 4; i++) c += decal();
        CHECK(c == 15u && p_pipes == 1u, "three copies per draw, one pipeline (%u copies, %u pipelines)", c, p_pipes);
    } else if (!strict) {
        CHECK(c == 0u && last_fetch() == FETCH_ALL, "not strict: the attachments from the first draw (%u copies, pipeline 0x%X)", c, last_fetch());
        set_const(463u, 0.5f, 0.5f, 0.25f, 0.5f);
        targets_units(F_LINEAR);
        c = decal();
        CHECK(c == 0u && last_fetch() == FETCH_ALL && p_pipes == 1u,
              "not strict: whatever the constant and the filter (the text alone decides, as before the knob)");
    } else {
        CHECK(c == 3u && last_fetch() == COPY_ALL, "first draw of the pair: the copies (%u copies, pipeline 0x%X)", c, last_fetch());
        c = decal();
        CHECK(c == 0u && last_fetch() == FETCH_ALL, "constant = viewport / size, NEAREST: the three attachments, no copy (%u copies, pipeline 0x%X)", c, last_fetch());
        c = decal() + decal();
        CHECK(c == 0u && p_pipes == 2u, "and so the next draws (%u copies, %u pipelines)", c, p_pipes);

        set_const(463u, 0.5f, -0.5f, 0.5f + 0.5f / DIM, 0.5f);
        c = decal();
        CHECK(c == 3u && last_fetch() == COPY_ALL, "constant off by half a texel in x: the copies (%u copies, pipeline 0x%X)", c, last_fetch());
        set_const(463u, 0.5f, 0.5f, 0.5f, 0.5f);
        c = decal();
        CHECK(c == 3u && last_fetch() == COPY_ALL, "constant with y not flipped: the copies");
        set_const(463u, 0.5f, -0.5f, 0.5f, 0.5f + 0.01f / DIM);
        c = decal();
        CHECK(c == 3u && last_fetch() == COPY_ALL, "constant off by 1/100 texel in y: the copies");
        set_const(463u, 0.5f, -0.5f, 0.5f, 0.5f);
        c = decal();
        CHECK(c == 0u && last_fetch() == FETCH_ALL, "constant back: the attachments again");
        set_const(466u, 0.25f, -0.25f, 0.25f, 0.25f);
        c = decal();
        CHECK(c == 0u && last_fetch() == FETCH_ALL, "another constant (466) changing: nothing, this program reads 463");

        set_viewport(DIM * 0.25f, -(DIM * 0.25f), DIM * 0.25f, DIM * 0.25f);
        c = decal();
        CHECK(c == 3u && last_fetch() == COPY_ALL, "viewport over a quarter of the target: the copies");
        set_viewport(DIM * 0.5f, DIM * 0.5f, DIM * 0.5f, DIM * 0.5f);
        c = decal();
        CHECK(c == 3u && last_fetch() == COPY_ALL, "viewport not flipped: the copies");
        set_viewport(DIM * 0.5f, -(DIM * 0.5f), DIM * 0.5f, DIM * 0.5f);
        c = decal();
        CHECK(c == 0u && last_fetch() == FETCH_ALL, "viewport back: the attachments again");

        unit(3u, TARGET_B, DIM, F_LINEAR);
        c = decal();
        if (strict == 1) CHECK(c == 3u && last_fetch() == COPY_ALL, "=1, LINEAR on one of the three units: the copies for all (%u copies, pipeline 0x%X)", c, last_fetch());
        else             CHECK(c == 0u && last_fetch() == FETCH_ALL, "=2, LINEAR on one of the three units: the attachments");
        unit(3u, TARGET_B, DIM, 0x02012000u);   /* mag linear, min nearest */
        c = decal();
        if (strict == 1) CHECK(c == 3u && last_fetch() == COPY_ALL, "=1, LINEAR magnification only: the copies");
        else             CHECK(c == 0u && last_fetch() == FETCH_ALL, "=2, LINEAR magnification only: the attachments");
        targets_units(F_NEAREST);
        c = decal();
        CHECK(c == 0u && last_fetch() == FETCH_ALL, "NEAREST back: the attachments again");

        /* One unit on another texture: not its own target; the other two still are. */
        unit(4u, 0x00120000u, 8u, F_NEAREST);
        c = decal();
        CHECK(c == 0u && (last_fetch() & 0xFFFFu) == 0xCu && (last_fetch() >> 16) == 0x10u,
              "unit 4 on a plain texture: sampled as a texture, units 2 and 3 from attachments (%u copies, pipeline 0x%X)", c, last_fetch());
        unit(4u, TARGET_C, DIM, F_NEAREST);

        /* A vertex program that is not of the shape: the same pixel program keeps its copies. */
        n = read_raw(argv[1], "B79AE267A5E6AF6.vp");   /* proves tc5, not tc3 */
        if (n >= 16) {
            m(0x1E9C, 0u);
            for (long i = 0; i + 4 <= n; i += 4) { u32 w; memcpy(&w, g_buf + i, 4); m(0x0B80u + (u32)(i & 12), w); }
            m(0x1EA0, 0u);
            c = decal(); c = decal();
            CHECK(c == 3u && last_fetch() == COPY_ALL, "paired with a vertex program that does not prove tc3: the copies, every draw (%u copies, pipeline 0x%X)", c, last_fetch());
        }
    }
    printf("\n%d passed, %d failed (%u pipelines, %u copies, %u draws)\n", g_pass, g_fail, p_pipes, p_copies, p_draws);
    rsx_draw_engine_shutdown();
    rsx_draw_engine_set_backend(NULL);
    free(vm_base);
    return g_fail ? 1 : 0;
}
