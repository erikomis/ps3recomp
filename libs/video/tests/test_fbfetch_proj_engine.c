/* PS3RECOMP_ENG_FBFETCH_PROJ through the draw engine, with a real program
 * pair: when does a decal draw read its target as an attachment, and when
 * does it keep the copy?
 *
 * Needs RPCS3's raw shader cache of inFAMOUS 1 (NPUA80480): the decal pair
 * B181D7E90DE37B03.vp + 67A97ADBA1CC1C70.fp (fp ef5df409718ec88b: unit 0 is
 * the albedo target it draws into, read at tc2.xy / tc2.z; tc2 = (w * s, w)
 * with s = ndc.xy * c467.xy + c467.zw). The stub backend says it can fetch
 * (rsx_draw_backend.fbfetch = 2, as Vulkan), counts the copies it is asked
 * for and keeps the pixel program text of each pipeline.
 *
 *   clang -std=gnu17 -O2 -w -DTEST_NEED_MS_NOW -I include -I libs/video -o /tmp/t_fpe \
 *     libs/video/tests/test_fbfetch_proj_engine.c libs/video/rsx_draw_engine.c \
 *     libs/video/rsx_dispatch.c libs/video/rsx_vertex_compact.c \
 *     libs/video/rsx_texture_layout.c libs/video/rsx_vp_decompiler.c \
 *     libs/video/rsx_fp_decompiler.c libs/video/rsx_button_icons.c -lm
 *   R=.../cache/NPUA80480/<ppu-...>/shaders_cache/raw
 *   /tmp/t_fpe $R; PS3RECOMP_ENG_FBFETCH_PROJ=1 /tmp/t_fpe $R; PS3RECOMP_ENG_FBFETCH_PROJ=2 /tmp/t_fpe $R
 * The knob is read once per process: each run checks what its own setting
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
static struct { u32 handle; int fetch0; int samples0; } p_pipe[64];
static u32 p_bound_pipe;
static u32 p_color_snapshot(void* u, u32 s) { (void)u; (void)s; p_copies++; return ++p_next; }
static u32 p_surface_view(void* u, u32 s, u32 remap, u32 fmt) { (void)u; (void)remap; (void)fmt; return s; }
static u32 p_pipeline_create(void* u, const char* vs, const char* ps, const rsx_be_render_state* rs,
                             const rsx_vertex_layout_plan* layout, u32 stride, rsx_be_format rt, u32 rt_count)
{
    (void)u; (void)rs; (void)layout; (void)stride; (void)rt; (void)rt_count;
    if (!vs || !ps || !*vs || !*ps || p_pipes >= 64) return 0;
    p_pipe[p_pipes].handle = ++p_next;
    p_pipe[p_pipes].fetch0 = strstr(ps, "_rsx_fb0()") != NULL;
    p_pipe[p_pipes].samples0 = strstr(ps, "rsx_tex0.Sample") != NULL || strstr(ps, "rsx_tex[0].Sample") != NULL;
    return p_pipe[p_pipes++].handle;
}
static void p_bind_pipeline(void* u, u32 p) { (void)u; p_bound_pipe = p; }
static void p_draw(void* u, rsx_topology topology, const void* verts, u32 count, u32 stride,
                   const u32* indices, u32 index_count)
{ p_draws++; stub_draw(u, topology, verts, count, stride, indices, index_count); }
static int p_fbfetch(void* u) { (void)u; return 2; }

/* Did the pipeline of the last draw read unit 0 from the attachment? -1: no draw / unknown. */
static int last_fetch0(void)
{
    for (u32 i = 0; i < p_pipes; i++)
        if (p_pipe[i].handle == p_bound_pipe) return p_pipe[i].fetch0 && !p_pipe[i].samples0;
    return -1;
}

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
#define TARGET 0x00400000u

/* One decal draw; returns the copies it asked for. */
static u32 decal(void)
{
    const u32 c0 = p_copies, d0 = p_draws;
    draw_triangle();
    if (p_draws != d0 + 1u) return 99u;   /* dropped */
    return p_copies - c0;
}

int main(int argc, char** argv)
{
    if (argc < 2) { printf("SKIP: give RPCS3's shaders_cache/raw directory of NPUA80480\n"); return 77; }
    const char* e = getenv("PS3RECOMP_ENG_FBFETCH_PROJ");
    const int mode = e ? atoi(e) : 0;

    vm_base = (u8*)calloc(1, GUEST_BYTES);
    if (!vm_base) { printf("no guest memory\n"); return 2; }
    ppu_vm_size = GUEST_BYTES;
    for (u32 i = 0; i < 3 * 4; i++) { u8* p = vm_base + VTX_OFFSET + i * 4; p[0] = 0x3F; p[1] = 0x80; p[2] = 0; p[3] = 0; }

    static rsx_draw_backend be;
    be = g_stub_backend;
    be.color_snapshot = p_color_snapshot; be.surface_view = p_surface_view;
    be.pipeline_create = p_pipeline_create; be.bind_pipeline = p_bind_pipeline;
    be.draw = p_draw; be.fbfetch = p_fbfetch;
    memset(&stub, 0, sizeof stub);
    rsx_draw_engine_set_backend(&be);
    if (rsx_draw_engine_init(1280, 720) != 0) { printf("engine init failed\n"); return 2; }

    m(M_CONTEXT_DMA_COLOR_A, DMA_MAIN);
    m(0x0198, DMA_MAIN);
    m(M_SURFACE_CLIP_H, DIM << 16);
    m(M_SURFACE_CLIP_V, DIM << 16);
    m(M_COLOR_A_OFFSET, TARGET);
    m(M_VTXFMT, 2u | (4u << 4) | (16u << 8));
    m(M_VTXBUF_OFFSET, 0x80000000u | VTX_OFFSET);
    m(0x0A00, DIM << 16); m(0x0A04, DIM << 16);

    /* The vertex program into the transform program store, the pixel
     * program into guest memory. */
    long n = read_raw(argv[1], "B181D7E90DE37B03.vp");
    if (n < 16) { printf("SKIP: B181D7E90DE37B03.vp not in %s\n", argv[1]); return 77; }
    m(0x1E9C, 0u);
    for (long i = 0; i + 4 <= n; i += 4) { u32 w; memcpy(&w, g_buf + i, 4); m(0x0B80u + (u32)(i & 12), w); }
    m(0x1EA0, 0u);
    n = read_raw(argv[1], "67A97ADBA1CC1C70.fp");
    if (n < 16) { printf("SKIP: 67A97ADBA1CC1C70.fp not in %s\n", argv[1]); return 77; }
    const u32 fp_off = 0x00300000u;
    memcpy(vm_base + fp_off, g_buf, (size_t)n);
    m(0x08E4, fp_off | 2u);

    /* An identity-ish transform so the program has numbers; the checks do
     * not depend on them. */
    for (u32 r = 0; r < 4; r++) { set_const(256u + r, r == 0, r == 1, r == 2, r == 3); set_const(260u + r, r == 0, r == 1, r == 2, r == 3); }
    set_const(466u, 0, 0, 0, 0);
    set_const(467u, 0.5f, -0.5f, 0.5f, 0.5f);
    set_viewport(DIM * 0.5f, -(DIM * 0.5f), DIM * 0.5f, DIM * 0.5f);
    unit(0u, TARGET, DIM, F_NEAREST);                 /* the target itself */
    unit(1u, 0x00100000u, 8u, F_LINEAR);              /* the decal's own textures */
    unit(2u, 0x00110000u, 8u, F_LINEAR);

    printf("PS3RECOMP_ENG_FBFETCH_PROJ=%d\n", mode);
    u32 c = decal();
    CHECK(c == 1u && last_fetch0() == 0, "first draw of the pair: the copy (%u copies, fetch %d)", c, last_fetch0());
    c = decal();
    if (!mode) {
        CHECK(c == 1u && last_fetch0() == 0, "knob off: still the copy (%u copies)", c);
        for (int i = 0; i < 4; i++) c += decal();
        CHECK(c == 5u && p_pipes == 1u, "knob off: a copy per draw, one pipeline (%u copies, %u pipelines)", c, p_pipes);
    } else {
        CHECK(c == 0u && last_fetch0() == 1, "constant = viewport / size, NEAREST: the attachment, no copy (%u copies, fetch %d)", c, last_fetch0());
        c = decal() + decal();
        CHECK(c == 0u && p_pipes == 2u, "and so the next draws (%u copies, %u pipelines)", c, p_pipes);

        set_const(467u, 0.5f, -0.5f, 0.5f + 0.5f / DIM, 0.5f);
        c = decal();
        CHECK(c == 1u && last_fetch0() == 0, "constant off by half a texel in x: the copy (%u copies, fetch %d)", c, last_fetch0());
        set_const(467u, 0.5f, 0.5f, 0.5f, 0.5f);
        c = decal();
        CHECK(c == 1u && last_fetch0() == 0, "constant with y not flipped: the copy");
        set_const(467u, 0.5f, -0.5f, 0.5f, 0.5f + 0.01f / DIM);
        c = decal();
        CHECK(c == 1u && last_fetch0() == 0, "constant off by 1/100 texel in y: the copy");
        set_const(467u, 0.5f, -0.5f, 0.5f, 0.5f);
        c = decal();
        CHECK(c == 0u && last_fetch0() == 1, "constant back: the attachment again");

        set_viewport(DIM * 0.25f, -(DIM * 0.25f), DIM * 0.25f, DIM * 0.25f);
        c = decal();
        CHECK(c == 1u && last_fetch0() == 0, "viewport over a quarter of the target: the copy");
        set_viewport(DIM * 0.5f, DIM * 0.5f, DIM * 0.5f, DIM * 0.5f);
        c = decal();
        CHECK(c == 1u && last_fetch0() == 0, "viewport not flipped: the copy");
        set_viewport(DIM * 0.5f, -(DIM * 0.5f), DIM * 0.5f, DIM * 0.5f);
        c = decal();
        CHECK(c == 0u && last_fetch0() == 1, "viewport back: the attachment again");

        unit(0u, TARGET, DIM, F_LINEAR);
        c = decal();
        if (mode == 1) CHECK(c == 1u && last_fetch0() == 0, "=1, LINEAR on the target's unit: the copy");
        else           CHECK(c == 0u && last_fetch0() == 1, "=2, LINEAR on the target's unit: the attachment");
        unit(0u, TARGET, DIM, 0x02012000u);   /* mag linear, min nearest */
        c = decal();
        if (mode == 1) CHECK(c == 1u && last_fetch0() == 0, "=1, LINEAR magnification only: the copy");
        else           CHECK(c == 0u && last_fetch0() == 1, "=2, LINEAR magnification only: the attachment");
        unit(0u, TARGET, DIM, F_NEAREST);
        c = decal();
        CHECK(c == 0u && last_fetch0() == 1, "NEAREST back: the attachment again");

        /* The unit on another texture: not its own target, nothing to fetch or copy. */
        unit(0u, 0x00120000u, 8u, F_NEAREST);
        c = decal();
        CHECK(c == 0u && last_fetch0() == 0, "unit 0 on a plain texture: sampled as a texture (%u copies, fetch %d)", c, last_fetch0());
    }
    printf("\n%d passed, %d failed (%u pipelines, %u copies, %u draws)\n", g_pass, g_fail, p_pipes, p_copies, p_draws);
    rsx_draw_engine_shutdown();
    rsx_draw_engine_set_backend(NULL);
    free(vm_base);
    return g_fail ? 1 : 0;
}
