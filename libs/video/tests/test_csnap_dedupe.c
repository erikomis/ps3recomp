/* PS3RECOMP_ENG_CSNAP_DEDUPE: one colour feedback copy of a target per draw.
 *
 * A draw that samples the target it writes through two units asked the
 * backend for the copy twice. With the knob the second unit gets the first
 * copy. What has to hold, with and without it:
 *   - every copy a draw samples holds the target's pixels as they were just
 *     before that draw (the model below: each colour surface has a content
 *     version, bumped by every draw and clear into it; a copy remembers the
 *     version it was taken at; the draw checks the two are equal),
 *   - every draw reaches the backend with the same textures, samplers and
 *     unit mask (the digest; the stub keeps one standing copy per source, as
 *     the Vulkan backend's s_csnap does, so handles do not depend on how many
 *     copies were taken),
 *   - and with the knob there are fewer copies: exactly one per (draw, target)
 *     instead of one per (draw, unit).
 *
 * The knob is read once per process, so run it once per mode and compare:
 *
 *   clang -std=gnu17 -O2 -w -DTEST_NEED_MS_NOW -I include -I libs/video -o /tmp/t_csd \
 *     libs/video/tests/test_csnap_dedupe.c libs/video/rsx_draw_engine.c \
 *     libs/video/rsx_dispatch.c libs/video/rsx_vertex_compact.c \
 *     libs/video/rsx_texture_layout.c libs/video/rsx_vp_decompiler.c \
 *     libs/video/rsx_fp_decompiler.c libs/video/rsx_button_icons.c -lm
 *   /tmp/t_csd > a; PS3RECOMP_ENG_CSNAP_DEDUPE=1 /tmp/t_csd > b
 *   head -1 a | cmp - <(head -1 b)        (the digest line)
 *   exit status 0 both times (no stale copy sampled); line 2 has the counts.
 *
 * test_rsx_draw_engine.c supplies the guest memory, the stub backend and the
 * method helpers (its main is renamed away). */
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

static u64 d_h = 1469598103934665603ull;
static void d_mix(u64 v) { d_h = (d_h ^ v) * 1099511628211ull; }

/* The content model. Handles count up and are never reused. */
#define C_MAX 65536u
static u32 c_next;
static u8  c_kind[C_MAX];        /* 1 colour target, 2 its standing copy, 3 a view */
static u32 c_version[C_MAX];     /* colour target: bumped by each draw / clear into it */
static u32 c_copy_of[C_MAX];     /* copy: its source; view: the object viewed */
static u32 c_copy_ver[C_MAX];    /* copy: the source's version when last copied */
static u32 c_standing[C_MAX];    /* colour target: its standing copy */
static u64 c_copies, c_stale, c_sampled, c_draws_with_copy;
static u32 c_bound[RSX_BE_MAX_TEXTURES], c_bound_mask, c_target;

static u32 c_new(u8 kind) { if (c_next + 1u >= C_MAX) { printf("out of handles\n"); exit(2); } c_kind[++c_next] = kind; return c_next; }

static u32 c_texture_create(void* u, rsx_be_format f, u32 w, u32 h, u32 mips, u32 faces, u32 remap, u32 rsx_fmt)
{ (void)u; (void)f; (void)w; (void)h; (void)mips; (void)faces; (void)remap; (void)rsx_fmt; return c_new(0); }
static void c_texture_release(void* u, u32 h) { (void)u; (void)h; }
static u32 c_color_create(void* u, rsx_be_format f, u32 w, u32 h, const void* seed, u32 seed_row)
{ (void)u; (void)f; (void)w; (void)h; (void)seed; (void)seed_row; return c_new(1); }
static void c_color_release(void* u, u32 h) { (void)u; (void)h; }
static u32 c_depth_create(void* u, u32 w, u32 h) { (void)u; (void)w; (void)h; return c_new(0); }
static void c_depth_release(void* u, u32 h) { (void)u; (void)h; }
static u32 c_depth_snapshot(void* u, u32 d, u32 w, u32 h) { (void)u; (void)d; (void)w; (void)h; return c_new(0); }
static u32 c_pipeline_create(void* u, const char* vs, const char* ps, const rsx_be_render_state* rs,
                             const rsx_vertex_layout_plan* layout, u32 stride, rsx_be_format rt, u32 rt_count)
{ (void)u; (void)rs; (void)layout; (void)stride; (void)rt; (void)rt_count;
  if (!vs || !ps || !*vs || !*ps) return 0;
  return c_new(0); }

/* One standing copy per source, copied into again at each request. */
static u32 c_color_snapshot(void* u, u32 s)
{
    (void)u;
    if (!s || s >= C_MAX || c_kind[s] != 1) return 0;
    if (!c_standing[s]) { c_standing[s] = c_new(2); c_copy_of[c_standing[s]] = s; }
    c_copy_ver[c_standing[s]] = c_version[s];
    c_copies++;
    return c_standing[s];
}
/* A crossbar view: one per (object, remap, format), made on first use. */
static struct { u32 obj, remap, fmt, view; } c_views[4096];
static u32 c_nviews;
static u32 c_surface_view(void* u, u32 surface, u32 remap, u32 fmt)
{
    (void)u;
    for (u32 i = 0; i < c_nviews; i++)
        if (c_views[i].obj == surface && c_views[i].remap == remap && c_views[i].fmt == fmt) return c_views[i].view;
    if (c_nviews >= 4096u) return 0;
    const u32 v = c_new(3);
    c_copy_of[v] = surface;
    c_views[c_nviews].obj = surface; c_views[c_nviews].remap = remap; c_views[c_nviews].fmt = fmt;
    c_views[c_nviews++].view = v;
    return v;
}
static void c_bind_targets(void* u, const u32* s, u32 count, u32 d)
{
    c_target = count ? s[0] : 0;
    stub_bind_targets(u, s, count, d);
}
static void c_bind_textures(void* u, const u32* tex, const rsx_be_sampler_desc* smp, u32 mask)
{
    c_bound_mask = mask;
    memcpy(c_bound, tex, sizeof c_bound);
    d_mix(mask);
    for (u32 i = 0; i < RSX_BE_MAX_TEXTURES; i++) {
        d_mix(tex[i]);
        d_mix(smp[i].min_linear); d_mix(smp[i].mag_linear); d_mix(smp[i].wrap_s); d_mix(smp[i].wrap_t);
    }
    stub_bind_textures(u, tex, smp, mask);
}
/* The draw: every copy it samples must be the target's content of right now. */
static void c_draw(void* u, rsx_topology topology, const void* verts, u32 count, u32 stride,
                   const u32* indices, u32 index_count)
{
    int any = 0;
    for (u32 i = 0; i < RSX_BE_MAX_TEXTURES; i++) {
        if (!((c_bound_mask >> i) & 1u)) continue;
        u32 o = c_bound[i];
        if (o && o < C_MAX && c_kind[o] == 3) o = c_copy_of[o];
        if (!o || o >= C_MAX || c_kind[o] != 2) continue;
        any = 1; c_sampled++;
        if (c_copy_ver[o] != c_version[c_copy_of[o]]) c_stale++;
    }
    c_draws_with_copy += (u64)any;
    if (c_target && c_target < C_MAX) c_version[c_target]++;
    d_mix(c_target);
    stub_draw(u, topology, verts, count, stride, indices, index_count);
}
static void c_clear_color(void* u, u32 s, const float rgba[4])
{
    if (s && s < C_MAX) c_version[s]++;
    stub_clear_color(u, s, rgba);
}

static u64 t_rng = 0x9E3779B97F4A7C15ull;
static u32 t_rnd(void) { t_rng ^= t_rng << 13; t_rng ^= t_rng >> 7; t_rng ^= t_rng << 17; return (u32)(t_rng >> 16); }

static void t_unit(u32 u, u32 offset, u32 size_log2, u32 enable, u32 remap)
{
    const u32 base = M_TEX_UNIT + u * 0x20u;
    const u32 dim = 1u << size_log2;
    m(base + 0x00, offset);
    m(base + 0x04, 2u | (2u << 4) | ((0x85u | 0x20u) << 8) | (1u << 16));
    m(base + 0x08, 0x00030101u);
    m(base + 0x0C, enable ? 0x80000000u : 0u);
    m(base + 0x10, remap);
    m(base + 0x14, 0x02022000u);
    m(base + 0x18, (dim << 16) | dim);
    m(base + 0x1C, 0u);
}

int main(int argc, char** argv)
{
    const u32 frames = argc > 1 ? (u32)atoi(argv[1]) : 200u;
    vm_base = (u8*)calloc(1, GUEST_BYTES);
    if (!vm_base) { printf("no guest memory\n"); return 2; }
    ppu_vm_size = GUEST_BYTES;
    for (u32 i = 0; i < 3 * 4; i++) {
        u8* p = vm_base + VTX_OFFSET + i * 4;
        p[0] = 0x3F; p[1] = 0x80; p[2] = 0; p[3] = 0;
    }
    for (u32 i = 0; i < 0x00200000u; i++) vm_base[0x00100000u + i] = (u8)(i * 131u + (i >> 9));

    static rsx_draw_backend be;
    be = g_stub_backend;
    be.texture_create = c_texture_create;        be.texture_release = c_texture_release;
    be.color_target_create = c_color_create;     be.color_target_release = c_color_release;
    be.depth_target_create = c_depth_create;     be.depth_target_release = c_depth_release;
    be.depth_snapshot = c_depth_snapshot;        be.color_snapshot = c_color_snapshot;
    be.surface_view = c_surface_view;            be.pipeline_create = c_pipeline_create;
    be.bind_targets = c_bind_targets;            be.bind_textures = c_bind_textures;
    be.draw = c_draw;                            be.clear_color = c_clear_color;
    memset(&stub, 0, sizeof stub);
    rsx_draw_engine_set_backend(&be);
    if (rsx_draw_engine_init(1280, 720) != 0) { printf("engine init failed\n"); return 2; }
    m(M_CONTEXT_DMA_COLOR_A, DMA_MAIN);
    m(0x0198, DMA_MAIN);
    m(M_SURFACE_CLIP_H, 32u << 16);
    m(M_SURFACE_CLIP_V, 32u << 16);
    m(M_VTXFMT, 2u | (4u << 4) | (16u << 8));
    m(M_VTXBUF_OFFSET, 0x80000000u | VTX_OFFSET);

    /* Three colour targets, 32x32; three units that point at plain textures,
     * at the target being drawn (one, two or three of them, with the same or
     * another crossbar) or at one of the other targets. */
    static const u32 targets[3] = { 0x00400000u, 0x00410000u, 0x00420000u };
    static const u32 remaps[3] = { 0xAAE4u, 0xAA1Bu, 0xAAE4u };
    u32 cur = 0, draws = 0;
    m(M_COLOR_A_OFFSET, targets[0]); m(M_CLEAR_BUFFERS, 0xF0u);
    for (u32 f = 0; f < frames; f++) {
        for (u32 d = 0; d < 400u; d++) {
            const u32 k = t_rnd() % 100u;
            if (k < 45u) {                    /* a unit moves */
                const u32 u = t_rnd() % 3u, what = t_rnd() % 8u;
                if (what < 4u)      t_unit(u, targets[cur], 5u, 1u, remaps[t_rnd() % 3u]);          /* its own target */
                else if (what < 5u) t_unit(u, targets[(cur + 1u + (t_rnd() & 1u)) % 3u], 5u, 1u, 0xAAE4u); /* another target */
                else if (what < 7u) t_unit(u, 0x00100000u + (t_rnd() % 8u) * 0x10000u, 3u, 1u, 0xAAE4u);   /* a texture */
                else                t_unit(u, 0u, 3u, 0u, 0xAAE4u);                                  /* off */
            } else if (k < 55u) {             /* the target changes */
                cur = t_rnd() % 3u;
                m(M_COLOR_A_OFFSET, targets[cur]);
                if (t_rnd() & 1u) m(M_CLEAR_BUFFERS, 0xF0u);
            } else if (k < 58u) {             /* a clear between two feedback draws */
                m(M_CLEAR_BUFFERS, 0xF0u);
            }
            draw_triangle();
            draws++;
        }
        rsx_draw_engine_present();
    }
    printf("digest %016llx\n", (unsigned long long)d_h);
    printf("%u draws (%d reached the backend), %llu with a copy bound, %llu copy reads, %llu copies taken, %llu stale reads\n",
           draws, stub.n_draw, (unsigned long long)c_draws_with_copy, (unsigned long long)c_sampled,
           (unsigned long long)c_copies, (unsigned long long)c_stale);
    rsx_draw_engine_shutdown();
    rsx_draw_engine_set_backend(NULL);
    free(vm_base);
    if (!c_draws_with_copy) { printf("FAIL: no draw sampled a copy of its own target\n"); return 1; }
    if (c_stale) { printf("FAIL: a draw sampled a copy older than its target\n"); return 1; }
    return 0;
}
