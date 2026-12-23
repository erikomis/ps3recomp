/*
 * ps3recomp - the draw engine's one-pass index path (PS3RECOMP_ENG_IDX_FAST)
 * across libgcm's 256-index DRAW_INDEX words and an enabled restart index
 * (ported from the Resistance 1 tree; this tree's general path concatenates
 * every DRAW_INDEX word of a BEGIN/END, so disjoint words go the one-pass way
 * here too and must still draw the same).
 *
 * libgcm splits one index run into DRAW_INDEX words of at most 256 indices,
 * and games often leave the primitive restart index enabled on lists that
 * never use it. The one-pass path takes both (a sentinel that occurs hands
 * the draw to the general path, which cuts there). This test draws a
 * scripted mix -- several batches, u16 and u32, restart enabled and used or
 * unused (also a 16-bit list with a restart value above 0xFFFF, and a
 * sentinel in the NEON body and in the scalar tail), contiguous and disjoint
 * batches, lists and strips, sparse and identity lists, short lists -- once
 * with PS3RECOMP_ENG_IDX_FAST=0 and once with it on, in two child processes
 * (the knob is read once), and checks that every draw the backend sees is
 * the same: the same vertices behind every index, the same draw calls. It
 * also checks that the one-pass path took draws when on and none when off.
 *
 * cc -std=gnu17 -O2 -I include -I libs/video -o /tmp/test_idx_fast
 *   libs/video/tests/test_idx_fast.c
 *   libs/video/rsx_draw_engine.c libs/video/rsx_dispatch.c
 *   libs/video/rsx_vertex_compact.c libs/video/rsx_texture_layout.c
 *   libs/video/rsx_vp_decompiler.c libs/video/rsx_fp_decompiler.c
 */
#include "rsx_draw_engine.h"
#include "rsx_primitives.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures;

#define CHECK(cond, ...)                                                      \
    do {                                                                      \
        if (cond) {                                                           \
            printf("[PASS] " __VA_ARGS__); printf("\n");                      \
        } else {                                                              \
            printf("[FAIL] " __VA_ARGS__);                                    \
            printf("   (%s:%d)\n", __FILE__, __LINE__);                       \
            g_failures++;                                                     \
        }                                                                     \
    } while (0)

/* ---- guest memory: main at the bottom, local above ----------------------- */

#define GUEST_BYTES     (16u << 20)
#define GUEST_LOCAL_EA  (8u << 20)

u8* vm_base;
u32 ppu_vm_size;

u32 cellGcmResolveLocated(int local, u32 offset)
{
    return local ? GUEST_LOCAL_EA + offset : offset;
}

u32 cellGcmResolveIO(u32 offset)
{
    return offset < GUEST_LOCAL_EA ? offset : 0;
}

void cellGcm_replay_display_buffers_to_engine(void) {}

/* What the engine reaches outside libs/video in this tree. */
unsigned long long ps3_ms_now(void) { return 0; }
uint32_t rsx_button_icons_frame(void) { return 0; }
int rsx_button_icons_upload(uint32_t fmt, uint32_t w, uint32_t h, uint32_t levels, uint8_t* px, uint32_t row)
{ (void)fmt; (void)w; (void)h; (void)levels; (void)px; (void)row; return 0; }

/* ---- the stub backend ---------------------------------------------------- */

#define STUB_MAX_OBJECTS 4096
#define STUB_MAX_VBUFS   256

static struct {
    u32 next_handle;
    int n_draw, n_draw_vbuf, n_draw_vbuf_ib, n_bad;
    int n_vbuf_create, n_vbuf_release;
    /* the last draw of any kind */
    u32 last_vbuf, last_ibuf;   /* 0: vertices staged / indices handed over */
    u32 last_vertices, last_indices;
    u32 indices[24];            /* its first indices, wherever they came from */
    u64 digest;                 /* x of the vertex every index names, chained */
    /* every buffer made, by handle */
    u8* vbuf_data[STUB_MAX_VBUFS];
    u32 vbuf_bytes[STUB_MAX_VBUFS];
    u8  vbuf_alive[STUB_MAX_VBUFS];
} stub;

static u32 stub_handle(void)
{
    return stub.next_handle + 1 < STUB_MAX_OBJECTS ? ++stub.next_handle : 0;
}

static int stub_init(void* u, u32 w, u32 h) { (void)u; (void)w; (void)h; return 0; }
static void stub_shutdown(void* u) { (void)u; }
static void stub_submit(void* u, u32 r) { (void)u; (void)r; }
static u32 stub_texture_create(void* u, rsx_be_format f, u32 w, u32 h, u32 mips,
                               u32 faces, u32 remap, u32 rsx_fmt)
{ (void)u; (void)f; (void)w; (void)h; (void)mips; (void)faces; (void)remap; (void)rsx_fmt; return stub_handle(); }
static void stub_texture_upload(void* u, u32 t, u32 face, u32 mip, u32 w, u32 h,
                                const void* src, u32 row, u32 rows)
{ (void)u; (void)t; (void)face; (void)mip; (void)w; (void)h; (void)src; (void)row; (void)rows; }
static void stub_release(void* u, u32 h) { (void)u; (void)h; }
static u32 stub_color_create(void* u, rsx_be_format f, u32 w, u32 h,
                             const void* seed, u32 seed_row)
{ (void)u; (void)f; (void)w; (void)h; (void)seed; (void)seed_row; return stub_handle(); }
static u32 stub_surface_view(void* u, u32 s, u32 remap, u32 fmt)
{ (void)u; (void)remap; (void)fmt; return s; }
static u32 stub_depth_create(void* u, u32 w, u32 h) { (void)u; (void)w; (void)h; return stub_handle(); }
static u32 stub_depth_snapshot(void* u, u32 d, u32 w, u32 h)
{ (void)u; (void)d; (void)w; (void)h; return stub_handle(); }
static u32 stub_pipeline_create(void* u, const char* vs, const char* ps,
                                const rsx_be_render_state* rs,
                                const rsx_vertex_layout_plan* layout,
                                u32 stride, rsx_be_format rt, u32 rt_count)
{
    (void)u; (void)rs; (void)layout; (void)stride; (void)rt; (void)rt_count;
    if (!(vs && ps && *vs && *ps)) return 0;
    return stub_handle();
}
static void stub_pipeline_release(void* u, u32 p) { (void)u; (void)p; }
static void stub_bind_targets(void* u, const u32* s, u32 n, u32 d) { (void)u; (void)s; (void)n; (void)d; }
static void stub_bind_pipeline(void* u, u32 p) { (void)u; (void)p; }
static void stub_bind_cb(void* u, const void* d, u32 n) { (void)u; (void)d; (void)n; }
static void stub_bind_textures(void* u, const u32* t, const rsx_be_sampler_desc* s, u32 m)
{ (void)u; (void)t; (void)s; (void)m; }
static void stub_viewport(void* u, float x, float y, float w, float h)
{ (void)u; (void)x; (void)y; (void)w; (void)h; }
static void stub_scissor(void* u, u32 x, u32 y, u32 w, u32 h)
{ (void)u; (void)x; (void)y; (void)w; (void)h; }
static void stub_stencil_ref(void* u, u32 r) { (void)u; (void)r; }
static void stub_clear_color(void* u, u32 s, const float rgba[4]) { (void)u; (void)s; (void)rgba; }
static void stub_clear_ds(void* u, u32 d, u32 f, float z, u8 s)
{ (void)u; (void)d; (void)f; (void)z; (void)s; }
static void stub_present(void* u, u32 s) { (void)u; (void)s; }
static void stub_readback(void* u, u32 s, u32 x, u32 y, u32 w, u32 h, void* out, u32 pitch)
{ (void)u; (void)s; (void)x; (void)y; (void)w; (void)h; (void)out; (void)pitch; }

/* What the backend would draw: every index resolved to its vertex's x. */
static void note_draw(u32 vbuf, u32 ibuf, const u8* verts, u32 count, u32 stride,
                      const u32* indices, u32 index_count)
{
    stub.last_vbuf = vbuf;
    stub.last_ibuf = ibuf;
    stub.last_vertices = count;
    stub.last_indices = indices ? index_count : 0;
    memset(stub.indices, 0, sizeof stub.indices);
    if (indices)
        memcpy(stub.indices, indices, (index_count < 24 ? index_count : 24) * sizeof(u32));
    u64 d = 1469598103934665603ull ^ count;
    const u32 n = indices ? index_count : count;
    for (u32 k = 0; k < n; k++) {
        const u32 v = indices ? indices[k] : k;
        u32 x = 0xDEADBEEFu;                       /* out of range: still a value */
        if (verts && v < count && stride >= 4) memcpy(&x, verts + (u64)v * stride, 4);
        d = (d ^ x) * 1099511628211ull;
    }
    stub.digest = stub.digest * 31u + d;
}

static int vbuf_ok(u32 h, u64 bytes)
{
    return h && h < STUB_MAX_VBUFS && stub.vbuf_alive[h] && bytes <= stub.vbuf_bytes[h];
}

static void stub_draw(void* u, rsx_topology t, const void* verts, u32 count,
                      u32 stride, const u32* indices, u32 index_count)
{
    (void)u; (void)t;
    stub.n_draw++;
    note_draw(0, 0, (const u8*)verts, count, stride, indices, index_count);
}

static u32 stub_vbuf_create(void* u, const void* data, u32 bytes)
{
    (void)u;
    for (u32 h = 1; h < STUB_MAX_VBUFS; h++) {
        if (stub.vbuf_alive[h]) continue;
        free(stub.vbuf_data[h]);
        stub.vbuf_data[h] = (u8*)malloc(bytes);
        if (!stub.vbuf_data[h]) return 0;
        memcpy(stub.vbuf_data[h], data, bytes);
        stub.vbuf_bytes[h] = bytes;
        stub.vbuf_alive[h] = 1;
        stub.n_vbuf_create++;
        return h;
    }
    return 0;
}

static void stub_vbuf_release(void* u, u32 h)
{
    (void)u;
    if (h && h < STUB_MAX_VBUFS && stub.vbuf_alive[h]) {
        stub.vbuf_alive[h] = 0;
        stub.n_vbuf_release++;
    }
}

static void stub_draw_vbuf(void* u, rsx_topology t, u32 vbuf, u32 count,
                           u32 stride, const u32* indices, u32 index_count)
{
    (void)u; (void)t;
    stub.n_draw_vbuf++;
    if (!vbuf_ok(vbuf, (u64)count * stride)) { stub.n_bad++; return; }
    note_draw(vbuf, 0, stub.vbuf_data[vbuf], count, stride, indices, index_count);
}

static void stub_draw_vbuf_ib(void* u, rsx_topology t, u32 vbuf, u32 count,
                              u32 stride, u32 ibuf, u32 index_count)
{
    (void)u; (void)t;
    stub.n_draw_vbuf_ib++;
    if (!vbuf_ok(vbuf, (u64)count * stride) || !index_count ||
        !vbuf_ok(ibuf, (u64)index_count * 4u)) { stub.n_bad++; return; }
    note_draw(vbuf, ibuf, stub.vbuf_data[vbuf], count, stride,
              (const u32*)stub.vbuf_data[ibuf], index_count);
}

static const rsx_draw_backend g_backend = {
    .init = stub_init,
    .shutdown = stub_shutdown,
    .submit_and_wait = stub_submit,
    .texture_create = stub_texture_create,
    .texture_upload = stub_texture_upload,
    .texture_release = stub_release,
    .color_target_create = stub_color_create,
    .color_target_release = stub_release,
    .surface_view = stub_surface_view,
    .depth_target_create = stub_depth_create,
    .depth_target_release = stub_release,
    .depth_snapshot = stub_depth_snapshot,
    .pipeline_create = stub_pipeline_create,
    .pipeline_release = stub_pipeline_release,
    .bind_targets = stub_bind_targets,
    .bind_pipeline = stub_bind_pipeline,
    .bind_vs_constants = stub_bind_cb,
    .bind_ps_constants = stub_bind_cb,
    .bind_textures = stub_bind_textures,
    .bind_vertex_textures = stub_bind_textures,
    .set_viewport = stub_viewport,
    .set_scissor = stub_scissor,
    .set_stencil_ref = stub_stencil_ref,
    .draw = stub_draw,
    .clear_color = stub_clear_color,
    .clear_depth_stencil = stub_clear_ds,
    .present = stub_present,
    .readback = stub_readback,
    .vbuf_create = stub_vbuf_create,
    .vbuf_release = stub_vbuf_release,
    .draw_vbuf = stub_draw_vbuf,
    .draw_vbuf_ib = stub_draw_vbuf_ib,
};

/* ---- driving the engine -------------------------------------------------- */

#define M_CONTEXT_DMA_COLOR_A 0x0194
#define M_SURFACE_CLIP_H      0x0200
#define M_SURFACE_CLIP_V      0x0204
#define M_COLOR_A_OFFSET      0x0210
#define M_VTXBUF_OFFSET       0x1680
#define M_VTXFMT              0x1740
#define M_BEGIN_END           0x1808
#define M_IDXBUF_OFFSET       0x181C
#define M_IDXBUF_FORMAT       0x1820
#define M_DRAW_INDEX          0x1824
#define M_RESTART_EN          0x1DAC
#define M_RESTART             0x1DB0
#define DMA_LOCAL             0xFEED0000u

#define VTX_OFFSET  0x00010000u        /* main memory */
#define IDX_OFFSET  0x00030000u

static void m(u32 method, u32 arg) { rsx_draw_engine_method(method, arg); }

/* An incrementing packet: word by word, or (--child's third argument) in one
 * rsx_draw_engine_methods_be call, as the FIFO walker's GCM_FAST_BURST sends
 * it. Either way the engine must end up the same. */
static int g_burst;
static void mp(u32 method, const u32* args, u32 n)
{
    if (!g_burst) { for (u32 i = 0; i < n; i++) m(method + i * 4u, args[i]); return; }
    u8 be[16 * 4];
    for (u32 i = 0; i < n && i < 16; i++) {
        be[i * 4] = (u8)(args[i] >> 24); be[i * 4 + 1] = (u8)(args[i] >> 16);
        be[i * 4 + 2] = (u8)(args[i] >> 8); be[i * 4 + 3] = (u8)args[i];
    }
    rsx_draw_engine_methods_be(method, be, n);
}

static void put_be32(u32 ea, u32 v)
{
    vm_base[ea] = (u8)(v >> 24); vm_base[ea + 1] = (u8)(v >> 16);
    vm_base[ea + 2] = (u8)(v >> 8); vm_base[ea + 3] = (u8)v;
}

static void put_be_float(u32 ea, float f)
{
    u32 v; memcpy(&v, &f, sizeof v); put_be32(ea, v);
}

/* Vertex i: (x0 + i, i, 0, 1), float32 x4, stride 16, at VTX_OFFSET. */
static void write_vertices(u32 n, float x0)
{
    for (u32 i = 0; i < n; i++) {
        const u32 ea = VTX_OFFSET + i * 16u;
        put_be_float(ea, x0 + (float)i);
        put_be_float(ea + 4, (float)i);
        put_be_float(ea + 8, 0.0f);
        put_be_float(ea + 12, 1.0f);
    }
}

static void engine_up(const rsx_draw_backend* be)
{
    for (u32 h = 1; h < STUB_MAX_VBUFS; h++) free(stub.vbuf_data[h]);
    memset(&stub, 0, sizeof stub);
    rsx_draw_engine_set_backend(be);
    if (rsx_draw_engine_init(1280, 720) != 0) {
        printf("[FAIL] engine init\n");
        exit(1);
    }
    m(M_CONTEXT_DMA_COLOR_A, DMA_LOCAL);
    m(M_SURFACE_CLIP_H, 256u << 16);
    m(M_SURFACE_CLIP_V, 256u << 16);
    m(M_COLOR_A_OFFSET, 0x40000u);
    m(M_VTXFMT, 2u | (4u << 4) | (16u << 8));       /* float32 x4, stride 16 */
    m(M_VTXBUF_OFFSET, 0x80000000u | VTX_OFFSET);   /* bit 31: main */
}

static void engine_down(void)
{
    rsx_draw_engine_shutdown();
    rsx_draw_engine_set_backend(NULL);
}

static void write_indices(u32 at, const u16* idx, u32 count)
{
    for (u32 i = 0; i < count; i++) {
        vm_base[at + i * 2u] = (u8)(idx[i] >> 8);
        vm_base[at + i * 2u + 1u] = (u8)idx[i];
    }
}

/* u16 indices already in main memory at `at`, one batch. */
static void draw_at(u32 prim, u32 at, u32 count)
{
    m(M_IDXBUF_OFFSET, at);
    m(M_IDXBUF_FORMAT, 1u | (1u << 4));   /* main, u16 */
    m(M_BEGIN_END, prim);
    m(M_DRAW_INDEX, 0u | ((count - 1u) << 24));
    m(M_BEGIN_END, 0u);
}

static void draw_indexed(const u16* idx, u32 count)
{
    write_indices(IDX_OFFSET, idx, count);
    draw_at(RSX_PRIMITIVE_TRIANGLES, IDX_OFFSET, count);
}

/* ---- the scripted run ---------------------------------------------------- */

#define FMT_U16 (1u | (1u << 4))   /* main, u16 */
#define FMT_U32 (1u | (0u << 4))   /* main, u32 */

static u32 g_rng = 1u;
static u32 rnd(u32 n) { g_rng = g_rng * 1103515245u + 12345u; return (g_rng >> 8) % n; }

static void put_index(u32 fmt, u32 i, u32 v)
{
    if (fmt == FMT_U16) {
        vm_base[IDX_OFFSET + i * 2u] = (u8)(v >> 8);
        vm_base[IDX_OFFSET + i * 2u + 1u] = (u8)v;
    } else {
        put_be32(IDX_OFFSET + i * 4u, v);
    }
}

/* count indices over [lo, lo + window), every vertex of the window used once
 * before the rest are random (so the range covers them: span <= count). */
static void ranged(u32 fmt, u32 count, u32 lo, u32 window)
{
    for (u32 i = 0; i < count; i++)
        put_index(fmt, i, lo + (i < window ? i : rnd(window)));
    for (u32 i = count - 1; i > 0; i--) {   /* shuffle, still big-endian */
        const u32 j = rnd(i + 1), esz = fmt == FMT_U16 ? 2u : 4u;
        u8 t[4];
        memcpy(t, vm_base + IDX_OFFSET + i * esz, esz);
        memmove(vm_base + IDX_OFFSET + i * esz, vm_base + IDX_OFFSET + j * esz, esz);
        memcpy(vm_base + IDX_OFFSET + j * esz, t, esz);
    }
}

/* One BEGIN/END of DRAW_INDEX words: (first, count) pairs, each <= 256. */
static void draw_words(u32 prim, u32 fmt, const u32* firsts, const u32* counts, u32 n)
{
    { const u32 ia[2] = { IDX_OFFSET, fmt }; mp(M_IDXBUF_OFFSET, ia, 2); }
    m(M_BEGIN_END, prim);
    for (u32 k = 0; k < n; k++)
        m(M_DRAW_INDEX, firsts[k] | ((counts[k] - 1u) << 24));
    m(M_BEGIN_END, 0u);
}

/* As libgcm sends a run of `count` from `first`: words of 256. */
static void draw_run(u32 prim, u32 fmt, u32 first, u32 count)
{
    u32 f[64], c[64], n = 0;
    while (count && n < 64) {
        const u32 k = count < 256u ? count : 256u;
        f[n] = first; c[n] = k; n++;
        first += k; count -= k;
    }
    draw_words(prim, fmt, f, c, n);
}

static void restart(int on, u32 val)
{
    const u32 r[2] = { on ? 1u : 0u, val };
    mp(M_RESTART_EN, r, 2);
}

static void scripted_frame(int f)
{
    /* 1. a triangle list of 600 in three words, restart on and unused */
    restart(1, 0xFFFFu);
    ranged(FMT_U16, 600, 10u + (u32)f, 300);
    draw_run(RSX_PRIMITIVE_TRIANGLES, FMT_U16, 0, 600);
    /* 2. the same with the sentinel present: cut there */
    put_index(FMT_U16, 299, 0xFFFFu);
    draw_run(RSX_PRIMITIVE_TRIANGLES, FMT_U16, 0, 600);
    /* 3. u32 in two words, restart on (all ones) and unused */
    restart(1, 0xFFFFFFFFu);
    ranged(FMT_U32, 450, 100, 200);
    draw_run(RSX_PRIMITIVE_TRIANGLES, FMT_U32, 0, 450);
    /* 4. ... and used */
    put_index(FMT_U32, 3, 0xFFFFFFFFu);
    draw_run(RSX_PRIMITIVE_TRIANGLES, FMT_U32, 0, 450);
    /* 5. a u16 sentinel other than all ones, unused, then used */
    restart(1, 0x0700u);
    ranged(FMT_U16, 300, 0, 120);
    draw_run(RSX_PRIMITIVE_TRIANGLES, FMT_U16, 0, 300);
    put_index(FMT_U16, 150, 0x0700u);
    draw_run(RSX_PRIMITIVE_TRIANGLES, FMT_U16, 0, 300);
    /* 5b. a sentinel inside the range the list uses: without the cut it
     * would be fetched as a vertex and the range would still hold */
    restart(1, 0x0040u);
    ranged(FMT_U16, 300, 0, 120);
    draw_run(RSX_PRIMITIVE_TRIANGLES, FMT_U16, 0, 300);
    restart(1, 0x00000041u);
    ranged(FMT_U32, 300, 0, 120);
    draw_run(RSX_PRIMITIVE_TRIANGLES, FMT_U32, 0, 300);
    /* 6. restart off, several words, starting past 0 */
    restart(0, 0xFFFFu);
    ranged(FMT_U16, 900, 50, 400);
    draw_run(RSX_PRIMITIVE_TRIANGLES, FMT_U16, 30, 600);
    /* 7. disjoint words: not one run */
    {
        static const u32 fs[3] = { 0, 300, 256 }, cs[3] = { 99, 120, 30 };
        draw_words(RSX_PRIMITIVE_TRIANGLES, FMT_U16, fs, cs, 3);
    }
    /* 7b. disjoint words over dense indices, so that reading the words as
     * one run would also pass the range test (and draw other triangles) */
    for (u32 i = 0; i < 700; i++) put_index(FMT_U16, i, (i * 7u) % 50u);
    {
        static const u32 fs[2] = { 0, 300 }, cs[2] = { 150, 120 };
        draw_words(RSX_PRIMITIVE_TRIANGLES, FMT_U16, fs, cs, 2);
        draw_words(RSX_PRIMITIVE_TRIANGLE_STRIP, FMT_U16, fs, cs, 2);
    }
    /* 8. a strip in two contiguous words, restart on and unused; then disjoint */
    restart(1, 0xFFFFu);
    ranged(FMT_U16, 400, 200, 400);
    draw_run(RSX_PRIMITIVE_TRIANGLE_STRIP, FMT_U16, 0, 400);
    {
        static const u32 fs[2] = { 0, 260 }, cs[2] = { 200, 100 };
        draw_words(RSX_PRIMITIVE_TRIANGLE_STRIP, FMT_U16, fs, cs, 2);
    }
    /* 9. sparse (range wider than the references), several words */
    for (u32 i = 0; i < 520; i++) put_index(FMT_U16, i, rnd(1000));
    draw_run(RSX_PRIMITIVE_TRIANGLES, FMT_U16, 0, 519);
    /* 10. identity over several words: a plain non-indexed draw */
    for (u32 i = 0; i < 768; i++) put_index(FMT_U16, i, 40u + i);
    draw_run(RSX_PRIMITIVE_TRIANGLES, FMT_U16, 0, 768);
    /* 11. one word, as before; and a two-index draw */
    restart(0, 0);
    ranged(FMT_U16, 96, 7, 40);
    draw_run(RSX_PRIMITIVE_TRIANGLES, FMT_U16, 0, 96);
    draw_run(RSX_PRIMITIVE_LINES, FMT_U16, 0, 2);
    /* 12. vertices that change under a repeated list (the caches) */
    if (f & 1) write_vertices(1100, (float)f * 0.5f);
    ranged(FMT_U16, 600, 0, 300);
    draw_run(RSX_PRIMITIVE_TRIANGLES, FMT_U16, 0, 600);
    draw_run(RSX_PRIMITIVE_TRIANGLES, FMT_U16, 0, 600);
    /* 12b. packets the burst entry must take word by word: one that runs
     * past the last NV4097 method (the engine masks each word, so its tail
     * lands at 0x0000 and 0x0004), and one that carries the index array
     * registers through BEGIN_END's neighbours */
    {
        const u32 w[4] = { 1u, 2u, 3u, 4u };
        mp(0x1FF8, w, 4);
        const u32 v[5] = { IDX_OFFSET, FMT_U16, 0u, 0u, 0u };   /* 0x181C..0x182C */
        mp(M_IDXBUF_OFFSET, v, 5);
    }
    draw_run(RSX_PRIMITIVE_TRIANGLES, FMT_U16, 0, 600);
    /* ... and one with subchannel bits in its method (the engine strips
     * them): the index array moved by 8 bytes, then a draw that relies on it */
    {
        const u32 v[2] = { IDX_OFFSET + 8u, FMT_U16 };
        mp(0x4000u | M_IDXBUF_OFFSET, v, 2);
        m(M_BEGIN_END, RSX_PRIMITIVE_TRIANGLES);
        m(M_DRAW_INDEX, 0u | ((256u - 1u) << 24));
        m(M_DRAW_INDEX, 256u | ((200u - 1u) << 24));
        m(M_BEGIN_END, 0u);
    }
    /* 13. a 16-bit list with restart enabled and a value no u16 can hold;
     * its low half (0x0005) is in the list and must not cut */
    restart(1, 0x00010005u);
    ranged(FMT_U16, 333, 0, 150);
    draw_run(RSX_PRIMITIVE_TRIANGLES, FMT_U16, 0, 333);
    /* 14. the sentinel as the last index (the scalar tail), then as the
     * first, in lists whose length is not a multiple of the vector width;
     * the same for u32 */
    restart(1, 0xFFFFu);
    ranged(FMT_U16, 301, 0, 100);
    put_index(FMT_U16, 300, 0xFFFFu);
    draw_run(RSX_PRIMITIVE_TRIANGLES, FMT_U16, 0, 301);
    ranged(FMT_U16, 301, 0, 100);
    put_index(FMT_U16, 0, 0xFFFFu);
    draw_run(RSX_PRIMITIVE_TRIANGLES, FMT_U16, 0, 301);
    restart(1, 0xFFFFFFFFu);
    ranged(FMT_U32, 203, 5, 90);
    put_index(FMT_U32, 202, 0xFFFFFFFFu);
    draw_run(RSX_PRIMITIVE_TRIANGLES, FMT_U32, 0, 203);
    /* 14b. a sentinel inside the list's vertex range that occurs only in
     * the scalar tail (so the range test alone would let the draw through) */
    restart(1, 0x0030u);
    for (u32 i = 0; i < 301; i++) { const u32 v = i % 60u; put_index(FMT_U16, i, v == 0x30u ? 0x2Fu : v); }
    put_index(FMT_U16, 300, 0x0030u);
    draw_run(RSX_PRIMITIVE_TRIANGLES, FMT_U16, 0, 301);
    for (u32 i = 0; i < 203; i++) { const u32 v = i % 60u; put_index(FMT_U32, i, v == 0x30u ? 0x2Fu : v); }
    put_index(FMT_U32, 202, 0x0030u);
    draw_run(RSX_PRIMITIVE_TRIANGLES, FMT_U32, 0, 203);
    /* 15. the lowest and the highest vertex only in the scalar tail, and
     * only in the second word; a base index */
    restart(0, 0);
    for (u32 i = 0; i < 262; i++) put_index(FMT_U16, i, 20u + (i % 60u));
    put_index(FMT_U16, 261, 3u);
    put_index(FMT_U16, 260, 190u);
    draw_run(RSX_PRIMITIVE_TRIANGLES, FMT_U16, 0, 262);
    for (u32 i = 0; i < 205; i++) put_index(FMT_U32, i, 30u + (i % 70u));
    put_index(FMT_U32, 203, 2u);
    put_index(FMT_U32, 204, 180u);
    m(0x173C, 5u + (u32)(f & 3));            /* VERTEX_DATA_BASE_INDEX */
    draw_run(RSX_PRIMITIVE_TRIANGLES, FMT_U32, 0, 205);
    m(0x173C, 0u);
    /* 16. short lists: 2, 3 and 7 indices; one word with no index run of
     * its own beside a full one (a count of 1) */
    ranged(FMT_U16, 7, 9, 4);
    draw_run(RSX_PRIMITIVE_TRIANGLES, FMT_U16, 0, 3);
    draw_run(RSX_PRIMITIVE_TRIANGLES, FMT_U16, 0, 7);
    draw_run(RSX_PRIMITIVE_TRIANGLE_STRIP, FMT_U16, 2, 2);
    {
        static const u32 fs[3] = { 6, 0, 3 }, cs[3] = { 1, 3, 3 };
        draw_words(RSX_PRIMITIVE_TRIANGLES, FMT_U16, fs, cs, 3);
    }
}

static int child(int with_ib, int burst)
{
    g_burst = burst;
    rsx_draw_backend be = g_backend;
    if (!with_ib) be.draw_vbuf_ib = NULL;
    engine_up(&be);
    write_vertices(1100, 0.0f);
    u64 per_frame = 0;
    for (int f = 0; f < 12; f++) {
        g_rng = 0x9E3779B9u ^ (u32)f;
        scripted_frame(f);
        rsx_draw_engine_present();
        per_frame = per_frame * 1000003u + stub.digest;
    }
    printf("RESULT %016llx %016llx draws %d %d %d bad %d\n",
           (unsigned long long)stub.digest, (unsigned long long)per_frame,
           stub.n_draw, stub.n_draw_vbuf, stub.n_draw_vbuf_ib, stub.n_bad);
    unsigned long long taken = 0, back = 0;
    rsx_draw_engine_idx_fast_stats(&taken, &back);
    printf("ONEPASS %llu %llu\n", taken, back);
    unsigned long long chk = 0, bad = 0, missed = 0;
    rsx_draw_engine_idx_fast_verify_stats(&chk, &bad, &missed);
    printf("VERIFY %llu %llu %llu\n", chk, bad, missed);
    engine_down();
    return 0;
}

static unsigned long long g_taken, g_back;   /* the last child's one-pass counts */
static unsigned long long g_chk, g_bad, g_missed;   /* ... and its verify counts (PS3RECOMP_ENG_IDX_FAST=2) */
static int run_child(const char* self, const char* fast, int with_ib, int burst, char* out, size_t cap)
{
    char cmd[4096];
    snprintf(cmd, sizeof cmd, "PS3RECOMP_ENG_IDX_FAST=%s '%s' --child %d %d", fast, self, with_ib, burst);
    FILE* p = popen(cmd, "r");
    if (!p) return 0;
    out[0] = 0;
    char line[512];
    g_taken = g_back = 0; g_chk = g_bad = g_missed = 0;
    while (fgets(line, sizeof line, p)) {
        if (!strncmp(line, "RESULT ", 7)) snprintf(out, cap, "%s", line + 7);
        if (!strncmp(line, "ONEPASS ", 8)) sscanf(line + 8, "%llu %llu", &g_taken, &g_back);
        if (!strncmp(line, "VERIFY ", 7)) sscanf(line + 7, "%llu %llu %llu", &g_chk, &g_bad, &g_missed);
    }
    return pclose(p) == 0 && out[0];
}

int main(int argc, char** argv)
{
    vm_base = (u8*)calloc(1, GUEST_BYTES);
    if (!vm_base) return 2;
    ppu_vm_size = GUEST_BYTES;
    if (argc == 4 && !strcmp(argv[1], "--child")) return child(atoi(argv[2]), atoi(argv[3]));

    for (int ib = 0; ib < 2; ib++) {
        char off[512], on[512];
        char boff[512], bon[512];
        const int a = run_child(argv[0], "0", ib, 0, off, sizeof off);
        const unsigned long long off_taken = g_taken, off_back = g_back;
        const int b = run_child(argv[0], "1", ib, 0, on, sizeof on);
        const unsigned long long on_taken = g_taken, on_back = g_back;
        /* the same two runs with the state packets sent as bursts */
        const int c = run_child(argv[0], "0", ib, 1, boff, sizeof boff);
        const int d = run_child(argv[0], "1", ib, 1, bon, sizeof bon);
        CHECK(c && d && !strcmp(off, boff) && !strcmp(on, bon),
              "%s: the same draws with the packets sent through rsx_draw_engine_methods_be",
              ib ? "with draw_vbuf_ib" : "plain backend");
        CHECK(a && b, "%s: both runs finished", ib ? "with draw_vbuf_ib" : "plain backend");
        if (!(a && b)) continue;
        off[strcspn(off, "\n")] = 0; on[strcspn(on, "\n")] = 0;
        CHECK(!strcmp(off, on), "%s: the same draws with the one-pass path off and on\n"
              "       off: %s\n       on:  %s", ib ? "with draw_vbuf_ib" : "plain backend", off, on);
        CHECK(off_taken == 0 && off_back == 0, "%s: off, the one-pass path is never entered",
              ib ? "with draw_vbuf_ib" : "plain backend");
        CHECK(on_taken >= 100 && on_back >= 50,
              "%s: on, it took %llu draws and handed %llu to the general path",
              ib ? "with draw_vbuf_ib" : "plain backend", on_taken, on_back);
        /* the engine's own verify mode: every taken draw both ways */
        char ver[512];
        const int v = run_child(argv[0], "2", ib, 0, ver, sizeof ver);
        if (v) ver[strcspn(ver, "\n")] = 0;
        CHECK(v && !strcmp(off, ver) && g_chk == on_taken && g_bad == 0 && g_missed == 0,
              "%s: PS3RECOMP_ENG_IDX_FAST=2 draws the same, checked %llu draws: %llu mismatches, %llu missed",
              ib ? "with draw_vbuf_ib" : "plain backend", g_chk, g_bad, g_missed);
        CHECK(strstr(on, "bad 0") != NULL, "%s: no draw named a dead or short buffer",
              ib ? "with draw_vbuf_ib" : "plain backend");
    }
    free(vm_base);
    if (g_failures) { printf("\n%d check(s) FAILED\n", g_failures); return 1; }
    printf("\nall one-pass index checks passed\n");
    return 0;
}
