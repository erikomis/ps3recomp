/* RSX_DSP_DIRECT: rsx_dispatch_method must leave exactly the same state and
 * make exactly the same sink calls with the direct path on and off.
 *
 * The knob is read once per process, so the test prints one digest of a
 * seeded method stream (register file, write counts, transform program and
 * constants, the vp generation, every sink call with its arguments and the
 * register file at the time of each end/clear/flip) and is run twice:
 *
 *   cc -std=gnu17 -O2 -I include -I libs/video libs/video/tests/test_rsx_dsp_direct.c \
 *      libs/video/rsx_dispatch.c -o /tmp/t_direct
 *   RSX_DSP_DIRECT=0 /tmp/t_direct > a; RSX_DSP_DIRECT=1 /tmp/t_direct > b; cmp a b
 *
 * The stream mixes uniformly random methods over the whole 0..0xFFFC range
 * with bursts aimed at every range rsx_dispatch_method treats specially (the
 * two upload windows, the eight immediate-mode ranges, BEGIN_END, the draw
 * batches, INLINE_ARRAY, CLEAR, the flips) and at their neighbours. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "rsx_dispatch.h"

static u64 g_h = 1469598103934665603ull;
static u64 g_calls;
static void mix(u64 v) { g_h = (g_h ^ v) * 1099511628211ull; }
static void mix_bytes(const void* p, size_t n)
{
    const u8* b = (const u8*)p;
    for (size_t i = 0; i < n; i++) g_h = (g_h ^ b[i]) * 1099511628211ull;
}
static void mix_regs(const rsx_dispatch* r) { mix_bytes(r->regs, sizeof r->regs); }

static void s_clear(void* u, const rsx_dispatch* r, u32 mask) { (void)u; g_calls++; mix(0xC1); mix(mask); mix_regs(r); }
static void s_begin(void* u, const rsx_dispatch* r, u32 prim) { (void)u; (void)r; g_calls++; mix(0xB1); mix(prim); }
static void s_end(void* u, const rsx_dispatch* r)
{
    (void)u; g_calls++; mix(0xE1); mix_regs(r);
    mix_bytes(r->constants, sizeof r->constants); mix(r->vp_gen); mix(r->current_primitive);
}
static void s_arrays(void* u, const rsx_dispatch* r, u32 first, u32 count) { (void)u; (void)r; g_calls++; mix(0xA1); mix(first); mix(count); }
static void s_index(void* u, const rsx_dispatch* r, u32 first, u32 count) { (void)u; (void)r; g_calls++; mix(0x11); mix(first); mix(count); }
static void s_inline(void* u, const rsx_dispatch* r, const u8* d, u32 n) { (void)u; (void)r; g_calls++; mix(0x12); mix(n); mix_bytes(d, n); }
static void s_flip(void* u, const rsx_dispatch* r, u32 arg) { (void)u; g_calls++; mix(0xF1); mix(arg); mix_regs(r); }

static u64 rng = 0x9E3779B97F4A7C15ull;
static u32 rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (u32)(rng >> 16); }

static const u32 hot[] = {
    0x0B80, 0x0B84, 0x0BFC, 0x0C00,            /* VP upload window and its end */
    0x1EFC, 0x1F00, 0x1F04, 0x1F7C, 0x1F80,    /* constant load pointer, window, end */
    0x1E9C, 0x1EA0,                            /* VP load pointer */
    0x1C00, 0x1CFC, 0x1D00, 0x1880, 0x18FC, 0x1900, 0x193C, 0x1940, 0x197C, 0x1980, 0x19FC, 0x1A00,
    0x1500, 0x15BC, 0x15C0, 0x1E40, 0x1E7C, 0x1E80, 0x0A80, 0x0AFC, 0x0B00,   /* immediate mode */
    0x1808, 0x1814, 0x1824, 0x1818, 0x1D94, 0x1D8C, 0x1D90,                    /* draws, clear */
    0x1740, 0x177C, 0x1680, 0x16BC, 0x0208, 0x0210, 0x1A04, 0x1840,            /* formats, surface, textures */
    0xE920, 0xE924, 0xE944, 0xEB00, 0x0050, 0x1D6C, 0x1D70, 0x1D74, 0x1800,
};

int main(void)
{
    static rsx_dispatch r;
    rsx_dispatch_sink sink;
    memset(&sink, 0, sizeof sink);
    sink.clear = s_clear; sink.begin = s_begin; sink.end = s_end;
    sink.draw_arrays = s_arrays; sink.draw_index_array = s_index;
    sink.inline_array = s_inline; sink.flip = s_flip;
    rsx_dispatch_init(&r, &sink);
    const u32 n_hot = (u32)(sizeof hot / sizeof hot[0]);
    for (u32 i = 0; i < 6000000u; i++) {
        const u32 k = rnd() % 100u;
        u32 m, a = rnd();
        if (k < 30)      m = rnd() & 0xFFFCu;                               /* anything */
        else if (k < 55) m = rnd() & 0x1FFCu;                               /* NV4097 */
        else if (k < 85) m = (hot[rnd() % n_hot] + ((rnd() % 5u) - 2u) * 4u) & 0xFFFCu;
        else if (k < 90) { m = 0x1808; a = (rnd() & 3u) ? (rnd() % 11u) : 0u; }      /* BEGIN_END */
        else if (k < 93) { m = 0x1EFC; a = rnd() % 480u; }                  /* constant slot */
        else if (k < 95) { m = 0x1E9C; a = rnd() % 520u; }                  /* program slot */
        else if (k < 96) m = 0x100000u + (rnd() & 0xFFFCu);                 /* out of range */
        else             m = hot[rnd() % n_hot];
        rsx_dispatch_method(&r, m, a);
        if ((i & 0xFFFFFu) == 0) { mix_regs(&r); mix_bytes(r.seen, sizeof r.seen); }
    }
    mix_regs(&r); mix_bytes(r.seen, sizeof r.seen);
    mix_bytes(r.vp, sizeof r.vp); mix_bytes(r.constants, sizeof r.constants);
    mix(r.vp_gen); mix((u64)r.in_begin_end); mix(r.current_primitive); mix(r.inline_len);
    mix(r.inline_dropped); mix(r.imm_n); mix(r.imm_mask); mix(r.imm_dropped); mix(r.pair_packets);
    printf("digest %016llx, %llu sink calls\n", (unsigned long long)g_h, (unsigned long long)g_calls);
    return 0;
}
