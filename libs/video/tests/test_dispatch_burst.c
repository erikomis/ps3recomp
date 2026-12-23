/*
 * ps3recomp - rsx_dispatch_methods_be: one incrementing packet at once
 * (ported from the Resistance 1 tree and widened: this tree's burst also
 * stores the words RSX_DSP_DIRECT has learned, and sends every other word
 * through rsx_dispatch_method in its place in the packet).
 *
 * The FIFO walker hands a whole incrementing packet of subchannel-0 words to
 * the draw engine in one call (GCM_FAST_BURST). rsx_dispatch_methods_be must
 * leave the register file exactly as one rsx_dispatch_method per word would
 * and make the same sink calls with the same arguments, at the same register
 * state. This drives two register files with the same random stream --
 * constant packets at random load pointers (some past the last slot, some
 * that wrap a 32-bit slot number), packets that straddle either end of the
 * constant window, packets over the transform program window, the
 * immediate-mode ranges, BEGIN_END / the draw batches / CLEAR / the flips,
 * plain state ranges, packets that run off the end of the register file, and
 * single words -- one through the burst entry, one word by word, and
 * compares the two register files byte for byte after every packet and the
 * two sink-call digests at the end. It prints one digest of the final state,
 * so that two runs can be compared as well:
 *
 *   cc -std=gnu17 -O2 -I include -I libs/video -o /tmp/test_dispatch_burst
 *     libs/video/tests/test_dispatch_burst.c libs/video/rsx_dispatch.c
 *   RSX_DSP_DIRECT=0 /tmp/test_dispatch_burst > a
 *   RSX_DSP_DIRECT=1 /tmp/test_dispatch_burst > b;  cmp a b
 */
#include "rsx_dispatch.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static u32 g_rng = 0x12345678u;
static u32 rnd(u32 n) { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 17; g_rng ^= g_rng << 5; return g_rng % n; }

static void be32(u8* p, u32 v) { p[0] = (u8)(v >> 24); p[1] = (u8)(v >> 16); p[2] = (u8)(v >> 8); p[3] = (u8)v; }

/* One digest and call count per register file: sink.user points at it. */
typedef struct { u64 h, calls; } tally;
static void mix(tally* t, u64 v) { t->h = (t->h ^ v) * 1099511628211ull; }
static void mix_bytes(tally* t, const void* p, size_t n)
{
    const u8* b = (const u8*)p;
    for (size_t i = 0; i < n; i++) t->h = (t->h ^ b[i]) * 1099511628211ull;
}
/* The state a sink would read at the call: a slice of the register file
 * around the draw registers and the transform constants (the whole file is
 * compared after every packet anyway). */
static void mix_state(tally* t, const rsx_dispatch* r)
{
    mix_bytes(t, &r->regs[0x1700 >> 2], 0x900);
    mix_bytes(t, r->constants, sizeof r->constants);
    mix(t, r->vp_gen); mix(t, r->current_primitive);
}
static void s_clear(void* u, const rsx_dispatch* r, u32 mask) { tally* t = (tally*)u; t->calls++; mix(t, 0xC1); mix(t, mask); mix_state(t, r); }
static void s_begin(void* u, const rsx_dispatch* r, u32 prim) { tally* t = (tally*)u; (void)r; t->calls++; mix(t, 0xB1); mix(t, prim); }
static void s_end(void* u, const rsx_dispatch* r) { tally* t = (tally*)u; t->calls++; mix(t, 0xE1); mix_state(t, r); }
static void s_arrays(void* u, const rsx_dispatch* r, u32 first, u32 count) { tally* t = (tally*)u; (void)r; t->calls++; mix(t, 0xA1); mix(t, first); mix(t, count); }
static void s_index(void* u, const rsx_dispatch* r, u32 first, u32 count) { tally* t = (tally*)u; (void)r; t->calls++; mix(t, 0x11); mix(t, first); mix(t, count); }
static void s_inline(void* u, const rsx_dispatch* r, const u8* d, u32 n) { tally* t = (tally*)u; (void)r; t->calls++; mix(t, 0x12); mix(t, n); mix_bytes(t, d, n); }
static void s_flip(void* u, const rsx_dispatch* r, u32 arg) { tally* t = (tally*)u; t->calls++; mix(t, 0xF1); mix(t, arg); mix_state(t, r); }

/* Packet starts: the constant window and both its edges (0x1F00 most often,
 * as in a frame), the load pointers, the program window, immediate mode, the
 * draw methods, plain state, the driver methods, and the end of the file. */
static const u32 starts[] = {
    0x1F00, 0x1F00, 0x1F00, 0x1F00, 0x1F40, 0x1F10, 0x1F7C, 0x1F60, 0x1F04,
    0x1EF0, 0x1EF8, 0x1EFC, 0x1E9C, 0x1E90,
    0x0B80, 0x0B70, 0x0BF8,
    0x1500, 0x15B8, 0x1C00, 0x1CF8, 0x1880, 0x1940, 0x1E40, 0x0A80, 0x1900, 0x1980,
    0x1800, 0x1808, 0x1810, 0x1814, 0x181C, 0x1824, 0x1D8C, 0x1D94,
    0x0200, 0x0208, 0x0300, 0x0A00, 0x1680, 0x1740, 0x1738, 0x1A00, 0x1840, 0x1D60, 0x1DAC,
    0x0000, 0x0050, 0xE920, 0xE940, 0xEB00, 0xFFF0, 0xFFFC,
};

int main(void)
{
    rsx_dispatch* a = (rsx_dispatch*)calloc(1, sizeof *a);
    rsx_dispatch* b = (rsx_dispatch*)calloc(1, sizeof *b);
    if (!a || !b) return 2;
    tally ta = { 1469598103934665603ull, 0 }, tb = ta;
    rsx_dispatch_sink sink;
    memset(&sink, 0, sizeof sink);
    sink.clear = s_clear; sink.begin = s_begin; sink.end = s_end;
    sink.draw_arrays = s_arrays; sink.draw_index_array = s_index;
    sink.inline_array = s_inline; sink.flip = s_flip;
    sink.user = &ta; rsx_dispatch_init(a, &sink);
    sink.user = &tb; rsx_dispatch_init(b, &sink);
    /* The sink's user pointer is the one field that must differ. */
    a->sink.user = b->sink.user = NULL;
    if (memcmp(a, b, sizeof *a) != 0) { printf("[FAIL] the two register files differ after init\n"); return 1; }
    int fails = 0, n_const = 0, n_wrap = 0, n_edge = 0;
    const u32 n_starts = (u32)(sizeof starts / sizeof starts[0]);
    static u8 words[64 * 4];
    const int packets = 400000;
    for (int it = 0; it < packets && !fails; it++) {
        /* a new constant load pointer now and then, as libgcm sends before
         * each block: in range, at the end, past it, and wrapping */
        if (rnd(3) == 0) {
            const u32 k = rnd(16);
            const u32 slot = k == 0 ? 500u + rnd(20) : k == 1 ? 0xFFFFFFF0u + rnd(16) : k == 2 ? 0x80000000u + rnd(8) : rnd(512);
            if (k == 1) n_wrap++;
            rsx_dispatch_method(a, 0x1EFC, slot);
            rsx_dispatch_method(b, 0x1EFC, slot);
        }
        /* and a program load pointer */
        if (rnd(40) == 0) {
            const u32 slot = rnd(520);
            rsx_dispatch_method(a, 0x1E9C, slot);
            rsx_dispatch_method(b, 0x1E9C, slot);
        }
        u32 m0 = rnd(8) == 0 ? (rnd(0x10000) & 0xFFFCu) : starts[rnd(n_starts)];
        if (rnd(64) == 0) m0 |= rnd(4);                 /* low bits a caller did not mask */
        u32 count = 1u + rnd(rnd(4) == 0 ? 64 : 20);
        if (m0 == 0x1F00 && rnd(2)) count = 4u * (1u + rnd(8));
        for (u32 i = 0; i < count; i++) {
            const u32 k = rnd(8);
            /* repeats, so some words change nothing; small values, so
             * BEGIN_END gets real primitives and ends */
            be32(words + i * 4u, k == 0 ? 0x3F800000u : k == 1 ? rnd(11) : k == 2 ? 0u
                               : k == 3 ? (rnd(0x1000000) | (rnd(256) << 24)) : rnd(16) * 0x01010101u);
        }
        const u32 mm = m0 & 0xFFFFCu, last = mm + (count - 1u) * 4u;
        if (mm >= 0x1F00 && last < 0x1F80) n_const++;
        else if (mm < 0x1F80 && last >= 0x1F00) n_edge++;
        a->sink.user = &ta;
        rsx_dispatch_methods_be(a, m0, words, count);
        b->sink.user = &tb;
        for (u32 i = 0; i < count; i++)
            rsx_dispatch_method(b, m0 + i * 4u,
                                ((u32)words[i * 4] << 24) | ((u32)words[i * 4 + 1] << 16) |
                                ((u32)words[i * 4 + 2] << 8) | words[i * 4 + 3]);
        a->sink.user = b->sink.user = NULL;
        if (memcmp(a, b, sizeof *a) != 0) {
            printf("[FAIL] packet %d: method 0x%05X x%u leaves a different register file\n",
                   it, m0, count);
            fails++;
        }
        if (ta.h != tb.h || ta.calls != tb.calls) {
            printf("[FAIL] packet %d: method 0x%05X x%u makes different sink calls\n", it, m0, count);
            fails++;
        }
    }
    unsigned long long st[4];
    rsx_dispatch_burst_stats(st);
    printf("[%s] %d packets (%d inside the constant window, %d across an edge of it, %d wrapped load pointers): "
           "burst and word-by-word agree\n", fails ? "FAIL" : "PASS", packets, n_const, n_edge, n_wrap);
    /* Not vacuous: the burst stored constants itself, sinks were called, and
     * (with RSX_DSP_DIRECT on) it stored direct words itself. */
    const char* d = getenv("RSX_DSP_DIRECT");
    const int direct_on = !(d && *d == '0');
    if (!fails && st[1] < 100000ull) { printf("[FAIL] the burst stored only %llu constant words\n", st[1]); fails++; }
    if (!fails && ta.calls < 10000ull) { printf("[FAIL] only %llu sink calls\n", (unsigned long long)ta.calls); fails++; }
    if (!fails && direct_on && st[2] < 100000ull) { printf("[FAIL] the burst stored only %llu direct words\n", st[2]); fails++; }
    if (!fails && !direct_on && st[2] != 0ull) { printf("[FAIL] RSX_DSP_DIRECT=0 but %llu direct words stored\n", st[2]); fails++; }
    fprintf(stderr, "burst: %llu packets, %llu constant words, %llu direct words, %llu dispatched\n",
            st[0], st[1], st[2], st[3]);
    tally fin = { 1469598103934665603ull, 0 };
    mix_bytes(&fin, a->regs, sizeof a->regs); mix_bytes(&fin, a->seen, sizeof a->seen);
    mix_bytes(&fin, a->constants, sizeof a->constants); mix_bytes(&fin, a->vp, sizeof a->vp);
    mix(&fin, a->vp_gen);
    printf("DIGEST state %016llx sinks %016llx calls %llu\n", (unsigned long long)fin.h,
           (unsigned long long)ta.h, (unsigned long long)ta.calls);
    free(a); free(b);
    printf(fails ? "\ntest_dispatch_burst: FAILED\n" : "\ntest_dispatch_burst: ok\n");
    return fails != 0;
}
