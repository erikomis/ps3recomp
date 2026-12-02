/*
 * rsx_vertex_remap_build: the table by vertex id must give the same references
 * in the same order, and the same occurrence map, as a plain first-use search,
 * across draws that reuse one remap object, whatever the base and id range.
 *
 * Build (from the repo root):
 *   clang -std=gnu17 -O2 -Wall -Wextra -I include -I libs/video \
 *     -o /tmp/test_vertex_remap libs/video/tests/test_vertex_remap.c \
 *     libs/video/rsx_vertex_compact.c libs/video/rsx_dispatch.c
 */
#include "rsx_vertex_compact.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static u32 s_seed = 0x1234567u;
static u32 rnd(void) { s_seed ^= s_seed << 13; s_seed ^= s_seed >> 17; s_seed ^= s_seed << 5; return s_seed; }

#define MAX_REFS 600u
static int remap_round(rsx_vertex_remap* remap, int kind)
{
    static rsx_vertex_ref refs[MAX_REFS], want[MAX_REFS];
    static u32 want_map[MAX_REFS];
    const u32 count = 1u + rnd() % MAX_REFS;
    const u32 lo = kind == 2 ? 0xFFFF0000u : rnd() % 100000u;
    const u32 range = kind == 0 ? 1u + rnd() % 400u : kind == 1 ? 0x7FFFFFFFu : 1u + rnd() % 0xFFFFu;
    u32 unique = 0;
    for (u32 i = 0; i < count; i++) {
        refs[i].vertex_id = lo + rnd() % range;
        refs[i].base_index = kind == 3 ? rnd() % 3u : 7u;
        u32 k = 0;
        while (k < unique && (want[k].vertex_id != refs[i].vertex_id ||
                              want[k].base_index != refs[i].base_index)) k++;
        if (k == unique) want[unique++] = refs[i];
        want_map[i] = k;
    }
    u32 got = 0;
    if (!rsx_vertex_remap_build(remap, refs, count, &got) || got != unique) return 0;
    for (u32 i = 0; i < unique; i++)
        if (refs[i].vertex_id != want[i].vertex_id || refs[i].base_index != want[i].base_index) return 0;
    for (u32 i = 0; i < count; i++)
        if (rsx_vertex_remap_index(remap, i) != want_map[i]) return 0;
    return 1;
}

int main(void)
{
    rsx_vertex_remap remap;
    memset(&remap, 0, sizeof remap);
    int bad = 0;
    for (int i = 0; i < 4000; i++) bad += !remap_round(&remap, i % 4);
    rsx_vertex_remap_destroy(&remap);
    printf("%s  remap matches a first-use search\n", bad ? "FAIL" : "ok  ");

    return bad != 0;
}
