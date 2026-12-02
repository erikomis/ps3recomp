/*
 * rsx_fp_constant_slots: changing the bytes of a slot it marks must leave a
 * program's size, texture units and structural hash as they were, on random
 * programs.
 *
 * Build (from the repo root):
 *   clang -std=gnu17 -O2 -Wall -Wextra -I include -I libs/video \
 *     -o /tmp/test_fp_constant_slots libs/video/tests/test_fp_constant_slots.c \
 *     libs/video/rsx_fp_decompiler.c
 */
#include "rsx_fp_decompiler.h"

#include <stdio.h>

static u32 s_seed = 0x1234567u;
static u32 rnd(void) { s_seed ^= s_seed << 13; s_seed ^= s_seed >> 17; s_seed ^= s_seed << 5; return s_seed; }
static void put_word(u8* p, u32 w) { for (int i = 0; i < 4; i++) p[i] = (u8)(w >> (24 - 8 * i)); }

int main(void)
{
    int bad = 0, programs = 0, marked = 0;
    for (int n = 0; n < 4000; n++) {
        u8 uc[64 * 16], slot[64];
        for (u32 i = 0; i < sizeof uc / 4; i++) put_word(uc + i * 4, rnd());
        const u32 size = rsx_fp_program_size(uc, sizeof uc);
        if (!size) continue;
        programs++;
        rsx_fp_constant_slots(uc, size, slot);
        const u32 units = rsx_fp_texture_units(uc, size);
        const u64 hash = rsx_fp_structural_hash(uc, size, 99u);
        for (u32 s = 0; s < size / 16u; s++) if (slot[s]) {
            marked++;
            for (u32 i = 0; i < 4; i++) put_word(uc + s * 16 + i * 4, rnd());
        }
        bad += rsx_fp_program_size(uc, sizeof uc) != size ||
               rsx_fp_texture_units(uc, size) != units ||
               rsx_fp_structural_hash(uc, size, 99u) != hash;
    }
    const int ok = !bad && programs && marked;
    printf("%s  constants do not change a program's identity (%d programs, %d slots)\n",
           ok ? "ok  " : "FAIL", programs, marked);
    return !ok;
}
