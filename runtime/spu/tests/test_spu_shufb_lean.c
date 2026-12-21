/* spu_shufb_lean (what the lifter emits, no byte reversals) must be bit-identical to spu_shufb
 * and to the byte-loop reference spu_shufb_ref for every control byte in every position: all 256
 * control values in all 16 positions against random and patterned a/b, then random triples.
 * Build on arm64:
 *   cc -O2 -fno-strict-aliasing -fwrapv -I.. -I../../../include test_spu_shufb_lean.c -o t && ./t [N]
 * -DPLANT_BUG breaks the lean form for one control value (0xDF): the test must then fail. */
#include "../spu_helpers.h"
#include <stdio.h>
#include <stdlib.h>

static uint64_t s_rng = 0x2545F4914F6CDD1Dull;
static uint8_t rnd8(void) { s_rng ^= s_rng << 13; s_rng ^= s_rng >> 7; s_rng ^= s_rng << 17; return (uint8_t)(s_rng >> 24); }

static u128 lean(u128 a, u128 b, u128 c)
{
    u128 r = spu_shufb_lean(a, b, c);
#ifdef PLANT_BUG
    for (int i = 0; i < 16; i++) if (c._u8[i] == 0xDF) r._u8[i] ^= 1;
#endif
    return r;
}

static unsigned long long s_n, s_bad;
static void check(u128 a, u128 b, u128 c)
{
    const u128 x = lean(a, b, c), y = spu_shufb_ref(a, b, c), z = spu_shufb(a, b, c);
    s_n++;
    if ((memcmp(&x, &y, 16) || memcmp(&z, &y, 16)) && s_bad++ < 8) {
        printf("MISMATCH c=");
        for (int i = 0; i < 16; i++) printf("%02X", c._u8[i]);
        printf(" lean=%08X%08X%08X%08X ref=%08X%08X%08X%08X\n", x._u32[0], x._u32[1], x._u32[2], x._u32[3],
               y._u32[0], y._u32[1], y._u32[2], y._u32[3]);
    }
}

int main(int argc, char** argv)
{
    const unsigned long long n = argc > 1 ? strtoull(argv[1], 0, 0) : 20000000ull;
    u128 a, b, c;
    /* every control value in every position: byte i of c = k + 37 i, k = 0..255, with
     * random sources and with sources that name their own byte (a = 0..15, b = 16..31) */
    for (int rep = 0; rep < 64; rep++)
        for (int k = 0; k < 256; k++) {
            for (int i = 0; i < 16; i++) {
                c._u8[i] = (uint8_t)(k + 37 * i);
                a._u8[i] = rep ? rnd8() : (uint8_t)i;
                b._u8[i] = rep ? rnd8() : (uint8_t)(16 + i);
            }
            check(a, b, c);
        }
    /* random triples, controls biased to the 0x00..0x1F selectors and the specials' edges */
    static const uint8_t edge[] = { 0x00, 0x0F, 0x10, 0x1F, 0x20, 0x3F, 0x60, 0x7F, 0x80, 0x9F,
                                    0xA0, 0xBF, 0xC0, 0xDF, 0xE0, 0xFF };
    for (unsigned long long it = 0; it < n; it++) {
        for (int i = 0; i < 16; i++) {
            a._u8[i] = rnd8(); b._u8[i] = rnd8();
            const uint8_t r = rnd8();
            c._u8[i] = (r & 3) == 0 ? edge[r >> 4] : (r & 3) == 1 ? (uint8_t)(rnd8() & 0x1F) : rnd8();
        }
        check(a, b, c);
    }
    printf("test_spu_shufb_lean: %llu vectors, %llu mismatches\n", s_n, s_bad);
    return s_bad != 0;
}
