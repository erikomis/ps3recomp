/* SPU_QBYI_EXT: spu_shlqbyi / spu_rotqbyi with a literal count must be bit-identical to their
 * byte-loop references for EVERY count the 7-bit immediate can hold, word-aligned (the EXT
 * path, and count 0 = the register move) or not (the table path).
 *
 *   cc -O2 -DSPU_QBYI_EXT -I.. -I../.. -I../../.. test_spu_qbyi_ext.c -o t && ./t
 * Without -DSPU_QBYI_EXT it checks the table path alone and says so. At -O0 the counts are not
 * constants to the compiler and the EXT path is not taken: build with -O1 or more. */
#include "../spu_helpers.h"
#include <stdio.h>

static uint64_t s_rng = 0x9E3779B97F4A7C15ull;
static uint32_t rnd32(void)
{
    s_rng ^= s_rng << 13; s_rng ^= s_rng >> 7; s_rng ^= s_rng << 17;
    return (uint32_t)(s_rng >> 16);
}
static long s_bad, s_n;
static void check(const char* op, int sh, u128 a, u128 got, u128 ref)
{
    s_n++;
    if (!memcmp(&got, &ref, 16)) return;
    if (s_bad++ < 12)
        printf("MISMATCH %s %d a=%08X%08X%08X%08X got=%08X%08X%08X%08X ref=%08X%08X%08X%08X\n", op, sh,
               a._u32[0], a._u32[1], a._u32[2], a._u32[3], got._u32[0], got._u32[1], got._u32[2], got._u32[3],
               ref._u32[0], ref._u32[1], ref._u32[2], ref._u32[3]);
}
/* One literal count per expansion, so __builtin_constant_p sees it. */
#define ONE(n) check("shlqbyi", (n), a, spu_shlqbyi(a, (n)), spu_shlqbyi_ref(a, (n))); \
               check("rotqbyi", (n), a, spu_rotqbyi(a, (n)), spu_rotqbyi_ref(a, (n))); \
               check("rotqmbyi", (n), a, spu_rotqmbyi(a, (n)), spu_rotqmbyi_ref(a, (n)));
#define R8(b)  ONE((b)+0) ONE((b)+1) ONE((b)+2) ONE((b)+3) ONE((b)+4) ONE((b)+5) ONE((b)+6) ONE((b)+7)
#define R64(b) R8((b)+0) R8((b)+8) R8((b)+16) R8((b)+24) R8((b)+32) R8((b)+40) R8((b)+48) R8((b)+56)

int main(void)
{
    for (int it = 0; it < 20000; it++) {
        u128 a;
        for (int i = 0; i < 4; i++) a._u32[i] = rnd32();
        if (it == 0) memset(&a, 0xFF, 16);
        if (it == 1) for (int i = 0; i < 16; i++) a._u8[i] = (uint8_t)(i * 17 + 1);
        R64(0) R64(64)                         /* 0..127: the whole 7-bit immediate */
        volatile int v = it & 127;             /* and a count the compiler cannot see */
        check("shlqbyi(var)", v, a, spu_shlqbyi(a, v), spu_shlqbyi_ref(a, v));
        check("rotqbyi(var)", v, a, spu_rotqbyi(a, v), spu_rotqbyi_ref(a, v));
        check("rotqmbyi(var)", v, a, spu_rotqmbyi(a, v), spu_rotqmbyi_ref(a, v));
    }
#ifdef SPU_QBYI_EXT
    const char* how = "EXT for word-aligned literal counts";
#else
    const char* how = "table path only (built without -DSPU_QBYI_EXT)";
#endif
    printf("test_spu_qbyi_ext: %ld checks, %ld mismatches; %s\n", s_n, s_bad, how);
    return s_bad ? 1 : 0;
}
