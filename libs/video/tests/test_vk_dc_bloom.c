/*
 * ps3recomp - VK_DC_BLOOM: the descriptor cache's eviction scan with and
 * without the view-bit filter evicts the same entries
 *
 * The Vulkan backend cannot run in a host test, so this drives a copy of its
 * descriptor-cache table logic (rsx_vulkan_backend.c: vk_dc_get's insert,
 * vk_dc_evict_views, vk_dc_clear_ht -- open addressing, generations, a dead
 * entry keeping its slot with hash 0) twice with the same random stream of
 * lookups, view destroys (1 to 64 views, some never cached, handle values
 * reused afterwards as a driver does) and whole-cache resets: once with the
 * plain scan and once with the filter from rsx_vk_dc_bloom.h, the header the
 * backend uses. After every eviction the two tables must be identical: the
 * same entries dead, the same counts.
 *
 * Mutation switches (each must make it fail): -DMUT_NO_INSERT_BITS (an
 * inserted entry gets no bits), -DMUT_ONE_VIEW (bits of the first view
 * only), -DMUT_STALE_AFTER_CLEAR (a reset does not clear the bits and the
 * filter trusts them without the generation test).
 *
 *   cc -std=gnu17 -O2 -I libs/video -o /tmp/test_vk_dc_bloom libs/video/tests/test_vk_dc_bloom.c
 */
#include "rsx_vk_dc_bloom.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint64_t u64; typedef uint32_t u32;

#define HT_SIZE 8192u
#define HT_MASK (HT_SIZE - 1u)
#define UNITS   16u

typedef struct { u64 hash; u32 gen; u64 view[UNITS]; } entry;
typedef struct {
    entry ht[HT_SIZE];
    u64 bloom[HT_SIZE];
    u32 ht_count, gen;
    int use_bloom;
    unsigned long long evicted, looked_at, hits, misses;
} table;

static u64 g_rng = 0x9E3779B97F4A7C15ull;
static u32 rnd(u32 n) { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17; return (u32)(g_rng >> 20) % n; }

static void t_clear(table* t)
{
    if (!t->ht_count && t->gen != 0) return;
    t->ht_count = 0;
#ifndef MUT_STALE_AFTER_CLEAR
    memset(t->bloom, 0, sizeof t->bloom);
#endif
    if (++t->gen == 0) { memset(t->ht, 0, sizeof t->ht); t->gen = 1; }
}

static void t_get(table* t, const u64* views)
{
    u64 h = 14695981039346656037ull;
    for (u32 u = 0; u < UNITS; u++) { h ^= views[u]; h *= 1099511628211ull; }
    if (!h) h = 1;
    if (!t->gen) t->gen = 1;
    u32 idx = (u32)h & HT_MASK;
    for (;;) {
        entry* e = &t->ht[idx];
        if (e->gen != t->gen) {
            if (t->ht_count >= HT_SIZE / 2u) { t_clear(t); idx = (u32)h & HT_MASK; e = &t->ht[idx]; }
            e->hash = h; e->gen = t->gen;
            memcpy(e->view, views, sizeof e->view);
#if defined(MUT_NO_INSERT_BITS)
            t->bloom[idx] = 0;
#elif defined(MUT_ONE_VIEW)
            t->bloom[idx] = vk_dc_view_bits(views[0]);
#else
            t->bloom[idx] = vk_dc_views_bits(views, UNITS);
#endif
            t->ht_count++; t->misses++;
            return;
        }
        if (e->hash == h && memcmp(e->view, views, sizeof e->view) == 0) { t->hits++; return; }
        idx = (idx + 1u) & HT_MASK;
    }
}

static int cmp_u64(const void* a, const void* b)
{
    const u64 x = *(const u64*)a, y = *(const u64*)b;
    return x < y ? -1 : x > y;
}

static void t_evict(table* t, u64* views, u32 n)
{
    if (!n) return;
    if (n > 64u) { t_clear(t); return; }
    if (!t->ht_count) return;
    if (n > 1u) qsort(views, n, sizeof *views, cmp_u64);
    const u64 dying = t->use_bloom ? vk_dc_views_bits(views, n) : 0;
    for (u32 i = 0; i < HT_SIZE; i++) {
        if (t->use_bloom && !(t->bloom[i] & dying)) continue;
        entry* e = &t->ht[i];
        t->looked_at++;
#ifdef MUT_STALE_AFTER_CLEAR
        if (!t->use_bloom)
#endif
        if (e->gen != t->gen || !e->hash) continue;
        for (u32 u = 0; u < UNITS; u++) {
            if (bsearch(&e->view[u], views, n, sizeof *views, cmp_u64)) {
                e->hash = 0; t->evicted++;
                t->bloom[i] = 0;
                break;
            }
        }
    }
}

/* The live entries of a table: (slot, hash) of every entry of this generation. */
static u64 t_digest(const table* t, u32* live)
{
    u64 d = 1469598103934665603ull; u32 n = 0;
    for (u32 i = 0; i < HT_SIZE; i++) {
        const entry* e = &t->ht[i];
        if (e->gen != t->gen) continue;
        d = (d ^ i) * 1099511628211ull;
        d = (d ^ e->hash) * 1099511628211ull;
        if (e->hash) n++;
    }
    *live = n;
    return d;
}

int main(void)
{
    table* a = (table*)calloc(1, sizeof *a);   /* plain scan */
    table* b = (table*)calloc(1, sizeof *b);   /* with the filter */
    if (!a || !b) return 2;
    b->use_bloom = 1;
    /* A pool of view handles, pointer-like (aligned, clustered) as a driver
     * hands them out; destroyed ones come back with the same value. */
    enum { POOL = 600, DUMMY = 3 };
    static u64 pool[POOL];
    for (u32 i = 0; i < POOL; i++) pool[i] = 0xB400007A00000000ull + (u64)rnd(1u << 20) * 0x40ull;
    int fails = 0; unsigned long long evictions = 0, max_live = 0;
    for (u32 it = 0; it < 600000u && !fails; it++) {
        const u32 k = rnd(1000);
        if (k < 985) {
            /* a draw: 1..6 real views, the rest the dummy views */
            u64 v[UNITS];
            for (u32 u = 0; u < UNITS; u++) v[u] = pool[rnd(DUMMY)];
            const u32 real = 1u + rnd(6);
            for (u32 u = 0; u < real; u++) v[rnd(UNITS)] = pool[DUMMY + rnd(rnd(4) ? 120u : POOL - DUMMY)];
            t_get(a, v); t_get(b, v);
        } else if (k < 999) {
            /* destroy 1..n views (now and then more than 64: a whole reset),
             * some of them never cached */
            u64 dy[96], dy2[96]; u32 n = rnd(8) ? 1u + rnd(4) : 1u + rnd(rnd(8) ? 40u : 96u);
            for (u32 i = 0; i < n; i++) {
                const u32 p = DUMMY + rnd(POOL - DUMMY);
                dy[i] = rnd(10) ? pool[p] : 0xB400007B00000000ull + (u64)rnd(1u << 20) * 0x40ull;
                if (rnd(3) == 0) pool[p] = 0xB400007A00000000ull + (u64)rnd(1u << 20) * 0x40ull;   /* a new handle there */
            }
            memcpy(dy2, dy, sizeof dy);
            t_evict(a, dy, n); t_evict(b, dy2, n);
            evictions++;
            u32 la, lb;
            const u64 da = t_digest(a, &la), db = t_digest(b, &lb);
            if (la > max_live) max_live = la;
            if (da != db || la != lb || a->evicted != b->evicted || a->ht_count != b->ht_count || a->gen != b->gen) {
                printf("[FAIL] step %u: after destroying %u views the tables differ (%u vs %u live, %llu vs %llu evicted)\n",
                       it, n, la, lb, a->evicted, b->evicted);
                fails++;
            }
        } else {
            t_clear(a); t_clear(b);
        }
    }
    printf("[%s] %llu evictions over tables of up to %llu live entries: %llu entries evicted by both scans\n",
           fails ? "FAIL" : "PASS", evictions, max_live, a->evicted);
    printf("       the plain scan looked at %llu slots, the filtered one at %llu (%.2f%%)\n",
           a->looked_at, b->looked_at, a->looked_at ? 100.0 * (double)b->looked_at / (double)a->looked_at : 0.0);
    if (!fails && a->evicted < 10000ull) { printf("[FAIL] only %llu entries were ever evicted\n", a->evicted); fails++; }
    if (!fails && b->looked_at * 4ull > a->looked_at) { printf("[FAIL] the filter skipped less than three slots in four\n"); fails++; }
    printf(fails ? "\ntest_vk_dc_bloom: FAILED\n" : "\ntest_vk_dc_bloom: ok\n");
    free(a); free(b);
    return fails != 0;
}
