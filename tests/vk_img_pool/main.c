/*
 * ps3recomp - tests/vk_img_pool
 *
 * The Vulkan backend's image pool (libs/video/rsx_vk_img_pool.h, VK_IMG_POOL)
 * without Vulkan: handles are numbers and "destroy" is a callback that checks
 * each handle dies exactly once.
 *  1. matching: any one key field different is a miss; the newest match wins
 *  2. bounds: count and bytes, oldest dropped first, oversize never kept
 *  3. trim: entries older than max_age frames go at the tick
 *  4. switch: off means take misses, put destroys, the tick empties the pool
 *  5. a model of the backend over many frames: images released into a
 *     deferred queue that drains one idle point later (vk_dq_drain), the pool
 *     switched on and off every few frames (the in-run A/B), random keys and
 *     sizes. Checks: no handle is handed out while the GPU may still use it
 *     or while someone else holds it, every handle is destroyed exactly once
 *     by the end, the pool never exceeds its bounds, an off period holds
 *     nothing after its first tick.
 *
 *   cc -O1 -Wall -Wextra -I libs/video tests/vk_img_pool/main.c -o /tmp/t && /tmp/t
 *
 * Exit code 0 when every check passes.
 */
#include "rsx_vk_img_pool.h"
#include <stdio.h>
#include <stdlib.h>

static int g_fail;
#define CHECK(c, ...) do { if (c) printf("[PASS] " __VA_ARGS__); \
                           else { g_fail++; printf("[FAIL] " __VA_ARGS__); } printf("\n"); } while (0)

/* Handle bookkeeping: state of each image number. */
enum { ST_NONE, ST_HELD, ST_INFLIGHT, ST_POOLED, ST_DEAD };
#define MAXH 200000
static unsigned char g_state[MAXH];
static unsigned g_destroyed, g_double_destroy;

static void destroy_cb(void* ctx, uint64_t img, uint64_t mem)
{
    (void)ctx;
    if (img >= MAXH || mem != img + 1000000u || g_state[img] == ST_DEAD || g_state[img] == ST_HELD ||
        g_state[img] == ST_INFLIGHT) g_double_destroy++;
    else g_state[img] = ST_DEAD;
    g_destroyed++;
}

static vkip_key mk(uint32_t fmt, uint32_t w, uint32_t h)
{
    vkip_key k;
    memset(&k, 0, sizeof k);
    k.type = 1; k.format = fmt; k.w = w; k.h = h; k.d = 1; k.mips = 1; k.layers = 1;
    k.samples = 1; k.tiling = 0; k.usage = 0x6; k.mem_want = 1;
    return k;
}

static vkip_pool P;

static void test_matching(void)
{
    vkip_init(&P, 16, 1u << 30, 100, destroy_cb, NULL, 1);
    const vkip_key base = mk(37, 256, 256);
    vkip_put(&P, &base, 1, 1000001, 4096);
    uint64_t img, mem, size;
    int misses = 0;
    for (int f = 0; f < 12; f++) {
        vkip_key k = base;
        uint32_t* field = (uint32_t*)&k + f;
        *field ^= 0x40u;
        misses += !vkip_take(&P, &k, &img, &mem, &size);
    }
    CHECK(misses == 12, "every one of the 12 key fields changed alone is a miss (%d)", misses);
    CHECK(vkip_take(&P, &base, &img, &mem, &size) && img == 1 && mem == 1000001 && size == 4096 && P.n == 0 && P.bytes == 0,
          "the exact key is a hit and gives the image, its memory and size back");
    CHECK(!vkip_take(&P, &base, &img, &mem, &size), "taken once: gone");
    vkip_put(&P, &base, 2, 1000002, 4096);
    vkip_put(&P, &base, 3, 1000003, 4096);
    CHECK(vkip_take(&P, &base, &img, &mem, &size) && img == 3, "two of a key: the newest comes first");
    vkip_drain(&P, VKIP_D_OFF);
    CHECK(P.n == 0 && P.bytes == 0 && g_state[2] == ST_DEAD, "drain frees what is left");
}

static void test_bounds(void)
{
    memset(g_state, 0, sizeof g_state);
    vkip_init(&P, 4, 10000, 100, destroy_cb, NULL, 1);
    for (uint64_t i = 10; i < 16; i++) { vkip_key k = mk(37, (uint32_t)i, 1); vkip_put(&P, &k, i, i + 1000000, 1000); }
    CHECK(P.n == 4 && g_state[10] == ST_DEAD && g_state[11] == ST_DEAD && g_state[12] == ST_NONE,
          "count bound 4: the two oldest of 6 were freed (n %u)", P.n);
    vkip_key big = mk(37, 999, 1);
    vkip_put(&P, &big, 20, 1000020, 9000);
    CHECK(P.n == 2 && P.bytes == 10000 && g_state[14] == ST_DEAD && g_state[15] == ST_NONE,
          "byte bound 10000: a 9000-byte image pushes out the three oldest 1000-byte ones (n %u, %llu bytes)",
          P.n, (unsigned long long)P.bytes);
    vkip_key huge = mk(37, 1000, 1);
    CHECK(vkip_put(&P, &huge, 21, 1000021, 20000) == 0 && g_state[21] == ST_DEAD && P.n == 2,
          "an image bigger than the whole budget is freed at once, the pool untouched");
    vkip_init(&P, 0, 10000, 100, destroy_cb, NULL, 1);
    vkip_key k = mk(1, 1, 1);
    CHECK(vkip_put(&P, &k, 22, 1000022, 10) == 0 && g_state[22] == ST_DEAD, "max 0 images: nothing kept");
    vkip_init(&P, 100000, 1ull << 40, 100, destroy_cb, NULL, 1);
    CHECK(P.max_n == VKIP_CAP, "max count clamped to the storage (%u)", P.max_n);
    for (uint64_t i = 0; i < VKIP_CAP + 50; i++) { vkip_key kk = mk(2, (uint32_t)i, 1); vkip_put(&P, &kk, 1000 + i, 1001000 + i, 1); }
    CHECK(P.n == VKIP_CAP, "and never more than that held (%u)", P.n);
    vkip_drain(&P, VKIP_D_OFF);
}

static void test_trim_and_switch(void)
{
    memset(g_state, 0, sizeof g_state);
    vkip_init(&P, 64, 1u << 30, 3, destroy_cb, NULL, 1);
    vkip_key a = mk(5, 64, 64), b = mk(5, 128, 64);
    vkip_put(&P, &a, 30, 1000030, 100);         /* frame 0 */
    vkip_tick(&P, 1); vkip_tick(&P, 1);         /* frame 2 */
    vkip_put(&P, &b, 31, 1000031, 100);         /* frame 2 */
    vkip_tick(&P, 1); vkip_tick(&P, 1);         /* frame 4: a is 4 old, b 2 */
    CHECK(g_state[30] == ST_DEAD && g_state[31] == ST_NONE && P.n == 1,
          "age 3: the one put 4 frames ago is freed, the one put 2 ago stays");
    uint64_t img, mem, size;
    vkip_tick(&P, 0);
    CHECK(P.n == 0 && g_state[31] == ST_DEAD, "switched off: the tick empties the pool");
    CHECK(!vkip_take(&P, &b, &img, &mem, &size), "off: take misses");
    CHECK(vkip_put(&P, &b, 32, 1000032, 100) == 0 && g_state[32] == ST_DEAD && P.n == 0, "off: put frees");
    const uint64_t h0 = P.hits, m0 = P.misses;
    (void)vkip_take(&P, &b, &img, &mem, &size);
    CHECK(P.hits == h0 && P.misses == m0, "off: takes are not counted as misses");
    vkip_tick(&P, 1);
    CHECK(vkip_put(&P, &b, 33, 1000033, 100) == 1 && vkip_take(&P, &b, &img, &mem, &size) && img == 33,
          "on again: kept and handed back");
    g_state[33] = ST_NONE;
    destroy_cb(NULL, 33, 1000033);
}

/* 5. The backend's flow, modelled. */
#define NKEYS 12
static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)rng; }

static void test_model(void)
{
    memset(g_state, 0, sizeof g_state);
    g_destroyed = g_double_destroy = 0;
    const uint32_t max_n = 24; const uint64_t max_bytes = 40000;
    vkip_init(&P, max_n, max_bytes, 30, destroy_cb, NULL, 1);
    vkip_key keys[NKEYS]; uint64_t ksize[NKEYS];
    for (int i = 0; i < NKEYS; i++) { keys[i] = mk(37 + (uint32_t)(i % 3), 64u << (i % 4), 64u + (uint32_t)i); ksize[i] = 1000u * (1u + (uint32_t)(i % 5)); }
    struct { uint64_t h; int key; } held[64]; int nheld = 0;
    struct { uint64_t h; int key; uint32_t serial; } dq[512]; int ndq = 0;
    uint32_t serial = 0;
    uint64_t next = 1, created = 0, reused = 0, bad_take = 0, over = 0, off_held = 0;
    int ab = 1;
    for (int frame = 0; frame < 20000; frame++) {
        /* in-run A/B: the switch flips every 37 frames */
        const int want = (frame / 37) % 2 == 0;
        vkip_tick(&P, want);
        ab = want;
        if (!ab && P.n) off_held++;
        const int ops = 2 + (int)(rnd() % 12);
        for (int o = 0; o < ops; o++) {
            const uint32_t r = rnd() % 10;
            if (r < 5 && nheld < 64) {            /* create */
                const int k = (int)(rnd() % NKEYS);
                uint64_t img, mem, size;
                if (vkip_take(&P, &keys[k], &img, &mem, &size)) {
                    if (img >= MAXH || g_state[img] != ST_POOLED || size != ksize[k] || mem != img + 1000000u) bad_take++;
                    reused++;
                } else {
                    img = next++; created++;
                    if (img >= MAXH) { printf("model ran out of handles\n"); g_fail++; return; }
                }
                g_state[img] = ST_HELD;
                held[nheld].h = img; held[nheld].key = k; nheld++;
            } else if (r < 9 && nheld) {           /* release: deferred while a batch is open */
                const int i = (int)(rnd() % (uint32_t)nheld);
                const uint64_t h = held[i].h; const int k = held[i].key;
                held[i] = held[--nheld];
                if (rnd() % 4 == 0 || ndq == 512) {   /* idle: destroyed (recycled) at once */
                    g_state[h] = ST_POOLED;
                    if (!vkip_put(&P, &keys[k], h, h + 1000000u, ksize[k]) && g_state[h] != ST_DEAD) bad_take++;
                } else {
                    g_state[h] = ST_INFLIGHT;
                    dq[ndq].h = h; dq[ndq].key = k; dq[ndq].serial = serial; ndq++;
                }
            } else {                               /* an idle point, then vk_dq_drain(0) */
                serial++;
                int keep = 0;
                for (int i = 0; i < ndq; i++) {
                    if (dq[i].serial == serial) { dq[keep++] = dq[i]; continue; }
                    g_state[dq[i].h] = ST_POOLED;
                    (void)vkip_put(&P, &keys[dq[i].key], dq[i].h, dq[i].h + 1000000u, ksize[dq[i].key]);
                }
                ndq = keep;
            }
            if (P.n > max_n || P.bytes > max_bytes) over++;
        }
        /* entries in the pool must be exactly the POOLED ones it holds */
        for (uint32_t i = 0; i < P.n; i++) if (g_state[P.e[i].img] != ST_POOLED) bad_take++;
    }
    /* shutdown: everything released, the queue drained, the pool emptied */
    for (int i = 0; i < nheld; i++) { g_state[held[i].h] = ST_POOLED; (void)vkip_put(&P, &keys[held[i].key], held[i].h, held[i].h + 1000000u, ksize[held[i].key]); }
    for (int i = 0; i < ndq; i++) { g_state[dq[i].h] = ST_POOLED; (void)vkip_put(&P, &keys[dq[i].key], dq[i].h, dq[i].h + 1000000u, ksize[dq[i].key]); }
    vkip_drain(&P, VKIP_D_OFF);
    unsigned alive = 0;
    for (uint64_t h = 1; h < next; h++) if (g_state[h] != ST_DEAD) alive++;
    printf("       model: %llu created, %llu reused (%.0f%%), %u destroyed, %llu hits %llu misses\n",
           (unsigned long long)created, (unsigned long long)reused,
           100.0 * (double)reused / (double)(created + reused), g_destroyed,
           (unsigned long long)P.hits, (unsigned long long)P.misses);
    CHECK(bad_take == 0, "no image handed out while in flight, held elsewhere or with the wrong size (%llu)",
          (unsigned long long)bad_take);
    CHECK(g_double_destroy == 0, "no image destroyed twice or while held/in flight (%u)", g_double_destroy);
    CHECK(alive == 0 && g_destroyed == created, "every image destroyed exactly once by the end (%u alive, %u of %llu)",
          alive, g_destroyed, (unsigned long long)created);
    CHECK(over == 0, "the pool never went over %u images / %llu bytes", max_n, (unsigned long long)max_bytes);
    CHECK(off_held == 0, "no image held in the pool during an off period (%llu frames)", (unsigned long long)off_held);
    CHECK(P.hits * 10 > (P.hits + P.misses) * 4, "on periods: over 40%% of creations served from the pool (%.0f%%)",
          100.0 * (double)P.hits / (double)(P.hits + P.misses));
}

int main(void)
{
    test_matching();
    test_bounds();
    test_trim_and_switch();
    test_model();
    printf(g_fail ? "%d FAILED\n" : "all passed\n", g_fail);
    return g_fail != 0;
}
