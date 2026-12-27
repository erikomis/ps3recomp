/* VK_IMG_POOL=1: a pool of released Vulkan images and their memory, so an
 * engine image created and destroyed every frame (a texture re-created when
 * its guest bytes change, a depth snapshot re-made at another size, a target
 * the surface cache drops and makes again) costs no vkAllocateMemory /
 * vkFreeMemory. On Adreno each of those is a kgsl sharedmem ioctl on the RSX
 * thread, which is the frame's critical path.
 *
 * This header is the data structure alone, with no Vulkan in it, so a host
 * test can drive it (tests/vk_img_pool). Handles are opaque 64-bit values;
 * the backend owns the lock and destroys through the callback.
 *
 * - Key: everything the image was created with (VkImageCreateInfo's flags,
 *   type, format, extent, mips, layers, samples, tiling, usage) plus the
 *   memory properties asked for. Two images made from the same create info
 *   on one device have the same memory requirements, and the memory type is
 *   picked from them by the same rule, so the key decides the memory too.
 * - An image enters the pool only where the backend would have destroyed it,
 *   after the same GPU waits, so nothing in flight can still use it.
 * - Entries stay in the order they came in (oldest first): a full pool drops
 *   the oldest, and the per-frame trim drops those older than max_age frames.
 * - `active` is the switch for this frame (VK_IMG_POOL and the in-run A/B):
 *   off, take always misses, put destroys, and the frame tick empties the
 *   pool, so an off period runs as if there were no pool. An image needs no
 *   memory of where it came from: whoever releases it either keeps it here
 *   (on) or destroys it (off), whichever period took it. */
#ifndef RSX_VK_IMG_POOL_H
#define RSX_VK_IMG_POOL_H
#include <stdint.h>
#include <string.h>

typedef struct vkip_key {
    uint32_t flags, type, format, w, h, d, mips, layers, samples, tiling, usage, mem_want;
} vkip_key;   /* all uint32_t, no padding: compared with memcmp */

typedef void (*vkip_destroy_fn)(void* ctx, uint64_t img, uint64_t mem);

#define VKIP_CAP 256u   /* storage; max_n is clamped to it */

typedef struct vkip_entry {
    vkip_key key;
    uint64_t img, mem, size;
    uint32_t frame;              /* the frame it came in */
} vkip_entry;

/* Why the pool destroyed an image (stats). */
enum { VKIP_D_FULL, VKIP_D_BIG, VKIP_D_AGE, VKIP_D_OFF, VKIP_D__N };

typedef struct vkip_pool {
    vkip_entry e[VKIP_CAP];
    uint32_t n;
    uint64_t bytes;
    uint32_t max_n, max_age;
    uint64_t max_bytes;
    uint32_t frame;
    int active;
    vkip_destroy_fn destroy;
    void* ctx;
    /* counters since vkip_init (the backend logs differences) */
    uint64_t hits, misses, puts, destroyed[VKIP_D__N];
} vkip_pool;

static inline void vkip_init(vkip_pool* p, uint32_t max_n, uint64_t max_bytes, uint32_t max_age,
                             vkip_destroy_fn destroy, void* ctx, int active)
{
    memset(p, 0, sizeof *p);
    p->max_n = max_n > VKIP_CAP ? VKIP_CAP : max_n;
    p->max_bytes = max_bytes;
    p->max_age = max_age;
    p->destroy = destroy;
    p->ctx = ctx;
    p->active = active;
}

static inline void vkip_drop_front(vkip_pool* p, uint32_t count, int why)
{
    if (count > p->n) count = p->n;
    for (uint32_t i = 0; i < count; i++) {
        p->destroy(p->ctx, p->e[i].img, p->e[i].mem);
        p->bytes -= p->e[i].size;
        p->destroyed[why]++;
    }
    p->n -= count;
    if (count && p->n) memmove(&p->e[0], &p->e[count], (size_t)p->n * sizeof p->e[0]);
}

/* An image made with `k`, out of the pool: 1 and the handles, or 0 (create
 * one). The newest match goes first: its memory was touched last. */
static inline int vkip_take(vkip_pool* p, const vkip_key* k, uint64_t* img, uint64_t* mem, uint64_t* size)
{
    if (!p->active) return 0;
    for (uint32_t i = p->n; i-- > 0; ) {
        if (memcmp(&p->e[i].key, k, sizeof *k) != 0) continue;
        *img = p->e[i].img; *mem = p->e[i].mem; *size = p->e[i].size;
        p->bytes -= p->e[i].size;
        p->n--;
        if (i < p->n) memmove(&p->e[i], &p->e[i + 1], (size_t)(p->n - i) * sizeof p->e[0]);
        p->hits++;
        return 1;
    }
    p->misses++;
    return 0;
}

/* A released image whose GPU work is done: kept (1) or destroyed (0). Room
 * is made by dropping the oldest entries; one bigger than the whole byte
 * budget is destroyed at once. */
static inline int vkip_put(vkip_pool* p, const vkip_key* k, uint64_t img, uint64_t mem, uint64_t size)
{
    if (!p->active) { p->destroy(p->ctx, img, mem); p->destroyed[VKIP_D_OFF]++; return 0; }
    if (!p->max_n || size > p->max_bytes) { p->destroy(p->ctx, img, mem); p->destroyed[VKIP_D_BIG]++; return 0; }
    uint32_t drop = 0;
    uint64_t bytes = p->bytes;
    while (drop < p->n && (p->n - drop >= p->max_n || bytes + size > p->max_bytes))
        bytes -= p->e[drop++].size;
    vkip_drop_front(p, drop, VKIP_D_FULL);
    vkip_entry* e = &p->e[p->n++];
    e->key = *k; e->img = img; e->mem = mem; e->size = size; e->frame = p->frame;
    p->bytes += size;
    p->puts++;
    return 1;
}

/* Everything out (shutdown, or an off period). */
static inline void vkip_drain(vkip_pool* p, int why) { vkip_drop_front(p, p->n, why); }

/* Once a frame: the switch for the frame to come, then the trim (entries
 * that waited more than max_age frames), or the whole pool when it is off. */
static inline void vkip_tick(vkip_pool* p, int active)
{
    p->frame++;
    p->active = active;
    if (!active) { vkip_drain(p, VKIP_D_OFF); return; }
    uint32_t old = 0;
    while (old < p->n && p->frame - p->e[old].frame > p->max_age) old++;
    vkip_drop_front(p, old, VKIP_D_AGE);
}
#endif
