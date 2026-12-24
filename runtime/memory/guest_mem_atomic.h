/*
 * ps3recomp - guest memory accesses with the Cell's single-copy atomicity.
 *
 * On Cell an aligned load or store of up to 8 bytes is single-copy atomic:
 * another PPU thread or an SPU's DMA sees all of it or none of it. Guest code
 * depends on that -- a spin flag read with a plain lwz while another thread
 * stores it, a lock-free fast path reading a word a peer updates -- and does
 * not wrap those accesses in anything. Emulated with memcpy they are C data
 * races: undefined behaviour the compiler may tear, merge or cache, and what
 * ThreadSanitizer reports on every SPURS suite.
 *
 * These helpers do aligned 1/2/4/8-byte guest accesses as relaxed atomics
 * (the same single instruction on x86-64 and ARM64, so no cost) and fall back
 * to memcpy only when the address is misaligned, where the guest access was
 * not atomic either. Bulk copies (DMA, a 128-byte reservation line) move whole
 * aligned doublewords atomically, which is at least as strong as the MFC.
 * Values stay in guest (big-endian) byte order; callers byte-swap.
 */
#ifndef PS3RECOMP_GUEST_MEM_ATOMIC_H
#define PS3RECOMP_GUEST_MEM_ATOMIC_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define GM_RELAXED __ATOMIC_RELAXED

static inline uint8_t gm_load8(const uint8_t* p)
{
    return __atomic_load_n(p, GM_RELAXED);
}
static inline uint16_t gm_load16(const uint8_t* p)
{
    if (((uintptr_t)p & 1u) == 0) return __atomic_load_n((const uint16_t*)p, GM_RELAXED);
    uint16_t v; memcpy(&v, p, 2); return v;
}
static inline uint32_t gm_load32(const uint8_t* p)
{
    if (((uintptr_t)p & 3u) == 0) return __atomic_load_n((const uint32_t*)p, GM_RELAXED);
    uint32_t v; memcpy(&v, p, 4); return v;
}
static inline uint64_t gm_load64(const uint8_t* p)
{
    if (((uintptr_t)p & 7u) == 0) return __atomic_load_n((const uint64_t*)p, GM_RELAXED);
    uint64_t v; memcpy(&v, p, 8); return v;
}

static inline void gm_store8(uint8_t* p, uint8_t v)
{
    __atomic_store_n(p, v, GM_RELAXED);
}
static inline void gm_store16(uint8_t* p, uint16_t v)
{
    if (((uintptr_t)p & 1u) == 0) { __atomic_store_n((uint16_t*)p, v, GM_RELAXED); return; }
    memcpy(p, &v, 2);
}
static inline void gm_store32(uint8_t* p, uint32_t v)
{
    if (((uintptr_t)p & 3u) == 0) { __atomic_store_n((uint32_t*)p, v, GM_RELAXED); return; }
    memcpy(p, &v, 4);
}
static inline void gm_store64(uint8_t* p, uint64_t v)
{
    if (((uintptr_t)p & 7u) == 0) { __atomic_store_n((uint64_t*)p, v, GM_RELAXED); return; }
    memcpy(p, &v, 8);
}

/* guest -> host */
static inline void gm_copy_from(void* dst, const uint8_t* g, size_t n)
{
    uint8_t* d = (uint8_t*)dst;
    size_t i = 0;
    for (; i < n && (((uintptr_t)(g + i)) & 7u); i++) d[i] = gm_load8(g + i);
    for (; i + 8 <= n; i += 8) { uint64_t v = gm_load64(g + i); memcpy(d + i, &v, 8); }
    for (; i < n; i++) d[i] = gm_load8(g + i);
}

/* host -> guest */
static inline void gm_copy_to(uint8_t* g, const void* src, size_t n)
{
    const uint8_t* s = (const uint8_t*)src;
    size_t i = 0;
    for (; i < n && (((uintptr_t)(g + i)) & 7u); i++) gm_store8(g + i, s[i]);
    for (; i + 8 <= n; i += 8) { uint64_t v; memcpy(&v, s + i, 8); gm_store64(g + i, v); }
    for (; i < n; i++) gm_store8(g + i, s[i]);
}

/* host -> guest with some 4-byte words stored last: offs[0..k) are ascending,
 * 4-aligned byte offsets into the destination. Everything else is copied
 * first (gm_copy_to_except_words); then each listed word, highest first,
 * after a release fence (gm_store_words_last). A reader that sees one of
 * those words new and reads on with acquire sees every byte stored before it.
 * Two halves so a test can stand between them, as a preempted writer does. */
static inline void gm_copy_to_except_words(uint8_t* g, const void* src, size_t n,
                                           const uint32_t* offs, int k)
{
    const uint8_t* s = (const uint8_t*)src;
    size_t at = 0;
    for (int i = 0; i < k; i++) {
        if (offs[i] > at) gm_copy_to(g + at, s + at, offs[i] - at);
        at = (size_t)offs[i] + 4u;
    }
    if (n > at) gm_copy_to(g + at, s + at, n - at);
}
static inline void gm_store_words_last(uint8_t* g, const void* src, const uint32_t* offs, int k)
{
    const uint8_t* s = (const uint8_t*)src;
    for (int i = k - 1; i >= 0; i--) {
        uint32_t v; memcpy(&v, s + offs[i], 4);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        gm_store32(g + offs[i], v);
    }
}
static inline void gm_copy_to_words_last(uint8_t* g, const void* src, size_t n,
                                         const uint32_t* offs, int k)
{
    gm_copy_to_except_words(g, src, n, offs, k);
    gm_store_words_last(g, src, offs, k);
}

/* A guest store of n bytes from a host buffer: one atomic access for the
 * natural sizes, a word-wise copy otherwise. */
static inline void gm_store_bytes(uint8_t* g, const void* src, size_t n)
{
    switch (n) {
    case 1: gm_store8(g, *(const uint8_t*)src); return;
    case 2: { uint16_t v; memcpy(&v, src, 2); gm_store16(g, v); return; }
    case 4: { uint32_t v; memcpy(&v, src, 4); gm_store32(g, v); return; }
    case 8: { uint64_t v; memcpy(&v, src, 8); gm_store64(g, v); return; }
    default: gm_copy_to(g, src, n); return;
    }
}

/* Compare n guest bytes against a host snapshot (a reservation line). */
static inline int gm_equal(const uint8_t* g, const void* snap, size_t n)
{
    /* The same loads as gm_copy_from, compared as they come: most callers
     * (the overlay scan of every DMA GET) differ in the first word. From the
     * inFAMOUS 1 port. */
    const uint8_t* s = (const uint8_t*)snap;
    size_t i = 0;
    for (; i < n && (((uintptr_t)(g + i)) & 7u); i++) if (gm_load8(g + i) != s[i]) return 0;
    for (; i + 8 <= n; i += 8) { uint64_t v = gm_load64(g + i), w; memcpy(&w, s + i, 8); if (v != w) return 0; }
    for (; i < n; i++) if (gm_load8(g + i) != s[i]) return 0;
    return 1;
}

#endif
