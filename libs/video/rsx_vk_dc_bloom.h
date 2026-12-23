/*
 * ps3recomp - VK_DC_BLOOM: which descriptor-cache entries can name a view
 *
 * The Vulkan backend's descriptor-set cache (rsx_vulkan_backend.c, s_dc)
 * evicts the entries that name a destroyed image view. Its scan walked all
 * 8192 entries, 288 bytes apart (2.3 MB), and bsearched the 16 views of
 * every live one, once per destroyed view or batch of them. With two bits
 * per view of a live entry's key kept in one compact array (64 KB), the scan
 * reads that array and looks only at the entries sharing a bit with a dying
 * view. An entry that names a dying view has both of that view's bits set,
 * so it is always looked at: the same entries are evicted.
 * (Resistance 1's VK_DC_BLOOM; tests/test_vk_dc_bloom.c.)
 *
 * A handle is passed as a 64-bit number so that the test needs no Vulkan.
 */
#ifndef RSX_VK_DC_BLOOM_H
#define RSX_VK_DC_BLOOM_H

#include <stdint.h>

/* The two bits (possibly one) of a view handle. Never 0. */
static inline uint64_t vk_dc_view_bits(uint64_t handle)
{
    const uint64_t h = handle * 0x9E3779B97F4A7C15ull;
    return (1ull << (h >> 58)) | (1ull << ((h >> 52) & 63u));
}

/* The bits of a set of handles: of an entry's views, or of the dying ones. */
static inline uint64_t vk_dc_views_bits(const uint64_t* handles, uint32_t n)
{
    uint64_t b = 0;
    for (uint32_t i = 0; i < n; i++) b |= vk_dc_view_bits(handles[i]);
    return b;
}

#endif
