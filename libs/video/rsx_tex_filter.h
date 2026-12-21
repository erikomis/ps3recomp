/*
 * rsx_tex_filter.h -- NV4097_SET_TEXTURE_FILTER's min/mag fields as the host
 * samplers need them, shared by every backend.
 *
 *   min (bits 16-18): 1 NEAREST, 2 LINEAR, 3 NEAREST_NEAREST, 4 LINEAR_NEAREST,
 *                     5 NEAREST_LINEAR, 6 LINEAR_LINEAR, 7 CONVOLUTION_MIN
 *   mag (bits 24-26): 1 NEAREST, 2 LINEAR, 4 CONVOLUTION_MAG
 *
 * The convolution filters are the RSX's own (a small kernel, chosen with
 * bits 13-15 of the same word). No host API has them; they look close to
 * linear, which is what RPCS3 uses: CONVOLUTION_MAG -> linear,
 * CONVOLUTION_MIN -> linear through linearly blended mips. They used to fall
 * to nearest here, which drew the textures a title convolves (PES 2013's
 * pitch and players) as blocks, more visibly the higher the internal
 * resolution.
 */
#ifndef RSX_TEX_FILTER_H
#define RSX_TEX_FILTER_H

#include <stdint.h>

typedef struct rsx_tex_filter {
    uint8_t min_linear;   /* linear within a level, else nearest */
    uint8_t mag_linear;
    uint8_t mip_present;  /* the filter walks the mip chain */
    uint8_t mip_linear;   /* blends two levels, else the nearest one */
} rsx_tex_filter;

static inline rsx_tex_filter rsx_tex_filter_decode(uint32_t filter)
{
    const uint32_t minf = (filter >> 16) & 7u;
    const uint32_t magf = (filter >> 24) & 7u;
    rsx_tex_filter f;
    f.min_linear  = (uint8_t)(minf == 2 || minf == 4 || minf == 6 || minf == 7);
    f.mag_linear  = (uint8_t)(magf == 2 || magf == 4);
    f.mip_present = (uint8_t)(minf >= 3);
    f.mip_linear  = (uint8_t)(minf == 5 || minf == 6 || minf == 7);
    return f;
}

#endif
