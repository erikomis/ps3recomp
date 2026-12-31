#include "rsx_vertex_compact.h"
#include "rsx_commands.h"
#include "rsx_vertex_formats.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

static float rsx_compact_be_f32(const u8* p)
{
    const u32 w = ((u32)p[0] << 24) | ((u32)p[1] << 16) |
                  ((u32)p[2] << 8) | (u32)p[3];
    float f;
    memcpy(&f, &w, sizeof(f));
    return f;
}

static float rsx_compact_be_f16(const u8* p)
{
    const u16 h = (u16)((p[0] << 8) | p[1]);
    const u32 sign = (u32)(h >> 15) << 31;
    const u32 exp = (h >> 10) & 0x1F;
    const u32 man = h & 0x3FF;
    u32 out;
    if (exp == 0)
        out = sign;
    else if (exp == 31)
        out = sign | 0x7F800000u | (man << 13);
    else
        out = sign | ((exp + 112) << 23) | (man << 13);
    float f;
    memcpy(&f, &out, sizeof(f));
    return f;
}

int rsx_vertex_decode_element(
    u32 type, u32 size, const u8* source, float out[4])
{
    if (!source || !out)
        return 0;
    out[0] = out[1] = out[2] = 0.0f;
    out[3] = 1.0f;
    for (u32 component = 0; component < size && component < 4;
         component++) {
        switch (type) {
        case RSX_VTX_TYPE_FLOAT:
            out[component] = rsx_compact_be_f32(source + component * 4);
            break;
        case RSX_VTX_TYPE_HALF:
            out[component] = rsx_compact_be_f16(source + component * 2);
            break;
        case RSX_VTX_TYPE_UNORM8:
            out[component] = source[component] / 255.0f;
            break;
        case RSX_VTX_TYPE_UINT8:
            out[component] = (float)source[component];
            break;
        case RSX_VTX_TYPE_SNORM16: {
            const s16 value = (s16)(
                (source[component * 2] << 8) | source[component * 2 + 1]);
            out[component] = value / 32767.0f;
            break;
        }
        case RSX_VTX_TYPE_SINT16: {
            const s16 value = (s16)(
                (source[component * 2] << 8) | source[component * 2 + 1]);
            out[component] = (float)value;
            break;
        }
        case RSX_VTX_TYPE_CMP32: {
            const u32 word =
                ((u32)source[0] << 24) | ((u32)source[1] << 16) |
                ((u32)source[2] << 8) | (u32)source[3];
            s32 x = (s32)(word & 0x7FF);
            s32 y = (s32)((word >> 11) & 0x7FF);
            s32 z = (s32)((word >> 22) & 0x3FF);
            if (x & 0x400) x -= 0x800;
            if (y & 0x400) y -= 0x800;
            if (z & 0x200) z -= 0x400;
            out[0] = (float)x / 1023.0f;
            out[1] = (float)y / 1023.0f;
            out[2] = (float)z / 511.0f;
            out[3] = 1.0f;
            return 1;
        }
        default:
            return 0;
        }
    }
    return 1;
}

void rsx_vertex_layout_plan_init(
    rsx_vertex_layout_plan* plan, u32 input_mask)
{
    if (!plan)
        return;
    memset(plan, 0, sizeof(*plan));
    plan->mask = input_mask & 0xFFFFu;
    for (u32 attr = 0; attr < RSX_DSP_NUM_VERTEX_ATTR; attr++)
        plan->slot_by_attr[attr] = -1;
    for (u32 attr = 0; attr < RSX_DSP_NUM_VERTEX_ATTR; attr++) {
        if (!(plan->mask & (1u << attr)))
            continue;
        const u32 slot = plan->count++;
        plan->attrs[slot] = (u8)attr;
        plan->slot_by_attr[attr] = (s8)slot;
    }
    plan->stride = (u32)plan->count * 16u;
}

static inline void rsx_vertex_fetch_plan_init_attr(
    rsx_vertex_fetch_plan* plan, const rsx_dispatch* rsx, u32 attr)
{
    rsx_vertex_fetch_attr* fetch = &plan->attr[attr];
    rsx_dsp_get_vertex_attr(rsx, attr, &fetch->desc);
    fetch->elem_size =
        rsx_vertex_attrib_size(fetch->desc.type, fetch->desc.size);
    fetch->stride =
        fetch->desc.stride ? fetch->desc.stride : fetch->elem_size;
    rsx_dsp_vertex_default(rsx, attr, fetch->default_value);
    if (attr == 3 &&
        fetch->default_value[0] == 0.0f &&
        fetch->default_value[1] == 0.0f &&
        fetch->default_value[2] == 0.0f &&
        fetch->default_value[3] == 1.0f) {
        fetch->default_value[0] = 1.0f;
        fetch->default_value[1] = 1.0f;
        fetch->default_value[2] = 1.0f;
    }
}

void rsx_vertex_fetch_plan_init(
    rsx_vertex_fetch_plan* plan, const rsx_dispatch* rsx,
    const rsx_vertex_layout_plan* layout,
    rsx_vertex_guest_ptr_fn guest_ptr, void* guest_user)
{
    if (!plan || !rsx || !layout)
        return;
    memset(plan, 0, sizeof(*plan));
    plan->layout = *layout;
    plan->base_offset = rsx_dsp_vertex_data_base_offset(rsx);
    plan->divider_mask = rsx_dsp_reg(rsx, 0x1FC0);
    plan->guest_ptr = guest_ptr;
    plan->guest_user = guest_user;
    for (u32 attr = 0; attr < RSX_DSP_NUM_VERTEX_ATTR; attr++)
        rsx_vertex_fetch_plan_init_attr(plan, rsx, attr);
}

/* rsx_vertex_fetch_plan_init decoding only the attributes the layout names.
 * Everything that consumes a plan here (prepare, fetch_one, fetch_all) walks
 * layout.attrs, so the other descriptors are never read; they stay zero
 * (= disabled). A shadow or depth-only draw uses one or two attributes of the
 * sixteen, and decoding all of them was 2.7% of the RSX thread in inFAMOUS.
 * A caller that reads plan->attr[] outside the layout needs the full init. */
void rsx_vertex_fetch_plan_init_layout(
    rsx_vertex_fetch_plan* plan, const rsx_dispatch* rsx,
    const rsx_vertex_layout_plan* layout,
    rsx_vertex_guest_ptr_fn guest_ptr, void* guest_user)
{
    if (!plan || !rsx || !layout)
        return;
    memset(plan, 0, sizeof(*plan));
    plan->layout = *layout;
    plan->base_offset = rsx_dsp_vertex_data_base_offset(rsx);
    plan->divider_mask = rsx_dsp_reg(rsx, 0x1FC0);
    plan->guest_ptr = guest_ptr;
    plan->guest_user = guest_user;
    const u32 n = layout->count <= RSX_DSP_NUM_VERTEX_ATTR
                ? layout->count : RSX_DSP_NUM_VERTEX_ATTR;
    for (u32 slot = 0; slot < n; slot++) {
        const u32 attr = layout->attrs[slot];
        if (attr < RSX_DSP_NUM_VERTEX_ATTR)
            rsx_vertex_fetch_plan_init_attr(plan, rsx, attr);
    }
}

u32 rsx_vertex_inline_layout(
    const rsx_dispatch* rsx, u32 offsets[RSX_DSP_NUM_VERTEX_ATTR])
{
    u32 packed = 0, declared = 0;
    for (u32 attr = 0; attr < RSX_DSP_NUM_VERTEX_ATTR; attr++) {
        rsx_dsp_vertex_attr desc;
        rsx_dsp_get_vertex_attr(rsx, attr, &desc);
        if (offsets)
            offsets[attr] = packed;
        if (!desc.type || !desc.size)
            continue;
        packed += rsx_vertex_attrib_size(desc.type, desc.size);
        if (desc.stride > declared)
            declared = desc.stride;
    }
    return declared ? declared : packed;
}

void rsx_vertex_fetch_plan_set_inline(
    rsx_vertex_fetch_plan* plan, const rsx_dispatch* rsx,
    const u8* data, u32 bytes)
{
    if (!plan)
        return;
    plan->inline_data = NULL;
    plan->inline_bytes = 0;
    if (!data || !bytes || !rsx)
        return;
    plan->inline_stride = rsx_vertex_inline_layout(rsx, plan->inline_off);
    plan->inline_data = data;
    plan->inline_bytes = bytes;
}

void rsx_vertex_fetch_plan_prepare(
    rsx_vertex_fetch_plan* plan, const rsx_vertex_ref* refs, u32 count)
{
    rsx_vertex_fetch_plan_prepare_ex(plan, refs, count, 0);
}

void rsx_vertex_fetch_plan_prepare_ex(
    rsx_vertex_fetch_plan* plan, const rsx_vertex_ref* refs, u32 count,
    int consecutive)
{
    if (!plan)
        return;
    /* Ordinary per-vertex attributes (frequency 0/1) all span the same
     * elements: find them once for the draw instead of once per attribute,
     * and not at all for a consecutive run that does not wrap the 20-bit
     * element index. The per-attribute walk was 2.2 ms of the RSX thread a
     * frame in New Marais. */
    int plain_known = 0;
    u32 plain_first = UINT_MAX, plain_last = 0;
    for (u32 slot = 0; slot < plan->layout.count; slot++) {
        const u32 attr = plan->layout.attrs[slot];
        rsx_vertex_fetch_attr* fetch = &plan->attr[attr];
        fetch->stable_base = NULL;
        fetch->stable_first = 0;
        fetch->stable_last = 0;
        if (!refs || !count ||
            !fetch->desc.type || !fetch->desc.size || !fetch->elem_size)
            continue;

        /* INLINE_ARRAY: the stream is already one contiguous, correctly
         * strided array per attribute, which is exactly what stable_base
         * describes -- so it needs no resolver and no bounds fallback, only
         * the right base. */
        if (plan->inline_data) {
            const u32 stride =
                plan->inline_stride ? plan->inline_stride : fetch->stride;
            const u32 off = plan->inline_off[attr];
            if (!stride || off + fetch->elem_size > stride)
                continue;
            const u32 verts = plan->inline_bytes / stride;
            if (!verts)
                continue;
            fetch->stride = stride;
            fetch->stable_base = plan->inline_data + off;
            fetch->stable_first = 0;
            fetch->stable_last = verts - 1;
            continue;
        }

        if (!plan->guest_ptr)
            continue;

        u32 first = UINT_MAX;
        u32 last = 0;
        if (fetch->desc.frequency <= 1) {
            if (!plain_known) {
                plain_known = 1;
                const u32 e0 = rsx_vertex_element_index(
                    refs[0].vertex_id, refs[0].base_index, 0, 0);
                if (consecutive && (u64)e0 + count - 1u <= 0x000FFFFFu) {
                    plain_first = e0;
                    plain_last = e0 + count - 1u;
                } else {
                    for (u32 i = 0; i < count; i++) {
                        const u32 element = rsx_vertex_element_index(
                            refs[i].vertex_id, refs[i].base_index, 0, 0);
                        if (element < plain_first) plain_first = element;
                        if (element > plain_last) plain_last = element;
                    }
                }
            }
            first = plain_first;
            last = plain_last;
        } else for (u32 i = 0; i < count; i++) {
            const u32 element = rsx_vertex_element_index(
                refs[i].vertex_id, refs[i].base_index,
                fetch->desc.frequency,
                (plan->divider_mask >> attr) & 1u);
            if (element < first) first = element;
            if (element > last) last = element;
        }

        const u64 prefix =
            (u64)plan->base_offset + (u64)fetch->desc.offset;
        const u64 start = prefix + (u64)first * fetch->stride;
        const u64 end =
            prefix + (u64)last * fetch->stride + fetch->elem_size;
        if (start > UINT_MAX || end > 0x100000000ull || end <= start ||
            end - start > UINT_MAX)
            continue;

        const u8* base = plan->guest_ptr(
            plan->guest_user, fetch->desc.location, (u32)start,
            (u32)(end - start));
        if (!base)
            continue;
        fetch->stable_base = base;
        fetch->stable_first = first;
        fetch->stable_last = last;
    }
}

int rsx_vertex_fetch_one(
    const rsx_vertex_fetch_plan* plan, const rsx_vertex_ref* ref, u8* out)
{
    if (!plan || !ref || (!out && plan->layout.stride))
        return 0;
    for (u32 slot = 0; slot < plan->layout.count; slot++) {
        const u32 attr = plan->layout.attrs[slot];
        const rsx_vertex_fetch_attr* fetch = &plan->attr[attr];
        float* value = (float*)(out + slot * 16u);
        if (!fetch->desc.type || !fetch->desc.size) {
            memcpy(value, fetch->default_value, 16);
            continue;
        }

        const u32 element = rsx_vertex_element_index(
            ref->vertex_id, ref->base_index, fetch->desc.frequency,
            (plan->divider_mask >> attr) & 1u);
        const u8* source = NULL;
        if (fetch->stable_base &&
            element >= fetch->stable_first && element <= fetch->stable_last) {
            source = fetch->stable_base +
                (u64)(element - fetch->stable_first) * fetch->stride;
        } else if (plan->inline_data) {
            /* An inline draw has no vertex array to fall back to: the array
             * offsets still hold whatever the last ordinary draw bound, and
             * reading them would feed this draw another mesh's vertices.
             * An attribute the stream does not supply gets its default,
             * which is what the hardware feeds. */
            source = NULL;
        } else if (plan->guest_ptr) {
            const u32 offset =
                plan->base_offset + fetch->desc.offset +
                element * fetch->stride;
            source = plan->guest_ptr(
                plan->guest_user, fetch->desc.location, offset,
                fetch->elem_size);
        }

        if (source && rsx_vertex_decode_element(
                fetch->desc.type, fetch->desc.size, source, value))
            continue;
        if (attr == 0)
            return 0;
        memcpy(value, fetch->default_value, 16);
    }
    return 1;
}

/* ---- batched fetch ------------------------------------------------------
 *
 * rsx_vertex_fetch_one, for every reference, attribute by attribute. The
 * per-vertex form re-decides everything for each component of each attribute
 * of each vertex -- the type switch, the stable-range test, the default --
 * and in inFamous that was ~13 ns per vertex over two million unique
 * vertices a frame (T-0016), 94% of them one float3 position. Here the
 * decision is made once per attribute and the loop body is specialised by
 * (type, size). The conversions are rsx_vertex_decode_element's, operation
 * for operation, so the output is bit-identical; tests/test_vertex_fetch.c
 * holds the two forms against each other. */

static inline u32 rsx_be32(const u8* p)
{
    u32 w;
    memcpy(&w, p, 4);
    return __builtin_bswap32(w);
}
static inline u16 rsx_be16(const u8* p)
{
    u16 w;
    memcpy(&w, p, 2);
    return __builtin_bswap16(w);
}

/* The source element for one reference, exactly as rsx_vertex_fetch_one
 * resolves it; NULL when there is none. */
static inline const u8* rsx_fetch_source(
    const rsx_vertex_fetch_plan* plan, const rsx_vertex_fetch_attr* fetch,
    u32 attr, const rsx_vertex_ref* ref)
{
    const u32 element = rsx_vertex_element_index(
        ref->vertex_id, ref->base_index, fetch->desc.frequency,
        (plan->divider_mask >> attr) & 1u);
    if (fetch->stable_base &&
        element >= fetch->stable_first && element <= fetch->stable_last)
        return fetch->stable_base +
            (u64)(element - fetch->stable_first) * fetch->stride;
    if (plan->inline_data)
        return NULL;
    if (plan->guest_ptr)
        return plan->guest_ptr(
            plan->guest_user, fetch->desc.location,
            plan->base_offset + fetch->desc.offset + element * fetch->stride,
            fetch->elem_size);
    return NULL;
}

#define RSX_FETCH_LOOP(...)                                                  \
    for (u32 i = 0; i < count; i++) {                                        \
        float* v = (float*)(out + (u64)i * ostride + slot * 16u);            \
        const u8* src = rsx_fetch_source(plan, fetch, attr, &refs[i]);       \
        if (src) { __VA_ARGS__; continue; }                                  \
        if (attr == 0) return 0;                                             \
        memcpy(v, fetch->default_value, 16);                                 \
    }

int rsx_vertex_fetch_all(
    const rsx_vertex_fetch_plan* plan, const rsx_vertex_ref* refs, u32 count,
    u8* out)
{
    if (!plan || (!refs && count))
        return 0;
    const u32 ostride = plan->layout.stride;
    if (!count)
        return 1;
    if (!out && ostride)
        return 0;
    for (u32 slot = 0; slot < plan->layout.count; slot++) {
        const u32 attr = plan->layout.attrs[slot];
        const rsx_vertex_fetch_attr* fetch = &plan->attr[attr];
        const u32 type = fetch->desc.type, size = fetch->desc.size;
        if (!type || !size) {
            for (u32 i = 0; i < count; i++)
                memcpy(out + (u64)i * ostride + slot * 16u,
                       fetch->default_value, 16);
            continue;
        }
        if (type == RSX_VTX_TYPE_FLOAT && size == 4) {
            RSX_FETCH_LOOP({
#if defined(__aarch64__)
                vst1q_u8((u8*)v, vrev32q_u8(vld1q_u8(src)));
#else
                const u32 a = rsx_be32(src), b = rsx_be32(src + 4),
                          c = rsx_be32(src + 8), d = rsx_be32(src + 12);
                memcpy(&v[0], &a, 4); memcpy(&v[1], &b, 4);
                memcpy(&v[2], &c, 4); memcpy(&v[3], &d, 4);
#endif
            })
        } else if (type == RSX_VTX_TYPE_FLOAT && size == 3) {
            RSX_FETCH_LOOP({
                const u32 a = rsx_be32(src), b = rsx_be32(src + 4),
                          c = rsx_be32(src + 8);
                memcpy(&v[0], &a, 4); memcpy(&v[1], &b, 4);
                memcpy(&v[2], &c, 4); v[3] = 1.0f;
            })
        } else if (type == RSX_VTX_TYPE_FLOAT && size <= 4) {
            RSX_FETCH_LOOP({
                v[0] = v[1] = v[2] = 0.0f; v[3] = 1.0f;
                for (u32 k = 0; k < size; k++) {
                    const u32 w = rsx_be32(src + k * 4u);
                    memcpy(&v[k], &w, 4);
                }
            })
        } else if (type == RSX_VTX_TYPE_CMP32) {
            RSX_FETCH_LOOP({
#if defined(__aarch64__)
                const u32 word = rsx_be32(src);
                const int32x4_t sv = {
                    (s32)(word << 21) >> 21,
                    (s32)(word << 10) >> 21,
                    (s32)word >> 22,
                    1
                };
                const float32x4_t inv = { 1023.0f, 1023.0f, 511.0f, 1.0f };
                vst1q_f32(v, vdivq_f32(vcvtq_f32_s32(sv), inv));
#else
                const u32 word = rsx_be32(src);
                s32 x = (s32)(word & 0x7FF);
                s32 y = (s32)((word >> 11) & 0x7FF);
                s32 z = (s32)((word >> 22) & 0x3FF);
                if (x & 0x400) x -= 0x800;
                if (y & 0x400) y -= 0x800;
                if (z & 0x200) z -= 0x400;
                v[0] = (float)x / 1023.0f;
                v[1] = (float)y / 1023.0f;
                v[2] = (float)z / 511.0f;
                v[3] = 1.0f;
#endif
            })
        } else if (type == RSX_VTX_TYPE_HALF && size == 2) {
            RSX_FETCH_LOOP({
#if defined(__aarch64__)
                u32 raw; memcpy(&raw, src, 4);
                const uint16x4_t hv = vreinterpret_u16_u8(vrev16_u8(vreinterpret_u8_u32(vdup_n_u32(raw))));
                const uint32x4_t h32 = vmovl_u16(hv);
                const uint32x4_t sgn = vshlq_n_u32(vshrq_n_u32(h32, 15), 31);
                const uint32x4_t exp = vandq_u32(vshrq_n_u32(h32, 10), vdupq_n_u32(0x1Fu));
                const uint32x4_t man = vshlq_n_u32(vandq_u32(h32, vdupq_n_u32(0x3FFu)), 13);
                const uint32x4_t en = vorrq_u32(vshlq_n_u32(vaddq_u32(exp, vdupq_n_u32(112u)), 23), man);
                const uint32x4_t ei = vorrq_u32(vdupq_n_u32(0x7F800000u), man);
                const uint32x4_t f = vorrq_u32(sgn, vbicq_u32(vbslq_u32(vceqq_u32(exp, vdupq_n_u32(31u)), ei, en), vceqzq_u32(exp)));
                const uint32x2_t z1 = { 0u, 0x3F800000u };
                vst1q_u32((u32*)v, vcombine_u32(vget_low_u32(f), z1));
#else
                v[0] = rsx_compact_be_f16(src);
                v[1] = rsx_compact_be_f16(src + 2);
                v[2] = 0.0f; v[3] = 1.0f;
#endif
            })
        } else if (type == RSX_VTX_TYPE_HALF && size == 4) {
            RSX_FETCH_LOOP({
#if defined(__aarch64__)
                const uint16x4_t hv = vreinterpret_u16_u8(vrev16_u8(vld1_u8(src)));
                const uint32x4_t h32 = vmovl_u16(hv);
                const uint32x4_t sgn = vshlq_n_u32(vshrq_n_u32(h32, 15), 31);
                const uint32x4_t exp = vandq_u32(vshrq_n_u32(h32, 10), vdupq_n_u32(0x1Fu));
                const uint32x4_t man = vshlq_n_u32(vandq_u32(h32, vdupq_n_u32(0x3FFu)), 13);
                const uint32x4_t en = vorrq_u32(vshlq_n_u32(vaddq_u32(exp, vdupq_n_u32(112u)), 23), man);
                const uint32x4_t ei = vorrq_u32(vdupq_n_u32(0x7F800000u), man);
                vst1q_u32((u32*)v, vorrq_u32(sgn, vbicq_u32(vbslq_u32(vceqq_u32(exp, vdupq_n_u32(31u)), ei, en), vceqzq_u32(exp))));
#else
                v[0] = rsx_compact_be_f16(src);
                v[1] = rsx_compact_be_f16(src + 2);
                v[2] = rsx_compact_be_f16(src + 4);
                v[3] = rsx_compact_be_f16(src + 6);
#endif
            })
        } else if (type == RSX_VTX_TYPE_HALF && size <= 4) {
            RSX_FETCH_LOOP({
                v[0] = v[1] = v[2] = 0.0f; v[3] = 1.0f;
                for (u32 k = 0; k < size; k++)
                    v[k] = rsx_compact_be_f16(src + k * 2u);
            })
        } else if (type == RSX_VTX_TYPE_UNORM8 && size == 4) {
            RSX_FETCH_LOOP({
#if defined(__aarch64__)
                u32 raw; memcpy(&raw, src, 4);
                const uint16x4_t u16v = vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(raw))));
                vst1q_f32(v, vdivq_f32(vcvtq_f32_u32(vmovl_u16(u16v)), vdupq_n_f32(255.0f)));
#else
                v[0] = src[0] / 255.0f; v[1] = src[1] / 255.0f;
                v[2] = src[2] / 255.0f; v[3] = src[3] / 255.0f;
#endif
            })
        } else if (type == RSX_VTX_TYPE_UNORM8 && size <= 4) {
            RSX_FETCH_LOOP({
                v[0] = v[1] = v[2] = 0.0f; v[3] = 1.0f;
                for (u32 k = 0; k < size; k++) v[k] = src[k] / 255.0f;
            })
        } else if (type == RSX_VTX_TYPE_SNORM16 && size == 3) {
            /* inFAMOUS 2's most common attribute (snorm16x3 positions and normals). */
            RSX_FETCH_LOOP({
#if defined(__aarch64__)
                const int32x4_t sv = { (s16)rsx_be16(src), (s16)rsx_be16(src + 2),
                                       (s16)rsx_be16(src + 4), 32767 };
                vst1q_f32(v, vdivq_f32(vcvtq_f32_s32(sv), vdupq_n_f32(32767.0f)));
#else
                v[0] = (s16)rsx_be16(src) / 32767.0f;
                v[1] = (s16)rsx_be16(src + 2) / 32767.0f;
                v[2] = (s16)rsx_be16(src + 4) / 32767.0f;
                v[3] = 1.0f;
#endif
            })
        } else if (type == RSX_VTX_TYPE_SNORM16 && size == 4) {
            RSX_FETCH_LOOP({
#if defined(__aarch64__)
                const int16x4_t hv = vreinterpret_s16_u8(vrev16_u8(vld1_u8(src)));
                vst1q_f32(v, vdivq_f32(vcvtq_f32_s32(vmovl_s16(hv)), vdupq_n_f32(32767.0f)));
#else
                v[0] = (s16)rsx_be16(src) / 32767.0f;
                v[1] = (s16)rsx_be16(src + 2) / 32767.0f;
                v[2] = (s16)rsx_be16(src + 4) / 32767.0f;
                v[3] = (s16)rsx_be16(src + 6) / 32767.0f;
#endif
            })
        } else if (type == RSX_VTX_TYPE_SNORM16 && size <= 4) {
            RSX_FETCH_LOOP({
                v[0] = v[1] = v[2] = 0.0f; v[3] = 1.0f;
                for (u32 k = 0; k < size; k++)
                    v[k] = (s16)rsx_be16(src + k * 2u) / 32767.0f;
            })
        } else if (type == RSX_VTX_TYPE_SINT16 && size == 4) {
            RSX_FETCH_LOOP({
#if defined(__aarch64__)
                const int16x4_t hv = vreinterpret_s16_u8(vrev16_u8(vld1_u8(src)));
                vst1q_f32(v, vcvtq_f32_s32(vmovl_s16(hv)));
#else
                v[0] = (float)(s16)rsx_be16(src);
                v[1] = (float)(s16)rsx_be16(src + 2);
                v[2] = (float)(s16)rsx_be16(src + 4);
                v[3] = (float)(s16)rsx_be16(src + 6);
#endif
            })
        } else if (type == RSX_VTX_TYPE_SINT16 && size <= 4) {
            RSX_FETCH_LOOP({
                v[0] = v[1] = v[2] = 0.0f; v[3] = 1.0f;
                for (u32 k = 0; k < size; k++)
                    v[k] = (float)(s16)rsx_be16(src + k * 2u);
            })
        } else if (type == RSX_VTX_TYPE_UINT8 && size == 4) {
            RSX_FETCH_LOOP({
#if defined(__aarch64__)
                u32 raw; memcpy(&raw, src, 4);
                const uint16x4_t u16v = vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(raw))));
                vst1q_f32(v, vcvtq_f32_u32(vmovl_u16(u16v)));
#else
                v[0] = (float)src[0]; v[1] = (float)src[1];
                v[2] = (float)src[2]; v[3] = (float)src[3];
#endif
            })
        } else if (type == RSX_VTX_TYPE_UINT8 && size <= 4) {
            RSX_FETCH_LOOP({
                v[0] = v[1] = v[2] = 0.0f; v[3] = 1.0f;
                for (u32 k = 0; k < size; k++) v[k] = (float)src[k];
            })
        } else {
            /* Everything else, and any size the decoder clamps: the
             * reference decoder itself, per element. */
            RSX_FETCH_LOOP({
                if (rsx_vertex_decode_element(type, size, src, v)) continue;
                if (attr == 0) return 0;
                memcpy(v, fetch->default_value, 16);
            })
        }
    }
    return 1;
}
#undef RSX_FETCH_LOOP

static u64 rsx_vertex_remap_hash(u64 value)
{
    value ^= value >> 33;
    value *= 0xff51afd7ed558ccdull;
    value ^= value >> 33;
    value *= 0xc4ceb9fe1a85ec53ull;
    value ^= value >> 33;
    return value;
}

/* Largest vertex-id span the direct table takes: 1M entries, 8 MB. A 16-bit
 * index buffer always fits; a span past this goes to the hash table. */
#define RSX_REMAP_DIRECT_MAX (1u << 20)

/* 1 (default): rsx_vertex_remap_build_range scans without an early exit.
 * 0: the scalar scan it replaced (A/B; the engine sets it from
 * PS3RECOMP_ENG_REMAP_FAST). */
int rsx_vertex_remap_range_fast = 1;

int rsx_vertex_remap_build_range(
    rsx_vertex_remap* remap, rsx_vertex_ref* refs, u32 count,
    u32* out_count)
{
    if (!remap || !refs || !count || !out_count)
        return 0;
    const u32 base = refs[0].base_index;
    u32 lo = refs[0].vertex_id, hi = lo;
    if (rsx_vertex_remap_range_fast) {
        /* One pass with no exit in it, so it vectorises (the early return on
         * a second base index kept it scalar: 4.3% of the RSX thread in
         * inFAMOUS for this function). A mixed base is found at the end
         * instead; the verdict and everything written are the same. */
        u32 mixed = 0;
        for (u32 i = 1; i < count; i++) {
            const u32 v = refs[i].vertex_id;
            mixed |= refs[i].base_index ^ base;
            lo = v < lo ? v : lo;
            hi = v > hi ? v : hi;
        }
        if (mixed) return 0;
    } else for (u32 i = 1; i < count; i++) {
        const u32 v = refs[i].vertex_id;
        if (refs[i].base_index != base) return 0;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }
    const u64 span = (u64)hi - lo + 1u;
    if (span > count)
        return 0;
    if (count > remap->occurrence_capacity) {
        u32* occurrences = (u32*)realloc(
            remap->occurrence_to_unique, (size_t)count * sizeof(u32));
        if (!occurrences)
            return 0;
        remap->occurrence_to_unique = occurrences;
        remap->occurrence_capacity = count;
    }
    u32* map = remap->occurrence_to_unique;
    for (u32 i = 0; i < count; i++)
        map[i] = refs[i].vertex_id - lo;
    for (u32 i = 0; i < (u32)span; i++) {
        refs[i].vertex_id = lo + i;
        refs[i].base_index = base;
    }
    *out_count = (u32)span;
    return 1;
}

static int rsx_vertex_remap_build_impl(
    rsx_vertex_remap* remap, rsx_vertex_ref* refs, u32 count,
    u32* unique_count, int allow_direct);

int rsx_vertex_remap_build(
    rsx_vertex_remap* remap, rsx_vertex_ref* refs, u32 count,
    u32* unique_count)
{
    return rsx_vertex_remap_build_impl(remap, refs, count, unique_count, 1);
}

int rsx_vertex_remap_build_hashed(
    rsx_vertex_remap* remap, rsx_vertex_ref* refs, u32 count,
    u32* unique_count)
{
    return rsx_vertex_remap_build_impl(remap, refs, count, unique_count, 0);
}

/* First-use order, as the hash path assigns it: the k-th distinct reference
 * met becomes unique k and refs[k]. */
static int rsx_vertex_remap_direct(
    rsx_vertex_remap* remap, rsx_vertex_ref* refs, u32 count,
    u32* unique_count, u32 lo, u32 span)
{
    if (span > remap->direct_capacity) {
        u32 cap = remap->direct_capacity ? remap->direct_capacity : 4096u;
        while (cap < span) cap *= 2u;
        u32* tag = (u32*)realloc(remap->direct_tag, (size_t)cap * sizeof(u32));
        if (!tag) return 0;
        remap->direct_tag = tag;
        u32* val = (u32*)realloc(remap->direct_value, (size_t)cap * sizeof(u32));
        if (!val) return 0;
        remap->direct_value = val;
        memset(remap->direct_tag, 0, (size_t)cap * sizeof(u32));
        remap->direct_capacity = cap;
        remap->direct_generation = 0;
    }
    if (++remap->direct_generation == 0) {
        memset(remap->direct_tag, 0,
               (size_t)remap->direct_capacity * sizeof(u32));
        remap->direct_generation = 1u;
    }
    const u32 gen = remap->direct_generation;
    u32* tag = remap->direct_tag;
    u32* val = remap->direct_value;
    u32* map = remap->occurrence_to_unique;
    u32 unique = 0;
    for (u32 occurrence = 0; occurrence < count; occurrence++) {
        const rsx_vertex_ref ref = refs[occurrence];
        const u32 k = ref.vertex_id - lo;
        if (tag[k] != gen) {
            tag[k] = gen;
            val[k] = unique;
            refs[unique] = ref;
            map[occurrence] = unique++;
        } else {
            map[occurrence] = val[k];
        }
    }
    *unique_count = unique;
    return 1;
}

static int rsx_vertex_remap_build_impl(
    rsx_vertex_remap* remap, rsx_vertex_ref* refs, u32 count,
    u32* unique_count, int allow_direct)
{
    if (!remap || (!refs && count) || !unique_count)
        return 0;
    *unique_count = count;
    if (!count)
        return 1;

    if (count > remap->occurrence_capacity) {
        u32* occurrences = (u32*)realloc(
            remap->occurrence_to_unique, (size_t)count * sizeof(u32));
        if (!occurrences)
            return 0;
        remap->occurrence_to_unique = occurrences;
        remap->occurrence_capacity = count;
    }

    if (allow_direct) {
        const u32 base = refs[0].base_index;
        u32 lo = refs[0].vertex_id, hi = lo;
        int same_base = 1;
        for (u32 i = 1; i < count; i++) {
            const u32 v = refs[i].vertex_id;
            if (v < lo) lo = v;
            if (v > hi) hi = v;
            same_base &= refs[i].base_index == base;
        }
        if (same_base && hi - lo < RSX_REMAP_DIRECT_MAX)
            return rsx_vertex_remap_direct(remap, refs, count, unique_count,
                                           lo, hi - lo + 1u);
    }

    if (count > UINT_MAX / 2u)
        return 0;
    u32 slot_capacity = 16u;
    const u32 required_slots = count * 2u;
    while (slot_capacity < required_slots) {
        if (slot_capacity > UINT_MAX / 2u)
            return 0;
        slot_capacity *= 2u;
    }
    if (slot_capacity > remap->slot_capacity) {
        rsx_vertex_remap_slot* slots = (rsx_vertex_remap_slot*)realloc(
            remap->slots, (size_t)slot_capacity * sizeof(*slots));
        if (!slots)
            return 0;
        remap->slots = slots;
        remap->slot_capacity = slot_capacity;
        memset(remap->slots, 0,
               (size_t)remap->slot_capacity * sizeof(*remap->slots));
        remap->generation = 1u;
    } else {
        remap->generation++;
        if (!remap->generation) {
            memset(remap->slots, 0,
                   (size_t)remap->slot_capacity * sizeof(*remap->slots));
            remap->generation = 1u;
        }
    }

    u32 unique = 0;
    const u32 mask = remap->slot_capacity - 1u;
    for (u32 occurrence = 0; occurrence < count; occurrence++) {
        const rsx_vertex_ref ref = refs[occurrence];
        const u64 key = ((u64)ref.base_index << 32) | ref.vertex_id;
        u32 slot_index = (u32)rsx_vertex_remap_hash(key) & mask;
        for (;;) {
            rsx_vertex_remap_slot* slot = &remap->slots[slot_index];
            if (slot->generation != remap->generation) {
                slot->key = key;
                slot->value = unique;
                slot->generation = remap->generation;
                refs[unique] = ref;
                remap->occurrence_to_unique[occurrence] = unique;
                unique++;
                break;
            }
            if (slot->key == key) {
                remap->occurrence_to_unique[occurrence] = slot->value;
                break;
            }
            slot_index = (slot_index + 1u) & mask;
        }
    }
    *unique_count = unique;
    return 1;
}

u32 rsx_vertex_remap_index(
    const rsx_vertex_remap* remap, u32 occurrence)
{
    return remap && occurrence < remap->occurrence_capacity
        ? remap->occurrence_to_unique[occurrence] : occurrence;
}

void rsx_vertex_remap_destroy(rsx_vertex_remap* remap)
{
    if (!remap)
        return;
    free(remap->occurrence_to_unique);
    free(remap->slots);
    free(remap->direct_tag);
    free(remap->direct_value);
    memset(remap, 0, sizeof(*remap));
}

int rsx_vertex_topology_plan(
    u32 primitive, int refs_remapped, int* indexed)
{
    if (!indexed)
        return 0;
    switch (primitive) {
    case RSX_PRIMITIVE_TRIANGLES:
        *indexed = refs_remapped != 0;
        return 1;
    case RSX_PRIMITIVE_TRIANGLE_STRIP:
    case RSX_PRIMITIVE_TRIANGLE_FAN:
    case RSX_PRIMITIVE_QUADS:
        *indexed = 1;
        return 1;
    default:
        *indexed = 0;
        return 0;
    }
}
