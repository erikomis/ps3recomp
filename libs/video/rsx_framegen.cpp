/*
 * ps3recomp - the C face of ZeroFG for the Vulkan backend. See rsx_framegen.h.
 */
#include "rsx_framegen.h"

#include <memory>
#include <new>

#include "zerofg/zerofg.h"

struct rsx_framegen {
    std::unique_ptr<zerofg::Interpolator> zfg;
};

namespace {

zerofg::Image to_zfg(const rsx_fg_image& in)
{
    zerofg::Image o;
    o.image = in.image;
    o.view = in.view;
    o.layout = in.layout;
    o.format = in.format;
    o.width = in.width;
    o.height = in.height;
    o.usage = in.usage;
    /* The backend makes every image it passes here itself: 2D, one level,
     * one layer, optimal tiling (vk_create_image). */
    o.tiling = VK_IMAGE_TILING_OPTIMAL;
    o.create_flags = in.create_flags;
    o.view_type = VK_IMAGE_VIEW_TYPE_2D;
    o.creation_facts_known = true;
    o.sequence = in.sequence;
    return o;
}

}  // namespace

extern "C" rsx_framegen* rsx_framegen_open(VkInstance instance, VkPhysicalDevice phys, VkDevice device,
                                           PFN_vkGetInstanceProcAddr gipa, const rsx_fg_caps* caps,
                                           uint32_t contexts, uint32_t width, uint32_t height,
                                           VkFormat input_format, VkFormat output_format,
                                           int force_compat, int* status, int* compat)
{
    if (status) *status = RSX_FG_INVALID;
    if (compat) *compat = 0;
    if (!caps) return nullptr;
    zerofg::CreateInfo info;
    info.vulkan.instance = instance;
    info.vulkan.physical_device = phys;
    info.vulkan.device = device;
    info.vulkan.get_instance_proc_addr = gipa;
    info.mode = zerofg::Mode::kReallyZero;
    info.frame_context_count = contexts;
    zerofg::Capabilities& c = info.capabilities;
    c.effective_api_version = caps->api_version;
    c.synchronization2_enabled = caps->synchronization2 != 0;
    c.shader_storage_image_extended_formats_enabled = caps->storage_ext_formats != 0;
    c.shader_float16_supported = c.shader_float16_enabled = caps->shader_float16 != 0;
    c.subgroup_size = caps->subgroup_size;
    c.subgroup_min_size = caps->subgroup_min;
    c.subgroup_max_size = caps->subgroup_max;
    c.subgroup_supported_operations = caps->subgroup_ops;
    c.subgroup_supported_stages = caps->subgroup_stages;

    static const zerofg::Backend tries[2] = { zerofg::Backend::kAuto, zerofg::Backend::kCompat };
    for (int t = force_compat ? 1 : 0; t < 2; t++) {
        info.backend = tries[t];
        zerofg::Status st = zerofg::Status::kSuccess;
        std::unique_ptr<zerofg::Interpolator> zfg = zerofg::Interpolator::Create(info, &st);
        if (zfg) st = zfg->Resize(width, height, input_format, output_format);
        if (status) *status = static_cast<int>(st);
        if (!zfg || st != zerofg::Status::kSuccess) continue;
        rsx_framegen* fg = new (std::nothrow) rsx_framegen;
        if (!fg) { if (status) *status = RSX_FG_NO_MEMORY; return nullptr; }
        fg->zfg = std::move(zfg);
        if (compat) *compat = t;
        return fg;
    }
    return nullptr;
}

extern "C" int rsx_framegen_interpolate(rsx_framegen* fg, VkCommandBuffer cb, uint32_t context,
                                        const rsx_fg_image* prev, const rsx_fg_image* cur,
                                        float phase, const rsx_fg_image* out)
{
    if (!fg || !fg->zfg || !prev || !cur || !out) return RSX_FG_INVALID;
    return static_cast<int>(fg->zfg->Interpolate(cb, context, to_zfg(*prev), to_zfg(*cur), phase,
                                                 to_zfg(*out)));
}

extern "C" void rsx_framegen_close(rsx_framegen* fg)
{
    delete fg;
}

extern "C" const char* rsx_framegen_status_name(int status)
{
    switch (status) {
    case RSX_FG_OK:           return "success";
    case RSX_FG_INVALID:      return "invalid argument";
    case RSX_FG_UNSUPPORTED:  return "unsupported";
    case RSX_FG_NO_MEMORY:    return "out of memory";
    case RSX_FG_VULKAN_ERROR: return "Vulkan error";
    default:                  return "?";
    }
}
