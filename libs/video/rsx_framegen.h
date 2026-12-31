/*
 * ps3recomp - frame generation (PS3_FRAMEGEN) for the Vulkan backend: a C
 * face for ZeroFG (third_party/zerofg, Apache-2.0), whose API is C++.
 *
 * ZeroFG only records compute work into a command buffer it is given: it
 * never submits, waits or presents. The pacing, the threads, the images and
 * the synchronisation are the backend's (rsx_vk_framegen.h).
 *
 * Built when CMake's PS3RECOMP_FRAMEGEN is on (the default with the Vulkan
 * backend), which defines PS3RECOMP_HAVE_FRAMEGEN for the backend.
 */
#ifndef RSX_FRAMEGEN_H
#define RSX_FRAMEGEN_H

#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

/* What the logical device has enabled (ZeroFG's Capabilities, the fields
 * INTEGRATION.md section 2 asks for). */
typedef struct rsx_fg_caps {
    uint32_t api_version;            /* effective: min(instance, device) */
    int      synchronization2;       /* VkPhysicalDeviceVulkan13Features, enabled */
    int      storage_ext_formats;    /* shaderStorageImageExtendedFormats, enabled */
    int      shader_float16;         /* VkPhysicalDeviceVulkan12Features, enabled (optional) */
    uint32_t subgroup_size, subgroup_min, subgroup_max;
    uint32_t subgroup_ops;           /* VkSubgroupFeatureFlags */
    uint32_t subgroup_stages;        /* VkShaderStageFlags */
} rsx_fg_caps;

/* One image as ZeroFG sees it. */
typedef struct rsx_fg_image {
    VkImage           image;
    VkImageView       view;
    VkImageLayout     layout;        /* when the recorded work runs */
    VkFormat          format;
    uint32_t          width, height;
    VkImageUsageFlags usage;
    VkImageCreateFlags create_flags; /* as created (vk_image_flags: MUTABLE_FORMAT with VK_NO_UBWC=1) */
    uint64_t          sequence;      /* the real frame's number, strictly increasing; 0 = unknown */
} rsx_fg_image;

typedef struct rsx_framegen rsx_framegen;

/* ZeroFG's Status values. */
enum { RSX_FG_OK = 0, RSX_FG_INVALID, RSX_FG_UNSUPPORTED, RSX_FG_NO_MEMORY, RSX_FG_VULKAN_ERROR };

/* Create the interpolator and size it for width x height (Create + Resize).
 * With the automatic backend first, then once more with the portable one
 * (Backend::kCompat) if either step fails, as INTEGRATION.md asks; only the
 * portable one with force_compat. NULL on failure, *status says why (the
 * last attempt's); *compat says which backend succeeded. contexts: ZeroFG's
 * frame_context_count (1..8). */
rsx_framegen* rsx_framegen_open(VkInstance instance, VkPhysicalDevice phys, VkDevice device,
                                PFN_vkGetInstanceProcAddr gipa, const rsx_fg_caps* caps,
                                uint32_t contexts, uint32_t width, uint32_t height,
                                VkFormat input_format, VkFormat output_format,
                                int force_compat, int* status, int* compat);

/* Record a generated frame between prev (phase 0) and cur (phase 1) into
 * out. 0 < phase < 1. context: 0..contexts-1, not reused until the GPU has
 * finished the submission that last used it. Not thread-safe: one thread. */
int rsx_framegen_interpolate(rsx_framegen* fg, VkCommandBuffer cb, uint32_t context,
                             const rsx_fg_image* prev, const rsx_fg_image* cur,
                             float phase, const rsx_fg_image* out);

/* Nothing that used it may still be running on the GPU. */
void rsx_framegen_close(rsx_framegen* fg);

const char* rsx_framegen_status_name(int status);

#ifdef __cplusplus
}
#endif
#endif /* RSX_FRAMEGEN_H */
