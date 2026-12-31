/*
 * ps3recomp - Vulkan RSX Backend. See rsx_vulkan_backend.h.
 *
 * The file, in order:
 *   loader and device      libvulkan by dlopen, Vulkan 1.0 entry points only;
 *                          device choice, BC textures when the device has them
 *   memory, images, submit helpers
 *   vtable fallback path   the null backend's fixed-function contract:
 *                          position = attribute 0, flat colour = attribute 3
 *                          of each triangle's first vertex, texcoord0 =
 *                          attribute 8, fetched and expanded through the
 *                          shared rsx_fetch_attrib(); unit 0 decoded through
 *                          rsx_texture_decode(); depth test, no blend/stencil
 *   vtable guest programs  the same path running the decompilers' HLSL, with
 *                          whole mip chains and per-unit samplers
 *   optional window        SDL2 + swapchain; a present blits the frame into it
 *   draw engine backend    rsx_draw_backend: targets, clears, present and
 *                          readback (E1), pipelines and draws (E2), textures,
 *                          surface views and samplers (E3), depth snapshots
 *                          (E4) -- the stage names in the commit history
 *   public entry points    init picks the path, shutdown undoes everything
 *
 * Deliberately synchronous: every clear, draw and present is one one-shot
 * command buffer, submitted and waited on. Slow and trivially correct; it is
 * what lets the engine's submit_and_wait and staging reuse cost nothing, and
 * batching is the first thing to change once correctness is settled.
 *
 * Images stay in VK_IMAGE_LAYOUT_GENERAL for their whole life: legal for
 * transfers, sampling and as attachments, so there is no layout bookkeeping.
 *
 * Shaders: libs/video/vulkan/rsx_vk_fallback.{vert,frag}, embedded as SPIR-V.
 * Regenerate after editing them with:
 *   glslangValidator -V --target-env vulkan1.0 --vn rsx_vk_fallback_vert_spv \
 *       -o rsx_vk_fallback_vert.spv.h rsx_vk_fallback.vert
 *   glslangValidator -V --target-env vulkan1.0 --vn rsx_vk_fallback_frag_spv \
 *       -o rsx_vk_fallback_frag.spv.h rsx_vk_fallback.frag
 * then `expand -t 4` both outputs: glslang indents with tabs, the project
 * with spaces.
 */

#if !defined(_WIN32) || defined(PS3RECOMP_RSX_VULKAN)

#define VK_NO_PROTOTYPES
#ifdef _WIN32
/* Windows (opt-in): a Win32 window with VK_KHR_win32_surface instead of SDL,
 * and vulkan-1.dll loaded at run time like libvulkan elsewhere. */
#define VK_USE_PLATFORM_WIN32_KHR
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#include <vulkan/vulkan.h>

#include "rsx_vulkan_backend.h"
#include "rsx_ab.h"   /* PS3RECOMP_AB_PERIOD: [RSX FPS] lines carry ab=1/0/- */
#include "rsx_vk_img_pool.h"   /* VK_IMG_POOL */

#include "rsx_tex_filter.h"
#include "rsx_vertex_fetch.h"
#include "rsx_texture_layout.h"
#include "rsx_vp_decompiler.h"
#include "rsx_fp_decompiler.h"
#include "rsx_shader_spirv.h"
#include "rsx_draw_engine.h"
#include "metal_frame_rate.h"   /* portable bounded present-rate statistics */
#include "rsx_present_thread.h"
#include "rsx_vk_dc_bloom.h"      /* VK_DC_BLOOM */
#include "../../include/ps3emu/ps3_ftrace.h"   /* PS3_FTRACE: GPU fence waits */
#include "vulkan/rsx_vk_fallback_vert.spv.h"
#include "vulkan/rsx_vk_fallback_frag.spv.h"
#include "vulkan/rsx_vk_smaa_src.h"          /* kSmaaSrc: SMAA.hlsl as a string */
#include "../../third_party/smaa/AreaTex.h"
#include "../../third_party/smaa/SearchTex.h"

/* The draw engine this backend serves. The Resistance engine carries the
 * depth clamp and the depth-bounds test in the render state and has the
 * rect clears, copies, occlusion queries and depth readback below; the
 * inFAMOUS engine (RSX_BE_INFAMOUS_ENGINE, rsx_draw_engine.h) has none of
 * those ops, and its depth clamp comes per draw (set_depth_clamp ->
 * vk_eng_set_depth_clamp: a second set of pipeline variants, since
 * depthClampEnable is pipeline state here). */
#ifdef RSX_BE_INFAMOUS_ENGINE
#define VK_RS_DEPTH_CLAMP(rs)  ((void)(rs), 0)
#define VK_RS_DEPTH_BOUNDS(rs) ((void)(rs), 0)
#else
#define VK_RS_DEPTH_CLAMP(rs)  ((rs)->depth_clamp)
#define VK_RS_DEPTH_BOUNDS(rs) ((rs)->depth_bounds_test)
#endif

/* SDL2 is already required off Windows (cellPad, cellAudio); here it only
 * opens the optional window. Same include style as those two. Windows opens
 * a plain Win32 window instead. */
#ifndef _WIN32
#include <SDL2/SDL.h>
#include <SDL2/SDL_vulkan.h>
#include <dlfcn.h>
#if defined(__ANDROID__) || defined(__linux__)
#include <sys/resource.h>
#endif
#endif
#include "rsx_vk_thread.h"
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------------------
 * Run-time loaded entry points (Vulkan 1.0 core only)
 * -------------------------------------------------------------------------*/
#define VK_GLOBAL_FNS(X) X(vkCreateInstance)
#define VK_INSTANCE_FNS(X) \
    X(vkDestroyInstance) X(vkEnumeratePhysicalDevices) \
    X(vkGetPhysicalDeviceProperties) X(vkGetPhysicalDeviceQueueFamilyProperties) \
    X(vkGetPhysicalDeviceMemoryProperties) X(vkGetPhysicalDeviceFormatProperties) \
    X(vkGetPhysicalDeviceFeatures) \
    X(vkCreateDevice) X(vkGetDeviceProcAddr) X(vkEnumerateDeviceExtensionProperties)
#define VK_DEVICE_FNS(X) \
    X(vkDestroyDevice) X(vkGetDeviceQueue) X(vkDeviceWaitIdle) \
    X(vkCreateImage) X(vkDestroyImage) X(vkGetImageMemoryRequirements) X(vkBindImageMemory) \
    X(vkCreateImageView) X(vkDestroyImageView) \
    X(vkCreateBuffer) X(vkDestroyBuffer) X(vkGetBufferMemoryRequirements) X(vkBindBufferMemory) \
    X(vkAllocateMemory) X(vkFreeMemory) X(vkMapMemory) X(vkUnmapMemory) \
    X(vkInvalidateMappedMemoryRanges) \
    X(vkCreateCommandPool) X(vkDestroyCommandPool) X(vkAllocateCommandBuffers) X(vkFreeCommandBuffers) \
    X(vkBeginCommandBuffer) X(vkEndCommandBuffer) X(vkResetCommandBuffer) \
    X(vkCreateFence) X(vkDestroyFence) X(vkWaitForFences) X(vkResetFences) X(vkGetFenceStatus) X(vkQueueSubmit) \
    X(vkCreateRenderPass) X(vkDestroyRenderPass) X(vkCreateFramebuffer) X(vkDestroyFramebuffer) \
    X(vkCreateShaderModule) X(vkDestroyShaderModule) \
    X(vkCreateDescriptorSetLayout) X(vkDestroyDescriptorSetLayout) \
    X(vkCreateDescriptorPool) X(vkDestroyDescriptorPool) \
    X(vkAllocateDescriptorSets) X(vkUpdateDescriptorSets) X(vkResetDescriptorPool) \
    X(vkCreatePipelineLayout) X(vkDestroyPipelineLayout) \
    X(vkCreateGraphicsPipelines) X(vkDestroyPipeline) \
    X(vkCreatePipelineCache) X(vkDestroyPipelineCache) X(vkGetPipelineCacheData) \
    X(vkCreateSampler) X(vkDestroySampler) \
    X(vkCmdPipelineBarrier) X(vkCmdClearColorImage) X(vkCmdClearDepthStencilImage) X(vkCmdClearAttachments) \
    X(vkCmdCopyImageToBuffer) X(vkCmdCopyBufferToImage) X(vkCmdCopyImage) \
    X(vkCmdBeginRenderPass) X(vkCmdEndRenderPass) X(vkCmdBindPipeline) \
    X(vkCmdBindVertexBuffers) X(vkCmdBindDescriptorSets) X(vkCmdPushConstants) \
    X(vkCmdSetViewport) X(vkCmdSetScissor) X(vkCmdDraw) \
    X(vkCmdSetStencilReference) X(vkCmdSetDepthBounds) X(vkCmdSetDepthBias) X(vkCmdSetBlendConstants) \
    X(vkCmdBindIndexBuffer) X(vkCmdDrawIndexed) \
    X(vkCreateSemaphore) X(vkDestroySemaphore) X(vkCmdBlitImage) \
    X(vkCreateQueryPool) X(vkDestroyQueryPool) X(vkCmdResetQueryPool) X(vkCmdWriteTimestamp) \
    X(vkGetQueryPoolResults)
/* Window-system entry points, loaded only when a window was requested, so a
 * headless run never depends on a driver that can present. */
#define VK_WSI_INSTANCE_FNS(X) \
    X(vkDestroySurfaceKHR) X(vkGetPhysicalDeviceSurfaceSupportKHR) \
    X(vkGetPhysicalDeviceSurfaceCapabilitiesKHR) X(vkGetPhysicalDeviceSurfaceFormatsKHR) \
    X(vkGetPhysicalDeviceSurfacePresentModesKHR)
#define VK_WSI_DEVICE_FNS(X) \
    X(vkCreateSwapchainKHR) X(vkDestroySwapchainKHR) X(vkGetSwapchainImagesKHR) \
    X(vkAcquireNextImageKHR) X(vkQueuePresentKHR)

#define VK_DECLARE(name) static PFN_##name p##name;
static PFN_vkGetInstanceProcAddr pvkGetInstanceProcAddr;
VK_GLOBAL_FNS(VK_DECLARE)
VK_INSTANCE_FNS(VK_DECLARE)
VK_DEVICE_FNS(VK_DECLARE)
VK_WSI_INSTANCE_FNS(VK_DECLARE)
VK_WSI_DEVICE_FNS(VK_DECLARE)

/* ---------------------------------------------------------------------------
 * Backend state
 * -------------------------------------------------------------------------*/
typedef struct vk_vertex {
    float pos[4];
    float col[4];
    float uv[2];
} vk_vertex;

typedef struct vk_buffer {
    VkBuffer       buf;
    VkDeviceMemory mem;
    void*          ptr;
    VkDeviceSize   size;
    int            coherent;
} vk_buffer;

typedef struct vk_image {
    VkImage        img;
    VkDeviceMemory mem;
    VkImageView    view;
    /* VK_IMG_POOL: set when the image may go back to the pool (vk_ip_*):
     * what it was created with and its memory's size. */
    vkip_key       pk;
    VkDeviceSize   pk_size;
    u8             pk_on;
} vk_image;

#define VK_SAMPLER_CACHE 32
#define VK_PIPELINE_SLOTS (2 * 2 * 8)   /* ztest x zwrite x compare op */

typedef struct vk_state {
    void*            lib;
    VkInstance       instance;
    VkPhysicalDevice phys;
    VkDevice         device;
    VkQueue          queue;
    u32              queue_family;
    VkPhysicalDeviceMemoryProperties memprops;

    u32              width, height;
    vk_image         color;           /* R8G8B8A8_UNORM                 */
    vk_image         depth;           /* D32_SFLOAT or fallback         */
    VkFormat         depth_format;
    VkImageAspectFlags depth_aspect;  /* DEPTH, plus STENCIL if it has one  */

    VkRenderPass     render_pass;
    VkFramebuffer    framebuffer;
    VkShaderModule   vs, fs;
    VkDescriptorSetLayout set_layout;
    VkDescriptorPool desc_pool;
    VkDescriptorSet  desc_set;
    VkPipelineLayout pipe_layout;
    VkPipeline       pipelines[VK_PIPELINE_SLOTS];
    VkSampler        sampler;
    VkSampler        sampler_linear_clamp;   /* engine fallback when its sampler table is full */

    vk_image         dummy;           /* 1x1 magenta: "nothing bound"    */
    vk_image         tex[RSX_MAX_TEXTURES];   /* decoded guest textures  */
    int              tex_ready[RSX_MAX_TEXTURES];
    /* Guest path only: each unit's sampler, built from its wrap, filter and
     * LOD registers (the fallback path keeps `sampler`, the null backend's
     * nearest + repeat). Cached by register value; VK_NULL_HANDLE = use
     * `sampler`. */
    VkSampler        tex_sampler[RSX_MAX_TEXTURES];
    struct { u64 key; VkSampler s; } samp_cache[VK_SAMPLER_CACHE];
    u32              samp_count;

    vk_buffer        vertices;        /* expanded triangle list          */
    vk_vertex*       cpu_verts;
    size_t           cpu_cap, cpu_count;

    vk_buffer        readback;
    VkCommandPool    pool;
    VkCommandBuffer  cmd;
    VkFence          fence;

    /* A present records and submits on its own pool, command buffer and
     * fences, so its second half can run on a host thread of its own while
     * the FIFO walker records the next frame (rsx_vulkan_backend.h,
     * present_begin/_finish). The queue is shared, and Vulkan wants every
     * vkQueueSubmit / vkQueuePresentKHR / vkDeviceWaitIdle on it externally
     * synchronised: queue_mu. present_mu keeps the present's own objects to
     * one present at a time, which matters when a flip in the command stream
     * presents on the walker's thread while a host thread finishes the last. */
    VkCommandPool    present_pool;
    /* A small ring, so a direct present (PS3RECOMP_VK_DIRECT_PRESENT=1) never
     * waits for the one before it: a slot is reused only once its fence has
     * signalled. A read-back present uses the same ring. */
#define VK_PRESENT_SLOTS 3
    VkCommandBuffer  present_cmds[VK_PRESENT_SLOTS];
    VkFence          present_fences[VK_PRESENT_SLOTS];
    VkSemaphore      present_acquire[VK_PRESENT_SLOTS]; /* direct window presents */
    int              present_busy[VK_PRESENT_SLOTS];    /* submitted, not yet waited */
    u32              present_slot;    /* the slot the last present used        */
    VkCommandBuffer  present_cmd;     /* = present_cmds[present_slot]          */
    VkFence          present_fence;   /* = present_fences[present_slot]        */
    VkFence          window_fence;    /* the blit into the swapchain image     */
    int              present_inflight;/* a read-back present awaiting completion */
    u64              present_direct, present_readback_count;
    int              present_split;   /* inside rsx_vulkan_backend_present_begin */
    int              present_order;   /* the walker's next command buffer waits */
    pthread_mutex_t  queue_mu;
    pthread_mutex_t  present_mu;

    /* Optional window (PS3RECOMP_VK_WINDOW=1). Rendering stays offscreen
     * either way -- readback and the tests are unchanged -- and a present
     * additionally blits the frame into the window's swapchain. */
    int              eng_active;      /* the register-file engine drives us */
    int              bc_ok;           /* textureCompressionBC enabled       */
    int              depth_bounds_ok; /* depthBounds enabled                */
    int              depth_clamp_ok;  /* depthClamp enabled                 */
    int              indep_blend_ok;  /* independentBlend: per-target MRT state */
    int              roaa_ok;         /* rasterization-order colour attachment access enabled (vk_fbf_mode) */
    u32              max_dim;         /* maxImageDimension2D of the device  */
    int              windowed;
#ifdef _WIN32
    HWND             window;
    int              window_closed;   /* WM_CLOSE or Esc */
    int              fullscreen;      /* borderless, F11 or Alt+Enter */
    WINDOWPLACEMENT  restore;         /* the windowed placement to go back to */
#else
    SDL_Window*      window;
#endif
    const char*      inst_exts[16];
    u32              inst_ext_count;
    VkSurfaceKHR     surface;
    VkSwapchainKHR   swapchain;
    VkExtent2D       sc_extent;
    u32              sc_count;
    VkImage          sc_images[8];
    VkSemaphore      sc_done[8];      /* per image: the present waits on it */
    VkSemaphore      sem_acquire;
    double           hold_seconds;

    const rsx_state* state;           /* live RSX state, for draws       */
    u32              clear_argb;
    u32              last_center;
    u32              presented;
    const char*      dump_path;
    u32              dump_every;       /* write every nth presented frame */
    /* PS3RECOMP_VK_FPS=1: once a second, guest presents and window present
     * calls. Window times are host clock readings when vkQueuePresentKHR
     * returns, not compositor presentation timestamps. present_mu held. */
    int              fps_on;
    MetalFrameRate   fps;
} vk_state;

static vk_state s_vk;

#define VK_LOG(...)  fprintf(stderr, "[RSX vulkan] " __VA_ARGS__)

/* ---- framebuffer fetch (rsx_draw_backend.fbfetch; from the inFAMOUS 1 port) --
 * A read-modify-write draw (a decal blending by hand) samples the colour
 * target it writes. The engine hands it a copy of the whole target taken just
 * before the draw (vk_eng_color_snapshot): ~130 copies a frame at inFAMOUS
 * 2's pier, each one ending the open render pass (an Adreno store and reload
 * of every attachment). When the pixel program reads the target at the
 * fragment's own pixel the engine rewrites it to a SubpassInput
 * (rsx_fp_apply_fbfetch) and this backend binds the colour attachment as an
 * input attachment of the same subpass, in layout GENERAL: no copy, and the
 * pass stays open.
 *
 * Reads see earlier draws' writes either through
 * VK_EXT/ARM_rasterization_order_attachment_access when the device has it
 * (no command between draws), or through the standard Vulkan 1.0 route: a
 * BY_REGION subpass self-dependency and a pipeline barrier before each
 * fetching draw.
 *
 * VK_FBFETCH: unset or 0 off (the engine keeps the copies, nothing below is
 * created and every pass is as before); 1 on, and a (format, target count)
 * class of render passes carries the input attachment references for good
 * once a fetching pipeline is built for it, so fetching and ordinary draws
 * share one pass; 2 on, with only the fetching pipelines in such passes (a
 * pass break where they alternate with ordinary draws, but ordinary passes
 * keep COLOR_ATTACHMENT_OPTIMAL). Read once.
 * VK_FBFETCH_RASTER_ORDER=0: the barrier route even where the extension is. */
#define VK_ROAA_EXT_NAME      "VK_EXT_rasterization_order_attachment_access"
#define VK_ROAA_ARM_NAME      "VK_ARM_rasterization_order_attachment_access"
#define VK_ROAA_FEATURES_TYPE ((VkStructureType)1000342000)
#define VK_ROAA_BLEND_FLAG    0x00000001u   /* VK_PIPELINE_COLOR_BLEND_STATE_CREATE_RASTERIZATION_ORDER_ATTACHMENT_ACCESS_BIT_EXT */
#define VK_ROAA_SUBPASS_FLAG  0x00000010u   /* VK_SUBPASS_DESCRIPTION_RASTERIZATION_ORDER_ATTACHMENT_COLOR_ACCESS_BIT_EXT */
typedef struct { VkStructureType sType; void* pNext; VkBool32 color, depth, stencil; } vk_roaa_features;
static int vk_fbf_mode(void)
{
#ifdef RSX_BE_INFAMOUS_ENGINE
    static int mode = -1;
    if (mode < 0) {
        const char* e = getenv("VK_FBFETCH");
        mode = (e && *e) ? atoi(e) : 0;
        if (mode < 0 || mode > 2) mode = 0;
    }
    return mode;
#else
    return 0;   /* only the inFAMOUS engine asks (rsx_draw_backend.fbfetch) */
#endif
}
static int vk_fbf_raster_order_wanted(void)
{
    const char* e = getenv("VK_FBFETCH_RASTER_ORDER");
    return vk_fbf_mode() && !(e && e[0] == '0');
}
#define VK_CHECK(call, what)                                               \
    do { VkResult r_ = (call);                                             \
         if (r_ != VK_SUCCESS) {                                           \
             VK_LOG("%s failed (VkResult %d)\n", (what), (int)r_);         \
             return -1; } } while (0)

/* ---------------------------------------------------------------------------
 * Loading
 * -------------------------------------------------------------------------*/
#ifdef _WIN32
static int vk_load_library(void)
{
    s_vk.lib = (void*)LoadLibraryA("vulkan-1.dll");
    if (!s_vk.lib) {
        VK_LOG("no Vulkan loader found (LoadLibrary vulkan-1.dll: error %lu)\n", GetLastError());
        return -1;
    }
    FARPROC entry = GetProcAddress((HMODULE)s_vk.lib, "vkGetInstanceProcAddr");
    memcpy(&pvkGetInstanceProcAddr, &entry, sizeof entry);
    if (!pvkGetInstanceProcAddr) { VK_LOG("vulkan-1.dll has no vkGetInstanceProcAddr\n"); return -1; }
#define LOAD_G(name) \
    if (!(p##name = (PFN_##name)pvkGetInstanceProcAddr(VK_NULL_HANDLE, #name))) \
        { VK_LOG("missing global function " #name "\n"); return -1; }
    VK_GLOBAL_FNS(LOAD_G)
#undef LOAD_G
    return 0;
}
#else
static int vk_load_library(void)
{
    static const char* names[] = { "libvulkan.so.1", "libvulkan.so" };
    for (size_t i = 0; i < sizeof names / sizeof names[0] && !s_vk.lib; i++)
        s_vk.lib = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
    if (!s_vk.lib) {
        VK_LOG("no Vulkan loader found (dlopen libvulkan.so.1: %s)\n", dlerror());
        return -1;
    }
    pvkGetInstanceProcAddr =
        (PFN_vkGetInstanceProcAddr)dlsym(s_vk.lib, "vkGetInstanceProcAddr");
    if (!pvkGetInstanceProcAddr) { VK_LOG("libvulkan has no vkGetInstanceProcAddr\n"); return -1; }
#define LOAD_G(name) \
    if (!(p##name = (PFN_##name)pvkGetInstanceProcAddr(VK_NULL_HANDLE, #name))) \
        { VK_LOG("missing global function " #name "\n"); return -1; }
    VK_GLOBAL_FNS(LOAD_G)
    return 0;
}
#endif

static int vk_load_instance_functions(void)
{
#define LOAD_I(name) \
    if (!(p##name = (PFN_##name)pvkGetInstanceProcAddr(s_vk.instance, #name))) \
        { VK_LOG("missing instance function " #name "\n"); return -1; }
    VK_INSTANCE_FNS(LOAD_I)
    return 0;
}

static int vk_load_wsi_instance_functions(void)
{
    VK_WSI_INSTANCE_FNS(LOAD_I)
    return 0;
}

static int vk_load_device_functions(void)
{
#define LOAD_D(name) \
    if (!(p##name = (PFN_##name)pvkGetDeviceProcAddr(s_vk.device, #name))) \
        { VK_LOG("missing device function " #name "\n"); return -1; }
    VK_DEVICE_FNS(LOAD_D)
    return 0;
}

static int vk_load_wsi_device_functions(void)
{
    VK_WSI_DEVICE_FNS(LOAD_D)
    return 0;
}

/* ---------------------------------------------------------------------------
 * Pipeline cache. PS3RECOMP_VK_PIPELINE_CACHE=<file>: every graphics pipeline
 * is created through one VkPipelineCache, seeded from that file at the first
 * pipeline and written back (temp file + rename) at shutdown and, at most
 * every 30 s, when pipelines were added and none for 5 s; Android kills apps
 * with no shutdown. The driver checks the blob's header (vendor, device,
 * cache UUID) and ignores a stale one. Unset: no cache, as before.
 * PS3RECOMP_VK_PIPE_TIMES=1 logs every pipeline that took 8 ms or more.
 * Every 30 s with new pipelines it logs their count and compile time.
 * -------------------------------------------------------------------------*/
static struct {
    int inited;
    pthread_mutex_t mu;
    VkPipelineCache cache;
    char path[1024];
    int times;
    unsigned created, created_logged, created_saved;
    double ms_total, ms_max, ms_logged;
    double last_create, last_save, last_log;
} s_pc;

static int vk_async_pipe_busy(void);
static void vk_async_pipe_shutdown(void);

static double vk_pc_now(void)
{
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static void vk_pc_init(void)
{
    if (s_pc.inited || !s_vk.device) return;
    pthread_mutex_init(&s_pc.mu, NULL);
    s_pc.inited = 1;
    const char* t = getenv("PS3RECOMP_VK_PIPE_TIMES");
    s_pc.times = t && *t && *t != '0';
    s_pc.last_save = s_pc.last_log = vk_pc_now();
    const char* e = getenv("PS3RECOMP_VK_PIPELINE_CACHE");
    if (!e || !*e || strlen(e) >= sizeof s_pc.path - 8) return;
    strcpy(s_pc.path, e);
    void* data = NULL; size_t size = 0;
    FILE* f = fopen(s_pc.path, "rb");
    if (f) {
        if (fseek(f, 0, SEEK_END) == 0) {
            long n = ftell(f);
            if (n > 0 && n < (256L << 20) && fseek(f, 0, SEEK_SET) == 0 && (data = malloc((size_t)n))) {
                if (fread(data, 1, (size_t)n, f) == (size_t)n) size = (size_t)n;
                else { free(data); data = NULL; }
            }
        }
        fclose(f);
    }
    VkPipelineCacheCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
                                     .initialDataSize = size, .pInitialData = data };
    VkResult r = pvkCreatePipelineCache(s_vk.device, &ci, NULL, &s_pc.cache);
    if (r != VK_SUCCESS && size) {   /* a blob the driver refused outright */
        ci.initialDataSize = 0; ci.pInitialData = NULL;
        r = pvkCreatePipelineCache(s_vk.device, &ci, NULL, &s_pc.cache);
    }
    free(data);
    if (r != VK_SUCCESS) { s_pc.cache = VK_NULL_HANDLE; VK_LOG("pipeline cache: not created (%d)\n", (int)r); return; }
    VK_LOG("pipeline cache: %s, %zu KB loaded\n", s_pc.path, size >> 10);
}

static void vk_pc_save(const char* why)
{
    if (!s_pc.cache || !s_pc.path[0] || s_pc.created == s_pc.created_saved) return;
    const double t0 = vk_pc_now();
    size_t size = 0;
    if (pvkGetPipelineCacheData(s_vk.device, s_pc.cache, &size, NULL) != VK_SUCCESS || !size) return;
    void* data = malloc(size);
    if (!data) return;
    if (pvkGetPipelineCacheData(s_vk.device, s_pc.cache, &size, data) == VK_SUCCESS) {
        char tmp[sizeof s_pc.path + 8];
        snprintf(tmp, sizeof tmp, "%s.tmp", s_pc.path);
        FILE* f = fopen(tmp, "wb");
        int ok = f && fwrite(data, 1, size, f) == size;
        if (f && fclose(f) != 0) ok = 0;
        if (ok && rename(tmp, s_pc.path) == 0) {
            s_pc.created_saved = s_pc.created;
            VK_LOG("pipeline cache: %zu KB saved (%s, %.0f ms)\n", size >> 10, why,
                   (vk_pc_now() - t0) * 1e3);
        } else {
            remove(tmp);
            VK_LOG("pipeline cache: could not write %s\n", tmp);
        }
    }
    free(data);
    s_pc.last_save = vk_pc_now();
}

/* Once a frame: the compile-time line, and the periodic save. */
static void vk_pc_tick(void)
{
    if (!s_pc.inited) return;
    pthread_mutex_lock(&s_pc.mu);
    const unsigned created = s_pc.created;
    const unsigned created_saved = s_pc.created_saved;
    const unsigned created_logged = s_pc.created_logged;
    const double ms_total = s_pc.ms_total;
    const double ms_max = s_pc.ms_max;
    const double last_create = s_pc.last_create;
    pthread_mutex_unlock(&s_pc.mu);
    if (created == created_saved) return;
    const double now = vk_pc_now();
    if (now - s_pc.last_log >= 30.0 && created != created_logged) {
        VK_LOG("pipelines: %u new in %.0f ms (%u in %.0f ms this run, slowest %.1f ms)\n",
               created - created_logged, ms_total - s_pc.ms_logged,
               created, ms_total, ms_max);
        s_pc.created_logged = created; s_pc.ms_logged = ms_total;
        s_pc.last_log = now;
    }
    if (!vk_async_pipe_busy() && now - s_pc.last_save >= 30.0 && now - last_create >= 5.0)
        vk_pc_save("periodic");
}

/* Every vkCreateGraphicsPipelines goes through here: cache and timing. */
static VkResult vk_create_graphics_pipeline(const VkGraphicsPipelineCreateInfo* gci, VkPipeline* out)
{
    if (!s_pc.inited) vk_pc_init();
    const double t0 = vk_pc_now();
    VkResult r = pvkCreateGraphicsPipelines(s_vk.device, s_pc.cache, 1, gci, NULL, out);
    const double now = vk_pc_now(), ms = (now - t0) * 1e3;
    pthread_mutex_lock(&s_pc.mu);
    const unsigned n = ++s_pc.created;
    s_pc.ms_total += ms; s_pc.last_create = now;
    if (ms > s_pc.ms_max) s_pc.ms_max = ms;
    pthread_mutex_unlock(&s_pc.mu);
    if (s_pc.times && ms >= 8.0) VK_LOG("pipeline #%u took %.1f ms\n", n, ms);
    return r;
}

static void vk_pc_shutdown(void)
{
    if (!s_pc.inited) return;
    vk_pc_save("shutdown");
    if (s_pc.cache) pvkDestroyPipelineCache(s_vk.device, s_pc.cache, NULL);
    pthread_mutex_destroy(&s_pc.mu);
    memset(&s_pc, 0, sizeof s_pc);
}

/* ---------------------------------------------------------------------------
 * Device selection: PS3RECOMP_VK_DEVICE if set, else the first discrete GPU,
 * else integrated, else anything that is not a CPU rasteriser, else whatever
 * is there (llvmpipe/lavapipe on a GPU-less CI runner).
 * -------------------------------------------------------------------------*/
static int vk_device_rank(VkPhysicalDeviceType t)
{
    switch (t) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   return 4;
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 3;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:    return 2;
    case VK_PHYSICAL_DEVICE_TYPE_CPU:            return 0;
    default:                                     return 1;
    }
}

static int vk_find_graphics_queue(VkPhysicalDevice pd, u32* family)
{
    u32 n = 0;
    pvkGetPhysicalDeviceQueueFamilyProperties(pd, &n, NULL);
    if (n == 0 || n > 64) return -1;
    VkQueueFamilyProperties props[64];
    pvkGetPhysicalDeviceQueueFamilyProperties(pd, &n, props);
    for (u32 i = 0; i < n; i++) {
        if (!(props[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) continue;
        if (s_vk.windowed) {           /* the same queue must also present */
            VkBool32 ok = VK_FALSE;
            if (pvkGetPhysicalDeviceSurfaceSupportKHR(pd, i, s_vk.surface, &ok) != VK_SUCCESS || !ok)
                continue;
        }
        *family = i; return 0;
    }
    return -1;
}

static int vk_has_device_extension(VkPhysicalDevice pd, const char* name)
{
    u32 n = 0;
    if (pvkEnumerateDeviceExtensionProperties(pd, NULL, &n, NULL) != VK_SUCCESS || n == 0) return 0;
    VkExtensionProperties* e = (VkExtensionProperties*)malloc(n * sizeof *e);
    if (!e) return 0;
    int found = 0;
    if (pvkEnumerateDeviceExtensionProperties(pd, NULL, &n, e) == VK_SUCCESS)
        for (u32 i = 0; i < n && !found; i++) found = strcmp(e[i].extensionName, name) == 0;
    free(e);
    return found;
}

static int vk_pick_device(void)
{
    u32 n = 0;
    VK_CHECK(pvkEnumeratePhysicalDevices(s_vk.instance, &n, NULL), "vkEnumeratePhysicalDevices");
    if (n == 0) { VK_LOG("no Vulkan physical devices\n"); return -1; }
    if (n > 16) n = 16;
    VkPhysicalDevice devs[16];
    VK_CHECK(pvkEnumeratePhysicalDevices(s_vk.instance, &n, devs), "vkEnumeratePhysicalDevices");

    int best = -1, best_rank = -1;
    const char* forced = getenv("PS3RECOMP_VK_DEVICE");
    for (u32 i = 0; i < n; i++) {
        VkPhysicalDeviceProperties p;
        pvkGetPhysicalDeviceProperties(devs[i], &p);
        u32 fam;
        int usable = vk_find_graphics_queue(devs[i], &fam) == 0 &&
                     (!s_vk.windowed ||
                      vk_has_device_extension(devs[i], VK_KHR_SWAPCHAIN_EXTENSION_NAME));
        VK_LOG("device %u: %s (type %d, api %u.%u.%u)%s\n", i, p.deviceName,
               (int)p.deviceType, VK_API_VERSION_MAJOR(p.apiVersion),
               VK_API_VERSION_MINOR(p.apiVersion), VK_API_VERSION_PATCH(p.apiVersion),
               usable ? "" : (s_vk.windowed ? " -- cannot present to the window"
                                            : " -- no graphics queue"));
        if (!usable) continue;
        if (forced) {
            if ((u32)atoi(forced) == i) { best = (int)i; break; }
            continue;
        }
        int rank = vk_device_rank(p.deviceType);
        if (rank > best_rank) { best = (int)i; best_rank = rank; }
    }
    if (best < 0) {
        if (forced) VK_LOG("PS3RECOMP_VK_DEVICE=%s is not a usable device\n", forced);
        else        VK_LOG("no device with a graphics queue\n");
        return -1;
    }
    s_vk.phys = devs[best];
    vk_find_graphics_queue(s_vk.phys, &s_vk.queue_family);
    pvkGetPhysicalDeviceMemoryProperties(s_vk.phys, &s_vk.memprops);
    VkPhysicalDeviceProperties p;
    pvkGetPhysicalDeviceProperties(s_vk.phys, &p);
    /* Vulkan guarantees 4096; the engine's targets and textures may use what
     * the device really has (a title's 4608-wide target on RADV). */
    s_vk.max_dim = p.limits.maxImageDimension2D >= 4096u ? p.limits.maxImageDimension2D : 4096u;
    VK_LOG("using device %d: %s\n", best, p.deviceName);
    return 0;
}

/* ---------------------------------------------------------------------------
 * Memory, images, buffers
 * -------------------------------------------------------------------------*/
static int vk_find_memory_type(u32 type_bits, VkMemoryPropertyFlags want, u32* out)
{
    for (u32 i = 0; i < s_vk.memprops.memoryTypeCount; i++)
        if ((type_bits & (1u << i)) &&
            (s_vk.memprops.memoryTypes[i].propertyFlags & want) == want) {
            *out = i; return 0;
        }
    return -1;
}

/* PS3RECOMP_VK_MEMSTAT=1: every vkAllocateMemory / vkFreeMemory is counted by
 * call site and size, and each time the live total passes another 256 MB the
 * largest (site, size) groups are logged. A leak shows as one group whose
 * live count keeps growing. Off: the calls go straight through.
 * Churn: every ~5 s (vk_memstat_tick, once a frame) the groups with the most
 * allocations and frees in that window, per frame. A group is (allocation
 * line, caller line, size); the caller is the engine site that asked for an
 * image through vk_create_image_pooled (0 elsewhere). */
static int vk_memstat_on(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("PS3RECOMP_VK_MEMSTAT"); on = (e && e[0] == '1') ? 1 : 0; }
    return on;
}
#define VK_MEMSTAT_SLOTS 65536u
#define VK_MEMSTAT_GROUPS 256u
static struct {
    pthread_mutex_t lock;
    struct { VkDeviceMemory m; u32 g; } live[VK_MEMSTAT_SLOTS];   /* open addressing */
    struct { u32 line, caller; VkDeviceSize size; u32 n; u32 na, nf; } grp[VK_MEMSTAT_GROUPS];
    u32 ngrp;
    unsigned long long bytes, next_report;
} s_vkm = { .lock = PTHREAD_MUTEX_INITIALIZER, .next_report = 256ull << 20 };
static u32 s_vkm_caller;   /* vk_create_image_pooled's site while it creates (RSX thread) */

static u32 vk_memstat_slot(VkDeviceMemory m)
{
    return (u32)(((unsigned long long)(uintptr_t)m * 0x9E3779B97F4A7C15ull) >> 48) & (VK_MEMSTAT_SLOTS - 1u);
}

static VkResult vk_memstat_alloc(u32 line, VkDevice d, const VkMemoryAllocateInfo* ai,
                                 const VkAllocationCallbacks* cb, VkDeviceMemory* out)
{
    const VkResult r = pvkAllocateMemory(d, ai, cb, out);
    if (r != VK_SUCCESS || !vk_memstat_on()) return r;
    pthread_mutex_lock(&s_vkm.lock);
    const u32 caller = s_vkm_caller;
    u32 g = 0;
    while (g < s_vkm.ngrp && !(s_vkm.grp[g].line == line && s_vkm.grp[g].caller == caller &&
                               s_vkm.grp[g].size == ai->allocationSize)) g++;
    if (g == s_vkm.ngrp && s_vkm.ngrp < VK_MEMSTAT_GROUPS) {
        s_vkm.grp[g].line = line; s_vkm.grp[g].caller = caller; s_vkm.grp[g].size = ai->allocationSize;
        s_vkm.grp[g].n = s_vkm.grp[g].na = s_vkm.grp[g].nf = 0; s_vkm.ngrp++;
    }
    if (g < s_vkm.ngrp) {
        for (u32 i = vk_memstat_slot(*out), k = 0; k < VK_MEMSTAT_SLOTS; k++, i = (i + 1u) & (VK_MEMSTAT_SLOTS - 1u))
            if (!s_vkm.live[i].m) { s_vkm.live[i].m = *out; s_vkm.live[i].g = g; break; }
        s_vkm.grp[g].n++; s_vkm.grp[g].na++;
        s_vkm.bytes += ai->allocationSize;
    }
    if (s_vkm.bytes >= s_vkm.next_report) {
        s_vkm.next_report += 256ull << 20;
        VK_LOG("memstat: %llu MB live\n", s_vkm.bytes >> 20);
        u8 shown[VK_MEMSTAT_GROUPS] = { 0 };
        for (int top = 0; top < 6; top++) {
            u32 best = VK_MEMSTAT_GROUPS; unsigned long long bb = 0;
            for (u32 i = 0; i < s_vkm.ngrp; i++) {
                const unsigned long long b = (unsigned long long)s_vkm.grp[i].n * s_vkm.grp[i].size;
                if (!shown[i] && b > bb) { bb = b; best = i; }
            }
            if (best == VK_MEMSTAT_GROUPS) break;
            shown[best] = 1;
            VK_LOG("memstat:   line %u (caller %u), %llu KB x %u = %llu MB\n", s_vkm.grp[best].line,
                   s_vkm.grp[best].caller,
                   (unsigned long long)s_vkm.grp[best].size >> 10, s_vkm.grp[best].n, bb >> 20);
        }
    }
    pthread_mutex_unlock(&s_vkm.lock);
    return r;
}

static void vk_memstat_free(VkDevice d, VkDeviceMemory m, const VkAllocationCallbacks* cb)
{
    if (m && vk_memstat_on()) {
        pthread_mutex_lock(&s_vkm.lock);
        for (u32 i = vk_memstat_slot(m), k = 0; k < VK_MEMSTAT_SLOTS; k++, i = (i + 1u) & (VK_MEMSTAT_SLOTS - 1u)) {
            if (s_vkm.live[i].m == m) {
                const u32 g = s_vkm.live[i].g;
                s_vkm.grp[g].n--; s_vkm.grp[g].nf++; s_vkm.bytes -= s_vkm.grp[g].size;
                /* Backward-shift delete keeps the probe chains intact. */
                u32 hole = i;
                for (u32 j = (i + 1u) & (VK_MEMSTAT_SLOTS - 1u); s_vkm.live[j].m; j = (j + 1u) & (VK_MEMSTAT_SLOTS - 1u)) {
                    const u32 home = vk_memstat_slot(s_vkm.live[j].m);
                    if (((j - home) & (VK_MEMSTAT_SLOTS - 1u)) >= ((j - hole) & (VK_MEMSTAT_SLOTS - 1u))) {
                        s_vkm.live[hole] = s_vkm.live[j]; hole = j;
                    }
                }
                s_vkm.live[hole].m = VK_NULL_HANDLE;
                break;
            }
            if (!s_vkm.live[i].m) break;
        }
        pthread_mutex_unlock(&s_vkm.lock);
    }
    pvkFreeMemory(d, m, cb);
}
/* Once a frame (vk_eng_present): every ~5 s, where the allocations and frees
 * of the window came from, per frame -- the churn a pool would save. */
static void vk_memstat_tick(void)
{
    static u32 frames;
    static struct timespec t0;
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    if (!frames++) { t0 = now; return; }
    const double dt = (double)(now.tv_sec - t0.tv_sec) + (double)(now.tv_nsec - t0.tv_nsec) * 1e-9;
    if (dt < 5.0) return;
    const double nf = (double)(frames - 1u);
    pthread_mutex_lock(&s_vkm.lock);
    unsigned long long na_all = 0, nf_all = 0;
    for (u32 i = 0; i < s_vkm.ngrp; i++) { na_all += s_vkm.grp[i].na; nf_all += s_vkm.grp[i].nf; }
    VK_LOG("memstat churn: %.0f frames in %.1f s: %.2f allocations, %.2f frees a frame; %llu MB live\n",
           nf, dt, (double)na_all / nf, (double)nf_all / nf, s_vkm.bytes >> 20);
    u8 shown[VK_MEMSTAT_GROUPS] = { 0 };
    for (int top = 0; top < 8; top++) {
        u32 best = VK_MEMSTAT_GROUPS, bn = 0;
        for (u32 i = 0; i < s_vkm.ngrp; i++)
            if (!shown[i] && s_vkm.grp[i].na + s_vkm.grp[i].nf > bn) { bn = s_vkm.grp[i].na + s_vkm.grp[i].nf; best = i; }
        if (best == VK_MEMSTAT_GROUPS) break;
        shown[best] = 1;
        VK_LOG("memstat churn:   line %u (caller %u), %llu KB: %.2f allocations, %.2f frees a frame, %u live\n",
               s_vkm.grp[best].line, s_vkm.grp[best].caller, (unsigned long long)s_vkm.grp[best].size >> 10,
               s_vkm.grp[best].na / nf, s_vkm.grp[best].nf / nf, s_vkm.grp[best].n);
    }
    for (u32 i = 0; i < s_vkm.ngrp; i++) s_vkm.grp[i].na = s_vkm.grp[i].nf = 0;
    pthread_mutex_unlock(&s_vkm.lock);
    frames = 1; t0 = now;
}
#define pvkAllocateMemory(d, ai, cb, out) vk_memstat_alloc(__LINE__, d, ai, cb, out)
#define pvkFreeMemory(d, m, cb) vk_memstat_free(d, m, cb)

/* Optional UBWC disable (VK_NO_UBWC=1): creates images with MUTABLE_FORMAT.
 * Off by default (A/B tests on Adreno 825 showed UBWC was not the cause of
 * the wide-target depth-bin corruption; VK_RP_MERGE_MAX handles that). */
static VkImageCreateFlags vk_image_flags(void)
{
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("VK_NO_UBWC");
        on = (e && e[0] == '1') ? 1 : 0;
        if (on) VK_LOG("UBWC off: images created MUTABLE_FORMAT\n");
    }
    return on ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0;
}

static int vk_create_image_levels(vk_image* im, VkFormat fmt, u32 w, u32 h, u32 levels,
                                  VkImageUsageFlags usage, VkImageAspectFlags aspect)
{
    if (!levels) levels = 1;
    VkImageCreateInfo ici = {
        .flags = vk_image_flags(),
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt, .extent = { w, h, 1 }, .mipLevels = levels, .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage, .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VK_CHECK(pvkCreateImage(s_vk.device, &ici, NULL, &im->img), "vkCreateImage");
    VkMemoryRequirements req;
    pvkGetImageMemoryRequirements(s_vk.device, im->img, &req);
    u32 type;
    if (vk_find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &type) &&
        vk_find_memory_type(req.memoryTypeBits, 0, &type)) {
        VK_LOG("no memory type for an image\n"); return -1;
    }
    VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                 .allocationSize = req.size, .memoryTypeIndex = type };
    VK_CHECK(pvkAllocateMemory(s_vk.device, &mai, NULL, &im->mem), "vkAllocateMemory(image)");
    VK_CHECK(pvkBindImageMemory(s_vk.device, im->img, im->mem, 0), "vkBindImageMemory");
    VkImageViewCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = im->img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmt,
        .subresourceRange = { aspect, 0, levels, 0, 1 },
    };
    VK_CHECK(pvkCreateImageView(s_vk.device, &vci, NULL, &im->view), "vkCreateImageView");
    return 0;
}

static int vk_create_image(vk_image* im, VkFormat fmt, u32 w, u32 h,
                           VkImageUsageFlags usage, VkImageAspectFlags aspect)
{
    return vk_create_image_levels(im, fmt, w, h, 1, usage, aspect);
}

/* ---------------------------------------------------------------------------
 * VK_IMG_POOL=1 (read once; default off): the engine's images -- textures,
 * colour and depth targets, depth snapshots, colour feedback copies -- go
 * back to a pool (rsx_vk_img_pool.h) where they would have been destroyed
 * (vk_destroy_image, vk_dq_drain: after the same flush and GPU waits), and a
 * new image with the same create info and memory properties takes one from
 * there instead of vkCreateImage + vkAllocateMemory + vkBindImageMemory. The
 * view is not kept: it is destroyed (and evicted from the descriptor cache)
 * as before and the new owner makes its own, so a texture can come back with
 * another crossbar. A pooled image is handed out as if new: every caller
 * moves it from UNDEFINED (contents discarded) and then clears it, copies
 * over all of it or uploads its levels, as with a fresh one.
 *   VK_IMG_POOL_MAX     images kept, at most (default 64, up to 256)
 *   VK_IMG_POOL_MB      bytes kept, at most (default 64)
 *   VK_IMG_POOL_AGE     frames an image may wait before it is freed (default 120)
 *   VK_IMG_POOL_STAT=1  (or PS3RECOMP_VK_FPS) a stats line every ~5 s
 * The pool is also switched by the in-run A/B (rsx_ab_on, PS3RECOMP_AB_PERIOD),
 * read once a frame: in an off period nothing is taken or kept and the pool
 * is emptied, so that period runs as without it. Images made while the
 * switch is set are marked (pk_on) whichever period made them; a marked
 * image is kept or destroyed by the period that releases it, and either is
 * right because the mark carries everything needed to destroy it.
 * Threads: every image here is made and released on the RSX thread
 * (vk_eng_*), and the frame tick runs there too (vk_eng_present); the mutex
 * is for anything that ever does otherwise (shutdown). Uncontended.
 * -------------------------------------------------------------------------*/
static struct {
    pthread_mutex_t mu;
    vkip_pool p;
    int stat;
    struct timespec t0;
    u32 frames;
    unsigned long long last_hits, last_misses, last_puts, last_destroyed[VKIP_D__N];
    struct { u32 line, hits, misses; } site[8];
} s_ip = { .mu = PTHREAD_MUTEX_INITIALIZER };

static void vk_ip_destroy_cb(void* ctx, uint64_t img, uint64_t mem)
{
    (void)ctx;
    if (img) pvkDestroyImage(s_vk.device, (VkImage)(uintptr_t)img, NULL);
    if (mem) pvkFreeMemory(s_vk.device, (VkDeviceMemory)(uintptr_t)mem, NULL);
}

static u32 vk_ip_env(const char* name, u32 def)
{
    const char* e = getenv(name);
    return (e && *e) ? (u32)strtoul(e, NULL, 10) : def;
}

static int vk_ip_enabled(void)
{
    static int on = -1;
    if (__builtin_expect(on < 0, 0)) {
        const char* e = getenv("VK_IMG_POOL");
        on = (e && e[0] == '1') ? 1 : 0;
        if (on) {
            const u32 n = vk_ip_env("VK_IMG_POOL_MAX", 64u), mb = vk_ip_env("VK_IMG_POOL_MB", 64u),
                      age = vk_ip_env("VK_IMG_POOL_AGE", 120u);
            const char* st = getenv("VK_IMG_POOL_STAT");
            s_ip.stat = (st && st[0] == '1') || getenv("PS3RECOMP_VK_FPS") != NULL;
            pthread_mutex_lock(&s_ip.mu);
            vkip_init(&s_ip.p, n, (uint64_t)mb << 20, age, vk_ip_destroy_cb, NULL, rsx_ab_on());
            pthread_mutex_unlock(&s_ip.mu);
            VK_LOG("image pool on: up to %u images, %u MB, freed after %u frames unused%s\n",
                   s_ip.p.max_n, mb, age, rsx_ab_period() > 0.0 ? "; switched by the in-run A/B" : "");
        }
    }
    return on;
}

static void vk_ip_key(vkip_key* k, const VkImageCreateInfo* ici, VkMemoryPropertyFlags want)
{
    memset(k, 0, sizeof *k);
    k->flags = (uint32_t)ici->flags; k->type = (uint32_t)ici->imageType; k->format = (uint32_t)ici->format;
    k->w = ici->extent.width; k->h = ici->extent.height; k->d = ici->extent.depth;
    k->mips = ici->mipLevels; k->layers = ici->arrayLayers; k->samples = (uint32_t)ici->samples;
    k->tiling = (uint32_t)ici->tiling; k->usage = (uint32_t)ici->usage; k->mem_want = (uint32_t)want;
}

static void vk_ip_site(u32 line, int hit)
{
    for (int i = 0; i < 8; i++) {
        if (s_ip.site[i].line && s_ip.site[i].line != line) continue;
        s_ip.site[i].line = line;
        if (hit) s_ip.site[i].hits++; else s_ip.site[i].misses++;
        return;
    }
}

/* An image (and its bound memory) for `k` out of the pool, view not made:
 * 1, or 0 when the caller must create one. */
static int vk_ip_take(u32 site, const vkip_key* k, vk_image* im)
{
    uint64_t img = 0, mem = 0, size = 0;
    pthread_mutex_lock(&s_ip.mu);
    const int active = s_ip.p.active;
    const int hit = vkip_take(&s_ip.p, k, &img, &mem, &size);
    if (active) vk_ip_site(site, hit);
    pthread_mutex_unlock(&s_ip.mu);
    if (!hit) return 0;
    im->img = (VkImage)(uintptr_t)img;
    im->mem = (VkDeviceMemory)(uintptr_t)mem;
    im->view = VK_NULL_HANDLE;
    im->pk = *k; im->pk_size = (VkDeviceSize)size; im->pk_on = 1;
    return 1;
}

/* A freshly created image (memory bound) may go back to the pool later. */
static void vk_ip_mark(vk_image* im, const vkip_key* k, VkDeviceSize size)
{
    im->pk = *k; im->pk_size = size; im->pk_on = 1;
}

/* Where a marked image would be destroyed (its view already gone): into the
 * pool, or destroyed there when the pool is off or full. */
static void vk_ip_release(vk_image* im)
{
    if (!im->img || !im->mem) {   /* cannot happen: marked only once bound */
        if (im->img) pvkDestroyImage(s_vk.device, im->img, NULL);
        if (im->mem) pvkFreeMemory(s_vk.device, im->mem, NULL);
        return;
    }
    pthread_mutex_lock(&s_ip.mu);
    (void)vkip_put(&s_ip.p, &im->pk, (uint64_t)(uintptr_t)im->img, (uint64_t)(uintptr_t)im->mem,
                   (uint64_t)im->pk_size);
    pthread_mutex_unlock(&s_ip.mu);
}

/* Shutdown: every pooled image freed (the GPU is idle), and the pool off
 * until the next frame tick, so a late release (a deferred destroy drained
 * after this) frees its image instead of keeping it. */
static void vk_ip_drain(void)
{
    if (!vk_ip_enabled()) return;
    pthread_mutex_lock(&s_ip.mu);
    s_ip.p.active = 0;
    vkip_drain(&s_ip.p, VKIP_D_OFF);
    pthread_mutex_unlock(&s_ip.mu);
}

/* Once a frame on the RSX thread (vk_eng_present): the switch for the next
 * frame (A/B), the trim, and every ~5 s the stats line. */
static void vk_ip_tick(void)
{
    const int active = rsx_ab_on();
    pthread_mutex_lock(&s_ip.mu);
    vkip_tick(&s_ip.p, active);
    if (s_ip.stat) {
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        if (!s_ip.frames++) s_ip.t0 = now;
        const double dt = (double)(now.tv_sec - s_ip.t0.tv_sec) + (double)(now.tv_nsec - s_ip.t0.tv_nsec) * 1e-9;
        if (dt >= 5.0) {
            const double f = (double)(s_ip.frames - 1u);
            const vkip_pool* p = &s_ip.p;
            char sites[200]; int o = 0;
            sites[0] = 0;
            for (int i = 0; i < 8 && s_ip.site[i].line && o < 160; i++)
                o += snprintf(sites + o, sizeof sites - (size_t)o, " %u:%.1f/%.1f", s_ip.site[i].line,
                              s_ip.site[i].hits / f, s_ip.site[i].misses / f);
            VK_LOG("image pool (ab=%d): %.0f frames in %.1f s: %.2f hits, %.2f misses, %.2f kept a frame; "
                   "%u held, %llu MB; freed by the pool: %llu full, %llu too big, %llu aged, %llu off; "
                   "hits/misses a frame by line:%s\n",
                   active, f, dt, (p->hits - s_ip.last_hits) / f, (p->misses - s_ip.last_misses) / f,
                   (p->puts - s_ip.last_puts) / f, p->n, (unsigned long long)(p->bytes >> 20),
                   (unsigned long long)(p->destroyed[VKIP_D_FULL] - s_ip.last_destroyed[VKIP_D_FULL]),
                   (unsigned long long)(p->destroyed[VKIP_D_BIG] - s_ip.last_destroyed[VKIP_D_BIG]),
                   (unsigned long long)(p->destroyed[VKIP_D_AGE] - s_ip.last_destroyed[VKIP_D_AGE]),
                   (unsigned long long)(p->destroyed[VKIP_D_OFF] - s_ip.last_destroyed[VKIP_D_OFF]), sites);
            s_ip.last_hits = p->hits; s_ip.last_misses = p->misses; s_ip.last_puts = p->puts;
            memcpy(s_ip.last_destroyed, p->destroyed, sizeof s_ip.last_destroyed);
            memset(s_ip.site, 0, sizeof s_ip.site);
            s_ip.frames = 1; s_ip.t0 = now;
        }
    }
    pthread_mutex_unlock(&s_ip.mu);
}

/* vk_create_image for an engine image that may be pooled (`site`: the
 * caller's line, for the stats). Pool off: exactly vk_create_image. */
static int vk_create_image_pooled(u32 site, vk_image* im, VkFormat fmt, u32 w, u32 h,
                                  VkImageUsageFlags usage, VkImageAspectFlags aspect)
{
    if (!vk_ip_enabled()) return vk_create_image(im, fmt, w, h, usage, aspect);
    const VkImageCreateInfo ici = {   /* as vk_create_image_levels makes it */
        .flags = vk_image_flags(),
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt, .extent = { w, h, 1 }, .mipLevels = 1, .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage, .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    vkip_key k;
    vk_ip_key(&k, &ici, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (vk_ip_take(site, &k, im)) {
        const VkImageViewCreateInfo vci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = im->img,
            .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmt,
            .subresourceRange = { aspect, 0, 1, 0, 1 },
        };
        /* failure: the caller's vk_destroy_image puts the image back */
        VK_CHECK(pvkCreateImageView(s_vk.device, &vci, NULL, &im->view), "vkCreateImageView");
        return 0;
    }
    s_vkm_caller = site;
    const int rc = vk_create_image(im, fmt, w, h, usage, aspect);
    s_vkm_caller = 0;
    if (rc == 0) {
        VkMemoryRequirements req;
        pvkGetImageMemoryRequirements(s_vk.device, im->img, &req);
        vk_ip_mark(im, &k, req.size);
    }
    return rc;
}

static void vk_present_wait_gpu(void);
static double vk_now_seconds(void);

/* VK_DRAW_BATCH (vk_eng_draw): draws recorded into s_vk.cmd and not yet
 * submitted. Anything that records other work, destroys an object or reads
 * results flushes them first, so everything else keeps the invariant that
 * all earlier work has completed. */
static u32 s_eb_pending;
static void vk_eng_flush_at(int line);
#define vk_eng_flush() vk_eng_flush_at(__LINE__)
/* A flush only because something is full or the frame ends (VK_FLUSH_NOWAIT):
 * it may submit without waiting; vk_eng_flush() always leaves the GPU idle. */
static void vk_eng_flush_cap_at(int line);
#define vk_eng_flush_cap() vk_eng_flush_cap_at(__LINE__)
static void vk_eb_wait_inflight_at(int line);   /* every batch submitted and not yet waited for */
#define vk_eb_wait_inflight() vk_eb_wait_inflight_at(__LINE__)
static int vk_ebf_busy(void);       /* VK_FLUSH_NOWAIT: a frame slot's batch may still run */
static void vk_ebf_poll(void);      /* VK_FLUSH_NOWAIT: retire slots whose fence has signalled */
static int vk_ebf_on(void);         /* VK_FLUSH_NOWAIT: frame slots in use */
static int vk_present_busy_nb(void);   /* a present's copy may still run (no wait) */
static void vk_ebf_pp_note(u32 n);  /* VK_PRESENT_PROF line */
/* Submissions on the queue that end in a waited-for fence, and how many of
 * them are known complete (s_sync_serial). Without VK_FLUSH_NOWAIT every one
 * is waited for at once and the two are always equal. */
static unsigned s_sub_seq;
static void vk_ebf_all_done(void);  /* a waited fence covered every frame slot's batch */
static u32 s_ebf_qbase;             /* VK_PRESENT_PROF timestamp pair of the open slot (2 x slot) */
/* VK_PRESENT_PROF: what made the walker wait for the GPU, per present. */
static unsigned s_pp_fb_drops, s_pp_inflight_waits, s_pp_slot_waits, s_pp_sync_waits;
/* VK_PRESENT_PROF: what was full when a draw ended the batch (vk_eng_draw):
 * vertex ring, index ring, uniform ring, no descriptor set. */
static unsigned s_pp_full[4];
static unsigned long long s_ubp_blocks, s_ubp_bytes;   /* VK_EB_UB_PACK: blocks placed, ring bytes they advanced */
static u32 vk_eb_ring_mb(int which);   /* the batch rings' sizes in MB (VK_EB_*_MB) */
static double s_pp_fence_ms;            /* walker time blocked on submit_and_wait fences */
/* VK_PRESENT_PROF: render passes. On a tiled GPU every pass that begins with
 * LOAD and ends with STORE moves its attachments in and out of tile memory,
 * so what matters is how many passes a frame takes and what ends them. */
enum { VK_PPR_BARRIER, VK_PPR_COPY_IMAGE, VK_PPR_IMAGE_TO_BUFFER, VK_PPR_BUFFER_TO_IMAGE, VK_PPR_BLIT,
       VK_PPR_CLEAR_COLOR, VK_PPR_CLEAR_DS, VK_PPR_END_BUFFER, VK_PPR_NEW_PASS, VK_PPR__N };
static const char* const s_pp_rp_name[VK_PPR__N] = { "barrier", "copy image", "image->buffer", "buffer->image",
    "blit", "clear colour", "clear depth", "end of command buffer", "another pass" };
static unsigned s_pp_rp_ops[VK_PPR__N];      /* commands of each kind recorded */
static unsigned s_pp_rp_ended[VK_PPR__N];    /* of them, found a pass open and ended it */
static unsigned s_pp_rp_begun, s_pp_rp_clear_begun, s_pp_rp_draws, s_pp_csnaps, s_pp_dsnaps, s_pp_sub_submits;
static unsigned s_pp_fbf;        /* draws that read their own target as an input attachment */
static unsigned s_pp_fbf_barriers;   /* of them, preceded by the self-dependency barrier */
static unsigned s_pp_zclamp_draws;   /* draws drawn depth-clamped (vk_eng_set_depth_clamp) */
#ifdef RSX_BE_INFAMOUS_ENGINE
static int s_eng_depth_clamp_ab;     /* VK_DEPTH_CLAMP=2 (test only): clamp in rsx_ab_on() phases only */
#endif
static struct { int line; unsigned n; } s_pp_rsites[8];
static void vk_pp_rsite(int line)
{
    s_pp_rp_begun++;
    for (int i = 0; i < 8; i++) {
        if (s_pp_rsites[i].line == line) { s_pp_rsites[i].n++; return; }
        if (!s_pp_rsites[i].line) { s_pp_rsites[i].line = line; s_pp_rsites[i].n = 1; return; }
    }
}
static int vk_eb_active(void);       /* batching decided on and on */
/* VK_INIT_BATCH=0: new targets clear in a submission of their own again. */
static int vk_init_batch_on(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("VK_INIT_BATCH"); on = !(e && e[0] == '0'); }
    return on;
}
static u32 vk_eb_max(void);
static void vk_eb_recorded(void);   /* one more command in the open batch */
static void vk_eb_release(void);    /* engine shutdown: rings and pool */
static int vk_eb_upload(VkImage img, VkBufferImageCopy* region, const void* src, size_t tight,
                        u32 rows, u32 row_bytes);   /* -2: not batched, do it the old way */
static int vk_eb_image_init(VkImage img);   /* -2: not batched, do it the old way */

static void vk_dc_invalidate(int gpu_idle);
static void vk_dc_evict_views(VkImageView* views, unsigned n, int gpu_idle);

static void vk_destroy_image(vk_image* im)
{
    if (s_eb_pending) vk_eng_flush();
    /* Never under a present's copy that may still read it. */
    if (im->img) vk_present_wait_gpu();
    else if (im->view || im->mem) vk_eb_wait_inflight();
    if (im->view) {
        pvkDestroyImageView(s_vk.device, im->view, NULL);
        vk_dc_evict_views(&im->view, 1u, 1);
    }
    if (im->pk_on) vk_ip_release(im);   /* VK_IMG_POOL: kept, or destroyed there */
    else {
    if (im->img)  pvkDestroyImage(s_vk.device, im->img, NULL);
    if (im->mem)  pvkFreeMemory(s_vk.device, im->mem, NULL);
    }
    memset(im, 0, sizeof *im);
}

/* ---------------------------------------------------------------------------
 * Deferred destruction (VK_DEFER_DESTROY, default on; not with
 * VK_DRAW_BATCH_ASYNC). Releasing an image or a framebuffer that the open
 * batch may still use used to flush the batch and wait for the GPU, and a
 * colour or depth release also threw away every cached framebuffer: PES 2013
 * does that about twice a frame. Now such objects wait here, tagged with the
 * number of GPU-idle points passed, and are destroyed once one more has
 * passed: every vk_submit_and_wait waits for its fence, which covers all
 * earlier submissions on the queue. With no batch open the GPU is already
 * idle and they go at once, as before.
 * -------------------------------------------------------------------------*/
enum { VK_DQ_MAX = 512 };
static struct { VkFramebuffer fb; vk_image im; unsigned serial; } s_dq[VK_DQ_MAX];
static unsigned s_dq_n;
static unsigned s_sync_serial;      /* GPU-idle points passed: submissions known complete */
static void vk_present_wait_present(void);   /* the present copies only, not the batches */
/* The submission that will carry what is recorded from now on; an object
 * released now is free once it has completed (s_sync_serial reaches it). */
static inline unsigned vk_seq_next(void) { return s_sub_seq + 1u; }
static inline int vk_seq_done(unsigned tag) { return (int)(s_sync_serial - tag) >= 0; }
static unsigned long long s_dq_deferred;
static unsigned s_dq_kept_present;  /* VK_FLUSH_NOWAIT: due images kept back for a present's copy (VK_PRESENT_PROF) */
static int vk_dq_on(void);          /* after the batch slots */
static void vk_vb_present_drain(void); /* the vertex cache pool, further down */

static void vk_dq_drain(int all)
{
    unsigned keep = 0, nviews = 0;
    int waited = 0, pbusy = -1;
    VkImageView views[VK_DQ_MAX];
    for (unsigned i = 0; i < s_dq_n; i++) {
        if (!all && !vk_seq_done(s_dq[i].serial)) { s_dq[keep++] = s_dq[i]; continue; }
        vk_image* im = &s_dq[i].im;
        /* VK_FLUSH_NOWAIT: the batches that could name it have completed (its
         * tag), but a present's copy queued after them may still read it:
         * kept for a later drain rather than waited for. */
        if (!all && im->img && vk_ebf_on()) {
            if (pbusy < 0) pbusy = vk_present_busy_nb();
            if (pbusy) { s_dq[keep++] = s_dq[i]; s_dq_kept_present++; continue; }
        }
        if (s_dq[i].fb) pvkDestroyFramebuffer(s_vk.device, s_dq[i].fb, NULL);
        if (im->img && !waited) { if (pbusy != 0) vk_present_wait_gpu(); waited = 1; }
        if (im->view) { pvkDestroyImageView(s_vk.device, im->view, NULL); views[nviews++] = im->view; }
        if (im->pk_on) { vk_ip_release(im); continue; }   /* VK_IMG_POOL: past the wait above */
        if (im->img)  pvkDestroyImage(s_vk.device, im->img, NULL);
        if (im->mem)  pvkFreeMemory(s_vk.device, im->mem, NULL);
    }
    s_dq_n = keep;
    if (nviews) vk_dc_evict_views(views, nviews, !s_eb_pending && !vk_ebf_busy());
}

/* 1 when nothing recorded and unsubmitted, or submitted and still running
 * (VK_FLUSH_NOWAIT), can name an object. */
static int vk_dq_idle(void) { return !s_eb_pending && !vk_ebf_busy(); }

static void vk_dq_push(VkFramebuffer fb, vk_image* im)
{
    if (s_dq_n == VK_DQ_MAX) {      /* full: the old way, then empty it */
        vk_eng_flush();
        vk_dq_drain(1);
    }
    s_dq[s_dq_n].fb = fb;
    if (im) { s_dq[s_dq_n].im = *im; memset(im, 0, sizeof *im); }
    else memset(&s_dq[s_dq_n].im, 0, sizeof s_dq[s_dq_n].im);
    s_dq[s_dq_n].serial = vk_seq_next();
    s_dq_n++;
    s_dq_deferred++;
}

/* An image the open batch may name: destroyed now if nothing is open. */
static void vk_dispose_image(vk_image* im)
{
    if (!im->img && !im->view && !im->mem) return;
    if (vk_dq_on() && !vk_dq_idle()) vk_dq_push(VK_NULL_HANDLE, im);
    else vk_destroy_image(im);
}

static int vk_create_host_buffer(vk_buffer* b, VkDeviceSize size, VkBufferUsageFlags usage)
{
    VkBufferCreateInfo bci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                               .size = size, .usage = usage,
                               .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    VK_CHECK(pvkCreateBuffer(s_vk.device, &bci, NULL, &b->buf), "vkCreateBuffer");
    VkMemoryRequirements req;
    pvkGetBufferMemoryRequirements(s_vk.device, b->buf, &req);
    u32 type;
    const VkMemoryPropertyFlags vis = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    const VkMemoryPropertyFlags coh = vis | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    /* A buffer the GPU only copies into is one the CPU reads back, and the
     * first coherent type is usually write-combined and uncached (RADV's
     * GTT): there the readback memcpy was 82% of the FIFO thread's time in
     * Twisted Metal. Take a cached type for it when there is one; reads
     * invalidate, so a non-coherent one is fine. */
    const VkMemoryPropertyFlags cached = vis | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    const int readback = usage == VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    int coherent;
    b->coherent = 0;                /* set once the memory is mapped */
    if (readback && vk_find_memory_type(req.memoryTypeBits, cached | coh, &type) == 0) coherent = 1;
    else if (readback && vk_find_memory_type(req.memoryTypeBits, cached, &type) == 0) coherent = 0;
    else if (vk_find_memory_type(req.memoryTypeBits, coh, &type) == 0) coherent = 1;
    else if (vk_find_memory_type(req.memoryTypeBits, vis, &type) == 0) coherent = 0;
    else { VK_LOG("no host-visible memory for a buffer\n"); return -1; }
    VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                 .allocationSize = req.size, .memoryTypeIndex = type };
    VK_CHECK(pvkAllocateMemory(s_vk.device, &mai, NULL, &b->mem), "vkAllocateMemory(buffer)");
    VK_CHECK(pvkBindBufferMemory(s_vk.device, b->buf, b->mem, 0), "vkBindBufferMemory");
    b->ptr = NULL;                  /* vk_destroy_buffer unmaps only a mapped ring */
    if (pvkMapMemory(s_vk.device, b->mem, 0, VK_WHOLE_SIZE, 0, &b->ptr) != VK_SUCCESS) {
        b->ptr = NULL;
        VK_LOG("%s failed\n", "vkMapMemory");
        return -1;
    }
    b->coherent = coherent;
    b->size = size;
    return 0;
}

/* A buffer only the GPU touches (copies through it stay in VRAM). */
static int vk_create_device_buffer(vk_buffer* b, VkDeviceSize size, VkBufferUsageFlags usage)
{
    VkBufferCreateInfo bci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                               .size = size, .usage = usage,
                               .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    VK_CHECK(pvkCreateBuffer(s_vk.device, &bci, NULL, &b->buf), "vkCreateBuffer");
    VkMemoryRequirements req;
    pvkGetBufferMemoryRequirements(s_vk.device, b->buf, &req);
    u32 type;
    if (vk_find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &type) &&
        vk_find_memory_type(req.memoryTypeBits, 0, &type)) { VK_LOG("no memory for a device buffer\n"); return -1; }
    VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                 .allocationSize = req.size, .memoryTypeIndex = type };
    VK_CHECK(pvkAllocateMemory(s_vk.device, &mai, NULL, &b->mem), "vkAllocateMemory(device buffer)");
    VK_CHECK(pvkBindBufferMemory(s_vk.device, b->buf, b->mem, 0), "vkBindBufferMemory");
    b->ptr = NULL; b->coherent = 0; b->size = size;
    return 0;
}

static void vk_destroy_buffer(vk_buffer* b)
{
    if (s_eb_pending) vk_eng_flush();
    vk_eb_wait_inflight();
    if (b->ptr) pvkUnmapMemory(s_vk.device, b->mem);
    if (b->buf) pvkDestroyBuffer(s_vk.device, b->buf, NULL);
    if (b->mem) pvkFreeMemory(s_vk.device, b->mem, NULL);
    memset(b, 0, sizeof *b);
}

/* Host writes to non-coherent memory need a flush; there is no
 * vkFlushMappedMemoryRanges loaded, so writes only ever go to coherent
 * buffers (every desktop/L4T driver exposes one). Reads invalidate. */
static void vk_invalidate(vk_buffer* b)
{
    if (b->coherent) return;
    VkMappedMemoryRange r = { .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
                              .memory = b->mem, .offset = 0, .size = VK_WHOLE_SIZE };
    pvkInvalidateMappedMemoryRanges(s_vk.device, 1, &r);
}

/* ---------------------------------------------------------------------------
 * One-shot command submission
 *
 * The queue is shared with the present (see present_mu in vk_state), so every
 * operation on it goes through these.
 * -------------------------------------------------------------------------*/
/* ---------------------------------------------------------------------------
 * Render pass merging (VK_RP_MERGE, default on)
 *
 * The engine draw used to open a render pass, draw once and close it, behind a
 * full memory barrier: about 800 passes and 800 pipeline drains a frame on
 * PES 2013's line-up screens, ~12 ms of a mostly idle GPU at 2x. Draws in a row
 * into the same framebuffer now share one pass and need no barrier between
 * them: attachment writes within a subpass are ordered, and nothing else was
 * recorded in between. Anything recorded outside a pass on the same command
 * buffer (a barrier, a copy, a blit, a clear, the end of the buffer) closes
 * the open pass first, so the next draw takes the barrier and a new pass
 * exactly as before. A draw that samples its own target goes through the
 * engine's feedback copy, which is such a command.
 * -------------------------------------------------------------------------*/
static struct { VkCommandBuffer cb; VkRenderPass rp; VkFramebuffer fb, last_fb; u32 w, h, draws; int open; } s_rp;
static int vk_rp_merge_on(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("VK_RP_MERGE"); on = !(e && e[0] == '0'); }
    return on;
}
static void vk_rp_close_on(VkCommandBuffer cb)
{
    if (s_rp.open && cb == s_rp.cb) { s_rp.open = 0; pvkCmdEndRenderPass(cb); }
}
static void vk_rp_break_chain(VkCommandBuffer cb)
{
    vk_rp_close_on(cb);
    if (cb == s_rp.cb) s_rp.last_fb = VK_NULL_HANDLE;
}
/* The same two, counted by what was recorded (VK_PRESENT_PROF). */
static inline void vk_rp_count(VkCommandBuffer cb, int why)
{
    s_pp_rp_ops[why]++;
    if (s_rp.open && cb == s_rp.cb) s_pp_rp_ended[why]++;
}
static inline void vk_rp_break_chain_r(VkCommandBuffer cb, int why) { vk_rp_count(cb, why); vk_rp_break_chain(cb); }
static inline void vk_rp_close_on_r(VkCommandBuffer cb, int why, int line) { vk_rp_count(cb, why); vk_pp_rsite(line); vk_rp_close_on(cb); }
static void vk_rp_forget(VkCommandBuffer cb) { if (cb == s_rp.cb) { s_rp.open = 0; s_rp.last_fb = VK_NULL_HANDLE; } }
#define pvkCmdPipelineBarrier(cb, ...)       (vk_rp_break_chain_r(cb, VK_PPR_BARRIER), pvkCmdPipelineBarrier(cb, __VA_ARGS__))
#define pvkCmdCopyImage(cb, ...)             (vk_rp_break_chain_r(cb, VK_PPR_COPY_IMAGE), pvkCmdCopyImage(cb, __VA_ARGS__))
#define pvkCmdCopyImageToBuffer(cb, ...)     (vk_rp_break_chain_r(cb, VK_PPR_IMAGE_TO_BUFFER), pvkCmdCopyImageToBuffer(cb, __VA_ARGS__))
#define pvkCmdCopyBufferToImage(cb, ...)     (vk_rp_break_chain_r(cb, VK_PPR_BUFFER_TO_IMAGE), pvkCmdCopyBufferToImage(cb, __VA_ARGS__))
#define pvkCmdBlitImage(cb, ...)             (vk_rp_break_chain_r(cb, VK_PPR_BLIT), pvkCmdBlitImage(cb, __VA_ARGS__))
#define pvkCmdClearColorImage(cb, ...)       (vk_rp_break_chain_r(cb, VK_PPR_CLEAR_COLOR), pvkCmdClearColorImage(cb, __VA_ARGS__))
#define pvkCmdClearDepthStencilImage(cb, ...) (vk_rp_break_chain_r(cb, VK_PPR_CLEAR_DS), pvkCmdClearDepthStencilImage(cb, __VA_ARGS__))
#define pvkCmdBeginRenderPass(cb, ...)       (vk_rp_close_on_r(cb, VK_PPR_NEW_PASS, __LINE__), pvkCmdBeginRenderPass(cb, __VA_ARGS__))
#define pvkEndCommandBuffer(cb)              (vk_rp_break_chain_r(cb, VK_PPR_END_BUFFER), pvkEndCommandBuffer(cb))
/* Redundant-state filter for the engine's draws (VK_STATE_FILTER, on unless
 * 0). Each engine draw used to bind its pipeline, set six dynamic states and
 * bind its descriptor set, vertex and index buffers, changed or not; on
 * Adreno every vkCmd* is driver work on the walker thread. vk_eng_draw keeps
 * what it last recorded into s_vk.cmd and skips the calls that would repeat
 * it. Anything else that binds or sets state (the macros below), and any
 * reset/begin of a command buffer, forgets the lot, so the filter only ever
 * skips a call when the previous one into the same command buffer was the
 * engine's own with the same values. Bound state outlives render passes
 * within a command buffer, and every engine pipeline has the same dynamic
 * states, so a skipped call leaves exactly the state it would have set. */
static struct {
    VkCommandBuffer cb;                   /* NULL: nothing known */
    VkPipeline pipe;
    VkViewport vp; VkRect2D sc;
    u32 sref; float blend[4]; float db[2]; float bias[2];
    VkPipelineLayout lay; VkDescriptorSet set; u32 dyn[2];
    VkDescriptorSet uset;                 /* VK_SET_SPLIT: set 0 */
    VkDescriptorSet fset;                 /* the input attachments' set (vk_fbf_set), under `lay` */
    VkBuffer vb; VkDeviceSize voff;
    VkBuffer ib; VkDeviceSize ioff;
    u8 have_vb, have_ib;
} s_ds;
static int s_ds_on = -1;
static unsigned long long s_ds_skipped, s_ds_calls;
static inline void vk_ds_forget(void) { s_ds.cb = VK_NULL_HANDLE; }
#define pvkResetCommandBuffer(cb, ...)       (vk_rp_forget(cb), vk_ds_forget(), pvkResetCommandBuffer(cb, __VA_ARGS__))
#define pvkBeginCommandBuffer(cb, ...)       (vk_rp_forget(cb), vk_ds_forget(), pvkBeginCommandBuffer(cb, __VA_ARGS__))
#define pvkCmdBindPipeline(cb, ...)          (vk_ds_forget(), pvkCmdBindPipeline(cb, __VA_ARGS__))
#define pvkCmdSetViewport(cb, ...)           (vk_ds_forget(), pvkCmdSetViewport(cb, __VA_ARGS__))
#define pvkCmdSetScissor(cb, ...)            (vk_ds_forget(), pvkCmdSetScissor(cb, __VA_ARGS__))
#define pvkCmdSetStencilReference(cb, ...)   (vk_ds_forget(), pvkCmdSetStencilReference(cb, __VA_ARGS__))
#define pvkCmdSetBlendConstants(cb, ...)     (vk_ds_forget(), pvkCmdSetBlendConstants(cb, __VA_ARGS__))
#define pvkCmdSetDepthBounds(cb, ...)        (vk_ds_forget(), pvkCmdSetDepthBounds(cb, __VA_ARGS__))
#define pvkCmdSetDepthBias(cb, ...)          (vk_ds_forget(), pvkCmdSetDepthBias(cb, __VA_ARGS__))
#define pvkCmdBindDescriptorSets(cb, ...)    (vk_ds_forget(), pvkCmdBindDescriptorSets(cb, __VA_ARGS__))
#define pvkCmdBindVertexBuffers(cb, ...)     (vk_ds_forget(), pvkCmdBindVertexBuffers(cb, __VA_ARGS__))
#define pvkCmdBindIndexBuffer(cb, ...)       (vk_ds_forget(), pvkCmdBindIndexBuffer(cb, __VA_ARGS__))
#define pvkCmdPushConstants(cb, ...)         (vk_ds_forget(), pvkCmdPushConstants(cb, __VA_ARGS__))

/* Submit thread for the draw batch's sub-buffers (VK_SUBMIT_THREAD, on unless
 * set to 0). On Adreno a vkQueueSubmit is a kernel call of ~0.1-0.3 ms, and the
 * sub-submit every 32 draws made it ~5% of the walker's time. The walker now
 * ends the sub-buffer and hands it over; the thread submits them in order.
 * Every other submit, a present and a wait-idle first wait until the thread has
 * submitted all it was given, so the queue sees exactly the order it did. */
#define VK_SQ_CAP 64u
static struct {
    int on;                               /* -1 undecided, 0 off, 1 on */
    pthread_t th;
    pthread_mutex_t mu;
    pthread_cond_t cv_work, cv_done;
    VkCommandBuffer q[VK_SQ_CAP];
    unsigned long long put, done;         /* handed over / submitted */
    int failed;
} s_sq = { .on = -1, .mu = PTHREAD_MUTEX_INITIALIZER,
           .cv_work = PTHREAD_COND_INITIALIZER, .cv_done = PTHREAD_COND_INITIALIZER };
/* VK_PRESENT_PROF: the submit thread's time inside vkQueueSubmit (written
 * under s_sq.mu; s_sq_prof is set once, before the thread starts). */
static int s_sq_prof;
static double s_sq_submit_ms;
static double vk_sq_ms_now(void)
{
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec / 1e6;
}
static void* vk_sq_main(void* arg)
{
    (void)arg;
    pthread_mutex_lock(&s_sq.mu);
    for (;;) {
        while (s_sq.done == s_sq.put) pthread_cond_wait(&s_sq.cv_work, &s_sq.mu);
        VkCommandBuffer cb = s_sq.q[s_sq.done % VK_SQ_CAP];
        pthread_mutex_unlock(&s_sq.mu);
        VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                            .commandBufferCount = 1, .pCommandBuffers = &cb };
        const double w0 = s_sq_prof ? vk_sq_ms_now() : 0.0;
        pthread_mutex_lock(&s_vk.queue_mu);
        const VkResult r = pvkQueueSubmit(s_vk.queue, 1, &si, VK_NULL_HANDLE);
        pthread_mutex_unlock(&s_vk.queue_mu);
        const double w1 = s_sq_prof ? vk_sq_ms_now() : 0.0;
        pthread_mutex_lock(&s_sq.mu);
        s_sq_submit_ms += w1 - w0;
        if (r != VK_SUCCESS) s_sq.failed++;
        s_sq.done++;
        pthread_cond_broadcast(&s_sq.cv_done);
    }
    return NULL;
}
static int vk_sq_enabled(void)
{
    if (s_sq.on < 0) {
        const char* e = getenv("VK_SUBMIT_THREAD");
        s_sq.on = !(e && *e == '0');
        { const char* pp = getenv("VK_PRESENT_PROF"); s_sq_prof = pp && *pp && *pp != '0'; }
        if (s_sq.on && pthread_create(&s_sq.th, NULL, vk_sq_main, NULL) != 0) s_sq.on = 0;
        if (s_sq.on) pthread_detach(s_sq.th);
        VK_LOG("submit thread for draw sub-buffers: %s\n", s_sq.on ? "on" : "off");
    }
    return s_sq.on;
}
/* VK_PRESENT_PROF: where the walker itself waits on the queue, in ms -- [0]
 * the submit thread's ring full (vk_sq_push), [1] waiting for the submit
 * thread to hand over what it holds (vk_sq_drain), [2] the walker's own
 * vkQueueSubmit calls; and [3] the submit thread's time inside vkQueueSubmit
 * (its own thread, under s_sq.mu). With the fence figure these say whether a
 * frame's time went to the GPU queue or to recording. */
static double s_pp_qwait_ms[4];
static int vk_pp_on(void);
static double vk_pp_ms_now(void)
{
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec / 1e6;
}
/* VK_SUBMIT_WAKE_EVERY=<n> (default 2; 1 = wake per sub-buffer, as before):
 * the submit thread sleeps between sub-buffers, so every hand-over was a
 * futex wake -- pthread_cond_signal alone was 4.7% of the RSX thread in
 * inFAMOUS on the SM8735 (~2100 wakes a second). The thread is now woken
 * only once <n> sub-buffers are waiting; one that is already awake takes
 * each as it finishes the last, and every path that needs the queue's order
 * (vk_sq_drain: any other submit, a present, a wait-idle) wakes it first, so
 * the queue still sees every command buffer, in the same order, one per
 * vkQueueSubmit. Only the moment an odd sub-buffer reaches the GPU moves, by
 * at most the next <n>-1 sub-buffers' recording time. (From the inFAMOUS 1
 * port, same name.) */
static u32 vk_sq_wake_every(void)
{
    static int n = -1;
    if (n < 0) {
        const char* e = getenv("VK_SUBMIT_WAKE_EVERY");
        n = (e && atoi(e) > 0) ? atoi(e) : 2;
        if (n > (int)(VK_SQ_CAP / 2u)) n = (int)(VK_SQ_CAP / 2u);
        VK_LOG("submit thread: woken every %d sub-buffer(s)\n", n);
    }
    return (u32)n;
}
/* Hand an ended command buffer to the submit thread (no fence). */
static void vk_sq_push(VkCommandBuffer cb)
{
    const u32 every = vk_sq_wake_every();
    pthread_mutex_lock(&s_sq.mu);
    if (s_sq.put - s_sq.done >= VK_SQ_CAP) {   /* ring full: PS3_FTRACE span, a = 4 */
        const int ft = PS3_FT_ON();
        const uint64_t t0 = ft ? ps3_ft_now() : 0;
        const double w0 = vk_pp_on() ? vk_pp_ms_now() : 0.0;
        pthread_cond_signal(&s_sq.cv_work);
        while (s_sq.put - s_sq.done >= VK_SQ_CAP) pthread_cond_wait(&s_sq.cv_done, &s_sq.mu);
        if (w0 != 0.0) s_pp_qwait_ms[0] += vk_pp_ms_now() - w0;
        if (ft) ps3_ft_span(PS3_FT_GPU_WAIT, 0, 4, 0, t0, ps3_ft_now());
    }
    s_sq.q[s_sq.put % VK_SQ_CAP] = cb;
    s_sq.put++;
    if (s_sq.put - s_sq.done >= every) pthread_cond_signal(&s_sq.cv_work);
    pthread_mutex_unlock(&s_sq.mu);
}
/* Wait until everything handed over has reached the queue. */
static void vk_sq_drain(void)
{
    if (s_sq.on <= 0) return;
    pthread_mutex_lock(&s_sq.mu);
    /* A sub-buffer may be waiting unannounced (VK_SUBMIT_WAKE_EVERY). */
    if (s_sq.done != s_sq.put) pthread_cond_signal(&s_sq.cv_work);
    if (s_sq.done != s_sq.put && vk_pp_on()) {
        const double w0 = vk_pp_ms_now();
        while (s_sq.done != s_sq.put) pthread_cond_wait(&s_sq.cv_done, &s_sq.mu);
        s_pp_qwait_ms[1] += vk_pp_ms_now() - w0;
    }
    while (s_sq.done != s_sq.put) pthread_cond_wait(&s_sq.cv_done, &s_sq.mu);
    if (s_sq.failed) { VK_LOG("vkQueueSubmit (sub-batch, submit thread) failed %d time(s)\n", s_sq.failed);
                       s_sq.failed = 0; }
    pthread_mutex_unlock(&s_sq.mu);
}

static VkResult vk_queue_submit(const VkSubmitInfo* si, VkFence fence)
{
    /* PS3_FTRACE: the submit thread's backlog, the queue lock and the driver's
     * vkQueueSubmit, as a "gpu wait" span with a = 3. */
    const int ft = PS3_FT_ON();
    const uint64_t t0 = ft ? ps3_ft_now() : 0;
    vk_sq_drain();
    const double w0 = vk_pp_on() ? vk_pp_ms_now() : 0.0;
    pthread_mutex_lock(&s_vk.queue_mu);
    const VkResult r = pvkQueueSubmit(s_vk.queue, 1, si, fence);
    pthread_mutex_unlock(&s_vk.queue_mu);
    if (w0 != 0.0) s_pp_qwait_ms[2] += vk_pp_ms_now() - w0;
    if (ft) {
        const uint64_t t1 = ps3_ft_now();
        if (t1 - t0 >= ps3_ft_min_ns()) ps3_ft_span(PS3_FT_GPU_WAIT, 0, 3, 0, t0, t1);
    }
    return r;
}

/* Drift-free, zero-spin frame pacer (PS3_FPS_CAP=30, etc.). Prevents menus
 * and light scenes from running uncapped and pre-heating mobile SoCs before
 * heavy open-world frames; adds zero delay whenever a frame is already late. */
static void vk_fps_cap_pace(void)
{
#if !defined(_WIN32)
    static int64_t s_period_ns = -1;
    if (__builtin_expect(s_period_ns < 0, 0)) {
        const char* e = getenv("PS3_FPS_CAP");
        const double fps = (e && *e) ? atof(e) : 0.0;
        s_period_ns = (fps >= 1.0 && fps <= 240.0) ? (int64_t)(1e9 / fps) : 0;
        if (s_period_ns > 0)
            VK_LOG("frame pacer: PS3_FPS_CAP=%.1f (%.2f ms)\n", fps, (double)s_period_ns * 1e-6);
    }
    if (!s_period_ns) return;
    static int64_t s_next_ns = 0;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    const int64_t now = (int64_t)ts.tv_sec * 1000000000ll + ts.tv_nsec;
    if (s_next_ns > now) {
        const int64_t rem = s_next_ns - now;
        struct timespec req = { (time_t)(rem / 1000000000ll), (long)(rem % 1000000000ll) };
        nanosleep(&req, NULL);
        s_next_ns += s_period_ns;
    } else {
        /* Behind schedule: present immediately and re-anchor to avoid burst catchup. */
        s_next_ns = now + s_period_ns;
    }
#endif
}

static VkResult vk_queue_present(const VkPresentInfoKHR* pi)
{
    vk_fps_cap_pace();
    vk_sq_drain();
    pthread_mutex_lock(&s_vk.queue_mu);
    const VkResult r = pvkQueuePresentKHR(s_vk.queue, pi);
    pthread_mutex_unlock(&s_vk.queue_mu);
    return r;
}

static void vk_device_idle(void)
{
    if (!s_vk.device || !pvkDeviceWaitIdle) return;
    vk_sq_drain();
    pthread_mutex_lock(&s_vk.queue_mu);
    pvkDeviceWaitIdle(s_vk.device);
    pthread_mutex_unlock(&s_vk.queue_mu);
}

/* A full execution and memory dependency on everything submitted before
 * this command buffer, the present's copy included. */
static void vk_cmd_after_everything(VkCommandBuffer cb)
{
    VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                           .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                           .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT };
    pvkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                          VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
}

/* VK_PRESENT_PROF: the GPU time of the walker's submit-and-wait batches, from
 * a timestamp at vk_begin and one before the submit (the batch's sub-buffers
 * in between run in queue order), read once the fence has signalled. */
static struct { int ok; VkQueryPool pool; double ns_per_tick; int armed; double gpu_ms; } s_ts = { .ok = -1 };
static int vk_pp_on(void);
static int vk_ts_ready(void)
{
    if (s_ts.ok >= 0) return s_ts.ok;
    s_ts.ok = 0;
    if (!vk_pp_on() || !pvkCreateQueryPool) return 0;
    VkPhysicalDeviceProperties p; pvkGetPhysicalDeviceProperties(s_vk.phys, &p);
    u32 n = 0; pvkGetPhysicalDeviceQueueFamilyProperties(s_vk.phys, &n, NULL);
    VkQueueFamilyProperties qf[16]; if (n > 16) n = 16;
    pvkGetPhysicalDeviceQueueFamilyProperties(s_vk.phys, &n, qf);
    if (s_vk.queue_family >= n || !qf[s_vk.queue_family].timestampValidBits || p.limits.timestampPeriod <= 0.0f) {
        VK_LOG("present profile: no GPU timestamps on this queue\n");
        return 0;
    }
    VkQueryPoolCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                                 .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 8 };   /* a pair per frame slot */
    if (pvkCreateQueryPool(s_vk.device, &ci, NULL, &s_ts.pool) != VK_SUCCESS) return 0;
    s_ts.ns_per_tick = p.limits.timestampPeriod;
    s_ts.ok = 1;
    return 1;
}

static int vk_begin(void)
{
    if (s_eb_pending) vk_eng_flush();
    VK_CHECK(pvkResetCommandBuffer(s_vk.cmd, 0), "vkResetCommandBuffer");
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    VK_CHECK(pvkBeginCommandBuffer(s_vk.cmd, &bi), "vkBeginCommandBuffer");
    if (vk_ts_ready()) {
        pvkCmdResetQueryPool(s_vk.cmd, s_ts.pool, s_ebf_qbase, 2);
        pvkCmdWriteTimestamp(s_vk.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, s_ts.pool, s_ebf_qbase);
        s_ts.armed = 1;
    }
    /* A present's copy may still be reading the surface this frame is about
     * to draw over: order everything here after it. Set only by a present,
     * which never runs alongside the walker's recording. */
    if (s_vk.present_order) { vk_cmd_after_everything(s_vk.cmd); s_vk.present_order = 0; }
    return 0;
}

/* VK_PRESENT_PROF: which call sites wait, by source line. */
static struct { int line; unsigned n; } s_pp_sites[16];
static void vk_pp_site(int line)
{
    for (int i = 0; i < 16; i++) {
        if (s_pp_sites[i].line == line) { s_pp_sites[i].n++; return; }
        if (!s_pp_sites[i].line) { s_pp_sites[i].line = line; s_pp_sites[i].n = 1; return; }
    }
}
static struct { int line; unsigned n; } s_pp_fsites[16];
static void vk_pp_fsite(int line)
{
    for (int i = 0; i < 16; i++) {
        if (s_pp_fsites[i].line == line) { s_pp_fsites[i].n++; return; }
        if (!s_pp_fsites[i].line) { s_pp_fsites[i].line = line; s_pp_fsites[i].n = 1; return; }
    }
}
/* A CPU wait for a GPU fence, as a PS3_FTRACE "gpu wait" span (a = 0 the
 * RSX thread's submit-and-wait, 2 a batch ring slot, 1 presentation; b = the
 * calling line), so the timeline shows what part of an RSX drain is the GPU. */
static VkResult vk_wait_fence_ft(VkFence* f, uint32_t a, int line)
{
    const int ft = PS3_FT_ON();
    const uint64_t t0 = ft ? ps3_ft_now() : 0;
    const VkResult r = pvkWaitForFences(s_vk.device, 1, f, VK_TRUE, UINT64_MAX);
    if (ft) {
        const uint64_t t1 = ps3_ft_now();
        if (t1 - t0 >= ps3_ft_min_ns()) ps3_ft_span(PS3_FT_GPU_WAIT, 0, a, (uint32_t)line, t0, t1);
    }
    return r;
}

static int vk_submit_and_wait_at(int line)
{
    s_pp_sync_waits++;
    vk_pp_site(line);
    const int ts = s_ts.armed > 0;
    const u32 qb = s_ebf_qbase;
    if (ts) pvkCmdWriteTimestamp(s_vk.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s_ts.pool, qb + 1u);
    s_ts.armed = 0;
    VK_CHECK(pvkEndCommandBuffer(s_vk.cmd), "vkEndCommandBuffer");
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                        .commandBufferCount = 1, .pCommandBuffers = &s_vk.cmd };
    VK_CHECK(pvkResetFences(s_vk.device, 1, &s_vk.fence), "vkResetFences");
    VK_CHECK(vk_queue_submit(&si, s_vk.fence), "vkQueueSubmit");
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    VK_CHECK(vk_wait_fence_ft(&s_vk.fence, 0, line), "vkWaitForFences");
    clock_gettime(CLOCK_MONOTONIC, &t1);
    s_pp_fence_ms += (double)(t1.tv_sec - t0.tv_sec) * 1000.0 + (double)(t1.tv_nsec - t0.tv_nsec) / 1e6;
    if (ts) {
        uint64_t q[2];
        if (pvkGetQueryPoolResults(s_vk.device, s_ts.pool, qb, 2, sizeof q, q, sizeof q[0],
                                   VK_QUERY_RESULT_64_BIT) == VK_SUCCESS && q[1] >= q[0])
            s_ts.gpu_ms += (double)(q[1] - q[0]) * s_ts.ns_per_tick / 1e6;
    }
    s_sync_serial = ++s_sub_seq;    /* this fence covers every earlier submission */
    vk_ebf_all_done();
    return 0;
}
#define vk_submit_and_wait() vk_submit_and_wait_at(__LINE__)

/* Order this command buffer's use of an image after everything submitted
 * before it; from UNDEFINED it is also the one-time move to GENERAL. */
static void vk_barrier_image_on(VkCommandBuffer cb, VkImage img, VkImageAspectFlags aspect,
                                VkImageLayout old_layout)
{
    VkImageMemoryBarrier b = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        .oldLayout = old_layout, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = img,
        .subresourceRange = { aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS },
    };
    pvkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                          VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, 1, &b);
}

static void vk_barrier_image(VkImage img, VkImageAspectFlags aspect, VkImageLayout old_layout)
{
    vk_barrier_image_on(s_vk.cmd, img, aspect, old_layout);
}

/* ---------------------------------------------------------------------------
 * Texture unit 0
 * -------------------------------------------------------------------------*/
static void vk_write_texture_descriptor(void)
{
    VkDescriptorImageInfo ii = { .sampler = s_vk.sampler,
                                 .imageView = s_vk.tex_ready[0] ? s_vk.tex[0].view
                                                                : s_vk.dummy.view,
                                 .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
    VkWriteDescriptorSet w = { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                               .dstSet = s_vk.desc_set, .dstBinding = 0,
                               .descriptorCount = 1,
                               .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                               .pImageInfo = &ii };
    pvkUpdateDescriptorSets(s_vk.device, 1, &w, 0, NULL);
}

/* Replace *dst with an RGBA8 image of `nlv` levels: level m is lw[m] x lh[m]
 * texels, tightly packed, the levels one after another in `rgba`. */
static int vk_upload_texture_levels(vk_image* dst, const u8* rgba,
                                    const u32* lw, const u32* lh, u32 nlv)
{
    VkBufferImageCopy regions[RSX_MAX_TEXTURE_LEVELS];
    if (!nlv || nlv > RSX_MAX_TEXTURE_LEVELS) return -1;
    VkDeviceSize total = 0;
    for (u32 m = 0; m < nlv; m++) {
        regions[m] = (VkBufferImageCopy){
            .bufferOffset = total,
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1 },
            .imageExtent = { lw[m], lh[m], 1 },
        };
        total += (VkDeviceSize)lw[m] * lh[m] * 4u;
    }
    vk_buffer staging = {0};
    if (vk_create_host_buffer(&staging, total, VK_BUFFER_USAGE_TRANSFER_SRC_BIT) ||
        !staging.coherent) {
        vk_destroy_buffer(&staging); return -1;
    }
    memcpy(staging.ptr, rgba, (size_t)total);

    vk_image fresh = {0};
    if (vk_create_image_levels(&fresh, VK_FORMAT_R8G8B8A8_UNORM, lw[0], lh[0], nlv,
                               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                               VK_IMAGE_ASPECT_COLOR_BIT)) {
        vk_destroy_image(&fresh); vk_destroy_buffer(&staging); return -1;
    }
    int rc = vk_begin();
    if (!rc) {
        vk_barrier_image(fresh.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
        pvkCmdCopyBufferToImage(s_vk.cmd, staging.buf, fresh.img, VK_IMAGE_LAYOUT_GENERAL,
                                nlv, regions);
        rc = vk_submit_and_wait();
    }
    vk_destroy_buffer(&staging);
    if (rc) { vk_destroy_image(&fresh); return -1; }

    vk_destroy_image(dst);          /* idle: every submission is waited on */
    *dst = fresh;
    return 0;
}

static int vk_upload_texture(vk_image* dst, const u8* rgba, u32 w, u32 h)
{
    return vk_upload_texture_levels(dst, rgba, &w, &h, 1);
}

/* NV4097_SET_TEXTURE_ADDRESS wrap field, one per axis -- the table the Metal
 * backend and the live draw engine use: 1 WRAP, 2 MIRROR, 3 CLAMP_TO_EDGE,
 * 4 BORDER, 5 CLAMP, 6..8 MIRROR_ONCE. Vulkan 1.0 has MIRROR_CLAMP_TO_EDGE
 * only behind an extension, so the MIRROR_ONCE family clamps to edge here --
 * exact for texcoords in [0,1], the mirrored half is what is lost. */
static VkSamplerAddressMode vk_gcm_wrap(u32 w)
{
    switch (w & 0xFu) {
    case 1:  return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    case 2:  return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    case 4:  return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    default: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;      /* 3, 5..8, unset */
    }
}

/* A unit's sampler from its registers, decoded as the Metal backend's
 * samp_slot_for does: SET_TEXTURE_FILTER min at [18:16] (1 NEAREST,
 * 2 LINEAR, 3..6 the four nearest/linear x nearest/linear-mip pairs), mag at
 * [26:24]; SET_TEXTURE_CONTROL0 max LOD at [18:7], min LOD at [30:19], 4.8
 * fixed point. The LOD bias (FILTER [12:0]) is not applied, as in Metal.
 * VK_NULL_HANDLE on failure: the caller falls back to `sampler`. */
static VkSampler vk_unit_sampler(const rsx_texture_state* t)
{
    const u32 minf = (t->filter >> 16) & 7u, magf = (t->filter >> 24) & 7u;
    const u32 lod  = (t->control0 >> 7) & 0xFFFFFFu;       /* max then min LOD */
    const u64 key  = (u64)minf | ((u64)magf << 3)
                   | ((u64)(t->address & 0x000F0F0Fu) << 6) | ((u64)lod << 26);
    for (u32 i = 0; i < s_vk.samp_count; i++)
        if (s_vk.samp_cache[i].key == key) return s_vk.samp_cache[i].s;
    if (s_vk.samp_count >= VK_SAMPLER_CACHE) return VK_NULL_HANDLE;

    const rsx_tex_filter tf = rsx_tex_filter_decode(t->filter);
    const int mip_present = tf.mip_present;
    const int mip_linear  = tf.mip_linear;
    /* A min filter with no mip term samples level 0 only: pin the range. */
    const float min_lod = (float)((t->control0 >> 19) & 0xFFFu) / 256.0f;
    float max_lod = mip_present ? (float)((t->control0 >> 7) & 0xFFFu) / 256.0f : 0.0f;
    if (max_lod < min_lod) max_lod = min_lod;
    VkSamplerCreateInfo sci = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = tf.mag_linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
        .minFilter = tf.min_linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
        .mipmapMode = mip_linear ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = vk_gcm_wrap(t->address),
        .addressModeV = vk_gcm_wrap(t->address >> 8),
        .addressModeW = vk_gcm_wrap(t->address >> 16),
        .minLod = min_lod, .maxLod = max_lod,
        .borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
    };
    VkSampler smp = VK_NULL_HANDLE;
    if (pvkCreateSampler(s_vk.device, &sci, NULL, &smp) != VK_SUCCESS) return VK_NULL_HANDLE;
    s_vk.samp_cache[s_vk.samp_count].key = key;
    s_vk.samp_cache[s_vk.samp_count].s   = smp;
    s_vk.samp_count++;
    return smp;
}

/* One level of a guest texture into tightly packed RGBA8, with the null
 * backend's decode (rsx_null_backend.c, nullsw_bind_texture): formats that
 * decode to fewer than four bytes are splayed, alpha forced opaque. */
static int vk_decode_level_rgba8(u8* dst, const u8* src, u32 w, u32 h,
                                 const rsx_tex_layout* tl)
{
    const u32 pitch = w * 4u;
    if (tl->fmt == RSX_TEXFMT_R8G8B8A8) {
        rsx_texture_decode(dst, pitch, src, w, h, tl, rsx_texture_argb_is_rgba());
        return 0;
    }
    const u32 srcp = tl->row_bytes;
    u8* tmp = (u8*)malloc((size_t)srcp * h);
    if (!tmp) return -1;
    rsx_texture_decode(tmp, srcp, src, w, h, tl, 0);
    for (u32 y = 0; y < h; y++)
        for (u32 x = 0; x < w; x++) {
            const u8* sp = tmp + (size_t)y * srcp + (size_t)x * tl->bytes_per_texel;
            u8* dp = dst + (size_t)y * pitch + (size_t)x * 4u;
            dp[0] = sp[0];
            dp[1] = tl->bytes_per_texel > 1 ? sp[1] : sp[0];
            dp[2] = tl->bytes_per_texel > 2 ? sp[2] : sp[0];
            dp[3] = 255;
        }
    free(tmp);
    return 0;
}

/* Unit `unit` has nothing usable bound. The fallback path's descriptor only
 * ever shows unit 0, so only that one needs rewriting. */
static void vk_tex_off(u32 unit)
{
    s_vk.tex_ready[unit] = 0;
    s_vk.tex_sampler[unit] = VK_NULL_HANDLE;
    if (unit == 0) vk_write_texture_descriptor();
}

/* Same decode as the headless null backend (rsx_null_backend.c,
 * nullsw_bind_texture), so both backends sample identical texels. */
static void vk_cb_bind_texture(void* ud, u32 unit, const rsx_texture_state* t)
{
    (void)ud;
    if (unit >= RSX_MAX_TEXTURES || !t || !s_vk.device) return;
    if (!(t->control0 & 0x80000000u) || !t->offset) { vk_tex_off(unit); return; }

    u32 w = (t->image_rect >> 16) & 0xFFFFu;
    u32 h =  t->image_rect        & 0xFFFFu;
    if (!w || !h || w > 4096u || h > 4096u) { vk_tex_off(unit); return; }

    u32 ea = cellGcmResolveLocated((t->format & 3u) == 1u, t->offset);
    if (!vm_base || ea == 0xFFFFFFFFu) { vk_tex_off(unit); return; }
    const u32 fmt = (t->format >> 8) & 0xFFu;

    /* The whole mip chain, as the Metal backend reads it: SET_TEXTURE_FORMAT's
     * level count above bit 15 and SET_TEXTURE_CONTROL3's row pitch, laid out
     * by the shared rsx_texture_mip_chain() (which clamps the count to what
     * the dimensions allow). Cube maps are not handled yet: face 0 only. */
    const u32 levels    = (t->format >> 16) & 0xFFFFu;
    const u32 row_pitch = t->control3 & 0xFFFFFu;
    rsx_tex_level lv[RSX_MAX_TEXTURE_LEVELS];
    const u32 nlv = rsx_texture_mip_chain(fmt, w, h, levels, row_pitch, lv);
    if (!nlv || lv[0].tl.compressed) { vk_tex_off(unit); return; }   /* no BC path yet */

    size_t total = 0, off[RSX_MAX_TEXTURE_LEVELS];
    u32 lw[RSX_MAX_TEXTURE_LEVELS], lh[RSX_MAX_TEXTURE_LEVELS];
    for (u32 m = 0; m < nlv; m++) {
        off[m] = total;
        lw[m] = lv[m].w; lh[m] = lv[m].h;
        total += (size_t)lv[m].w * lv[m].h * 4u;
    }
    u8* buf = (u8*)malloc(total);
    if (!buf) { vk_tex_off(unit); return; }
    for (u32 m = 0; m < nlv; m++)
        if (vk_decode_level_rgba8(buf + off[m], vm_base + ea + lv[m].offset,
                                  lv[m].w, lv[m].h, &lv[m].tl)) {
            free(buf); vk_tex_off(unit); return;
        }
    s_vk.tex_ready[unit] = vk_upload_texture_levels(&s_vk.tex[unit], buf, lw, lh, nlv) == 0;
    free(buf);
    s_vk.tex_sampler[unit] = s_vk.tex_ready[unit] ? vk_unit_sampler(t) : VK_NULL_HANDLE;
    if (unit == 0) vk_write_texture_descriptor();
}

/* ---------------------------------------------------------------------------
 * Render pass, framebuffer, pipelines
 * -------------------------------------------------------------------------*/
static int vk_pick_depth_format(void)
{
    /* With stencil first -- titles use it for shadows, reflections and UI
     * masks -- and D32 first within each group: a D32 depth aspect copies out
     * as 32-bit floats, which is what depth snapshots are built from. */
    static const VkFormat candidates[] = {
        VK_FORMAT_D32_SFLOAT_S8_UINT, VK_FORMAT_D24_UNORM_S8_UINT,
        VK_FORMAT_D32_SFLOAT, VK_FORMAT_X8_D24_UNORM_PACK32, VK_FORMAT_D16_UNORM
    };
    const VkFormatFeatureFlags need = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                      VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    /* VK_DEPTH_FORMAT=d24: skip the D32 formats. Dolphin (DriverDetails
     * BUG_BROKEN_D32F_CLEAR) found 32-bit depth clears have no effect on
     * every Qualcomm Adreno Vulkan driver and uses D24S8 there. */
    const char* df = getenv("VK_DEPTH_FORMAT");
    const int skip_d32 = df && (df[0] == 'd' || df[0] == 'D') && df[1] == '2' && df[2] == '4';
    for (size_t i = 0; i < sizeof candidates / sizeof candidates[0]; i++) {
        VkFormatProperties fp;
        if (skip_d32 && (candidates[i] == VK_FORMAT_D32_SFLOAT_S8_UINT || candidates[i] == VK_FORMAT_D32_SFLOAT)) continue;
        pvkGetPhysicalDeviceFormatProperties(s_vk.phys, candidates[i], &fp);
        if ((fp.optimalTilingFeatures & need) == need) {
            s_vk.depth_format = candidates[i]; goto chosen;
        }
    }
    /* TRANSFER_DST is a 1.1 format feature bit; 1.0 drivers may not report
     * it although clears work. Retry on the attachment bit alone. */
    for (size_t i = 0; i < sizeof candidates / sizeof candidates[0]; i++) {
        VkFormatProperties fp;
        pvkGetPhysicalDeviceFormatProperties(s_vk.phys, candidates[i], &fp);
        if (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) {
            s_vk.depth_format = candidates[i]; goto chosen;
        }
    }
    VK_LOG("no usable depth format\n");
    return -1;
chosen:
    s_vk.depth_aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
    if (s_vk.depth_format == VK_FORMAT_D32_SFLOAT_S8_UINT ||
        s_vk.depth_format == VK_FORMAT_D24_UNORM_S8_UINT)
        s_vk.depth_aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;
    return 0;
}

static int vk_create_render_pass(void)
{
    VkAttachmentDescription att[2] = {
        { .format = VK_FORMAT_R8G8B8A8_UNORM, .samples = VK_SAMPLE_COUNT_1_BIT,
          .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
          .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
          .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
          .initialLayout = VK_IMAGE_LAYOUT_GENERAL, .finalLayout = VK_IMAGE_LAYOUT_GENERAL },
        { .format = s_vk.depth_format, .samples = VK_SAMPLE_COUNT_1_BIT,
          .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
          .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_LOAD,     /* ignored without stencil */
          .stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE,
          .initialLayout = VK_IMAGE_LAYOUT_GENERAL, .finalLayout = VK_IMAGE_LAYOUT_GENERAL },
    };
    VkAttachmentReference cref = { 0, VK_IMAGE_LAYOUT_GENERAL };
    VkAttachmentReference dref = { 1, VK_IMAGE_LAYOUT_GENERAL };
    VkSubpassDescription sub = { .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
                                 .colorAttachmentCount = 1, .pColorAttachments = &cref,
                                 .pDepthStencilAttachment = &dref };
    VkRenderPassCreateInfo rci = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
                                   .attachmentCount = 2, .pAttachments = att,
                                   .subpassCount = 1, .pSubpasses = &sub };
    VK_CHECK(pvkCreateRenderPass(s_vk.device, &rci, NULL, &s_vk.render_pass), "vkCreateRenderPass");

    VkImageView views[2] = { s_vk.color.view, s_vk.depth.view };
    VkFramebufferCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
                                    .renderPass = s_vk.render_pass, .attachmentCount = 2,
                                    .pAttachments = views, .width = s_vk.width,
                                    .height = s_vk.height, .layers = 1 };
    VK_CHECK(pvkCreateFramebuffer(s_vk.device, &fci, NULL, &s_vk.framebuffer), "vkCreateFramebuffer");
    return 0;
}

static int vk_create_shader(const uint32_t* code, size_t bytes, VkShaderModule* out)
{
    VkShaderModuleCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                    .codeSize = bytes, .pCode = code };
    VK_CHECK(pvkCreateShaderModule(s_vk.device, &ci, NULL, out), "vkCreateShaderModule");
    return 0;
}

static int vk_create_pipeline_objects(void)
{
    if (vk_create_shader(rsx_vk_fallback_vert_spv, sizeof rsx_vk_fallback_vert_spv, &s_vk.vs) ||
        vk_create_shader(rsx_vk_fallback_frag_spv, sizeof rsx_vk_fallback_frag_spv, &s_vk.fs))
        return -1;

    VkDescriptorSetLayoutBinding bind = {
        .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT };
    VkDescriptorSetLayoutCreateInfo lci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1, .pBindings = &bind };
    VK_CHECK(pvkCreateDescriptorSetLayout(s_vk.device, &lci, NULL, &s_vk.set_layout),
             "vkCreateDescriptorSetLayout");

    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1 };
    VkDescriptorPoolCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                       .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps };
    VK_CHECK(pvkCreateDescriptorPool(s_vk.device, &pci, NULL, &s_vk.desc_pool), "vkCreateDescriptorPool");
    VkDescriptorSetAllocateInfo dai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                        .descriptorPool = s_vk.desc_pool,
                                        .descriptorSetCount = 1, .pSetLayouts = &s_vk.set_layout };
    VK_CHECK(pvkAllocateDescriptorSets(s_vk.device, &dai, &s_vk.desc_set), "vkAllocateDescriptorSets");

    VkPushConstantRange pcr = { VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(int32_t) };
    VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                        .setLayoutCount = 1, .pSetLayouts = &s_vk.set_layout,
                                        .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
    VK_CHECK(pvkCreatePipelineLayout(s_vk.device, &plci, NULL, &s_vk.pipe_layout),
             "vkCreatePipelineLayout");

    /* Nearest + repeat: the null backend's point sample with wrapping. */
    VkSamplerCreateInfo sci = { .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                                .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST,
                                .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                                .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
                                .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
                                .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
                                .maxLod = 0.0f };
    VK_CHECK(pvkCreateSampler(s_vk.device, &sci, NULL, &s_vk.sampler), "vkCreateSampler");
    sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
    sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (pvkCreateSampler(s_vk.device, &sci, NULL, &s_vk.sampler_linear_clamp) != VK_SUCCESS)
        s_vk.sampler_linear_clamp = VK_NULL_HANDLE;

    /* A 1x1 magenta dummy keeps the descriptor valid before any bind --
     * the same "not bound" colour the null backend's sampler returns. */
    static const u8 magenta[4] = { 0xFF, 0x00, 0xFF, 0xFF };
    if (vk_upload_texture(&s_vk.dummy, magenta, 1, 1)) return -1;
    vk_write_texture_descriptor();
    return 0;
}

/* NV4097 depth function is the GL enum 0x200 NEVER .. 0x207 ALWAYS, which is
 * VkCompareOp 0..7 in the same order. Anything else passes, as in the null
 * and D3D12 backends (including the 1 rsx_state_init seeds). */
static u32 vk_compare_slot(u32 gl_func)
{
    return (gl_func >= 0x200u && gl_func <= 0x207u) ? gl_func - 0x200u
                                                    : (u32)VK_COMPARE_OP_ALWAYS;
}

static VkPipeline vk_get_pipeline(int ztest, int zwrite, u32 cmp)
{
    u32 slot = ((u32)ztest * 2u + (u32)zwrite) * 8u + cmp;
    if (s_vk.pipelines[slot]) return s_vk.pipelines[slot];

    VkPipelineShaderStageCreateInfo stages[2] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = s_vk.vs, .pName = "main" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = s_vk.fs, .pName = "main" },
    };
    VkVertexInputBindingDescription vb = { 0, sizeof(vk_vertex), VK_VERTEX_INPUT_RATE_VERTEX };
    VkVertexInputAttributeDescription va[3] = {
        { 0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(vk_vertex, pos) },
        { 1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(vk_vertex, col) },
        { 2, 0, VK_FORMAT_R32G32_SFLOAT,       offsetof(vk_vertex, uv)  },
    };
    VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &vb,
        .vertexAttributeDescriptionCount = 3, .pVertexAttributeDescriptions = va };
    VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST };
    VkPipelineViewportStateCreateInfo vp = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1, .scissorCount = 1 };
    /* No culling: the null backend fills both windings. */
    VkPipelineRasterizationStateCreateInfo rs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f };
    VkPipelineMultisampleStateCreateInfo ms = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT };
    VkPipelineDepthStencilStateCreateInfo ds = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = ztest ? VK_TRUE : VK_FALSE,
        .depthWriteEnable = zwrite ? VK_TRUE : VK_FALSE,
        .depthCompareOp = (VkCompareOp)cmp };
    VkPipelineColorBlendAttachmentState cba = { .colorWriteMask = 0xF };
    VkPipelineColorBlendStateCreateInfo cb = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1, .pAttachments = &cba };
    VkDynamicState dyn[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dy = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 2, .pDynamicStates = dyn };
    VkGraphicsPipelineCreateInfo gci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2, .pStages = stages, .pVertexInputState = &vi,
        .pInputAssemblyState = &ia, .pViewportState = &vp, .pRasterizationState = &rs,
        .pMultisampleState = &ms, .pDepthStencilState = &ds, .pColorBlendState = &cb,
        .pDynamicState = &dy, .layout = s_vk.pipe_layout, .renderPass = s_vk.render_pass,
        .subpass = 0 };
    VkPipeline p = VK_NULL_HANDLE;
    VkResult r = vk_create_graphics_pipeline(&gci, &p);
    if (r != VK_SUCCESS) { VK_LOG("vkCreateGraphicsPipelines failed (%d)\n", (int)r); return VK_NULL_HANDLE; }
    s_vk.pipelines[slot] = p;
    return p;
}

/* ---------------------------------------------------------------------------
 * Draw path
 * -------------------------------------------------------------------------*/
static void vk_cb_track_state(void* ud, const rsx_state* state)
{
    (void)ud; s_vk.state = state;
}

static int vk_push_vertex(const float pos[4], const float col[4], const float uv[4])
{
    if (s_vk.cpu_count == s_vk.cpu_cap) {
        size_t cap = s_vk.cpu_cap ? s_vk.cpu_cap * 2 : 1024;
        vk_vertex* n = (vk_vertex*)realloc(s_vk.cpu_verts, cap * sizeof *n);
        if (!n) return -1;
        s_vk.cpu_verts = n; s_vk.cpu_cap = cap;
    }
    vk_vertex* v = &s_vk.cpu_verts[s_vk.cpu_count++];
    memcpy(v->pos, pos, sizeof v->pos);
    memcpy(v->col, col, sizeof v->col);
    v->uv[0] = uv[0]; v->uv[1] = uv[1];
    return 0;
}

/* One triangle, colour from its first vertex (the null backend's flat shade). */
static void vk_emit_tri(const rsx_state* st, u32 i0, u32 i1, u32 i2)
{
    float p[3][4], uv[3][4], col[4];
    rsx_fetch_attrib(st, 0, i0, p[0]);
    rsx_fetch_attrib(st, 0, i1, p[1]);
    rsx_fetch_attrib(st, 0, i2, p[2]);
    rsx_fetch_attrib(st, 3, i0, col);
    rsx_fetch_attrib(st, 8, i0, uv[0]);
    rsx_fetch_attrib(st, 8, i1, uv[1]);
    rsx_fetch_attrib(st, 8, i2, uv[2]);
    for (int k = 0; k < 3; k++) vk_push_vertex(p[k], col, uv[k]);
}

/* Called once per expanded triangle: the fixed-function path records the
 * null backend's flat-shaded vertex, the guest path all sixteen attributes. */
typedef void (*vk_tri_fn)(const rsx_state* st, u32 i0, u32 i1, u32 i2);

/* Primitive expansion, identical to the null backend's draw_prim(). */
static void vk_expand(const rsx_state* st, u32 prim, u32 first, u32 count, vk_tri_fn emit)
{
    switch (prim) {
    case RSX_PRIMITIVE_TRIANGLES:
        for (u32 i = 0; i + 2 < count; i += 3) emit(st, first + i, first + i + 1, first + i + 2);
        break;
    case RSX_PRIMITIVE_TRIANGLE_STRIP:
        for (u32 i = 0; i + 2 < count; i++)
            emit(st, first + i, first + i + 1 + (i & 1), first + i + 2 - (i & 1));
        break;
    case RSX_PRIMITIVE_TRIANGLE_FAN:
    case RSX_PRIMITIVE_POLYGON:
        for (u32 i = 1; i + 1 < count; i++) emit(st, first, first + i, first + i + 1);
        break;
    case RSX_PRIMITIVE_QUADS:
        for (u32 i = 0; i + 3 < count; i += 4) {
            emit(st, first + i, first + i + 1, first + i + 2);
            emit(st, first + i, first + i + 2, first + i + 3);
        }
        break;
    case RSX_PRIMITIVE_QUAD_STRIP:
        for (u32 i = 0; i + 3 < count; i += 2) {
            emit(st, first + i, first + i + 1, first + i + 3);
            emit(st, first + i, first + i + 3, first + i + 2);
        }
        break;
    default:
        break;   /* points and lines: no coverage, as in the null backend */
    }
}

static int vk_ensure_vertex_buffer(VkDeviceSize bytes)
{
    if (s_vk.vertices.buf && s_vk.vertices.size >= bytes) return 0;
    VkDeviceSize size = s_vk.vertices.size ? s_vk.vertices.size : 64 * 1024;
    while (size < bytes) size *= 2;
    vk_destroy_buffer(&s_vk.vertices);   /* idle: every submission is waited on */
    if (vk_create_host_buffer(&s_vk.vertices, size, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)) return -1;
    if (!s_vk.vertices.coherent) { VK_LOG("vertex memory is not host-coherent\n"); return -1; }
    return 0;
}

/* ---------------------------------------------------------------------------
 * Guest programs (stage V3)
 *
 * With the HLSL -> SPIR-V translator built and PS3RECOMP_VK_GUEST_PROGRAMS=1,
 * a draw runs the guest's own vertex and fragment programs, as the Metal
 * backend's guest path does and keyed the same way: decompiled to HLSL by the
 * shared decompilers, translated by rsx_shader_spirv.cpp, cached per program.
 * Constants use the Metal/D3D12 layout: VPConst is the 512 transform
 * constants plus the viewport epilogue, PSConstants the fragment program's
 * inline constants plus fp_alpha.
 *
 * Vertices are still fetched and expanded on the CPU through the shared
 * rsx_fetch_attrib(), now all sixteen attributes (a disabled one reads its
 * constant register, as on the hardware). Every RSX vertex format therefore
 * arrives as float4, and the pipeline has one fixed input layout: location n
 * is attribute n, which is what the vertex decompiler declares.
 *
 * A program that needs a cube map or a vertex texture falls back to the
 * fixed-function path, with a message. Not honoured on this path yet: the RSX
 * viewport and scissor (the whole target is used, as on the fallback path),
 * blending, stencil, culling, per-unit sampler state.
 * -------------------------------------------------------------------------*/
#define VK_VP_CACHE      256
#define VK_FP_CACHE      512
#define VK_GPIPE_CACHE   512
#define VK_FP_MAX_BYTES  4096u              /* bound on a fragment program, as Metal/D3D12 */
#define VK_HLSL_BYTES    (256u * 1024u)
#define VK_SPV_WORDS     (256u * 1024u)
#define VK_VPCONST_BYTES ((RSX_MAX_VERTEX_CONSTANTS + 2u) * 16u)
#define VK_GUEST_ATTRS   16u
#define VK_GUEST_FLOATS  (VK_GUEST_ATTRS * 4u)   /* per vertex */

typedef struct { u32 hash; VkShaderModule mod; } vk_vp_entry;
typedef struct { u64 key; VkShaderModule mod; u32 nconst; } vk_fp_entry;
typedef struct { int vs, fs; u32 depth_key; VkPipeline pipe; } vk_gpipe_entry;

static struct {
    int                   on;
    char*                 hlsl;
    u32*                  spv;
    char                  log[4096];
    VkDescriptorSetLayout set_layout;
    VkPipelineLayout      pipe_layout;
    VkDescriptorPool      pool;
    VkDescriptorSet       set;
    vk_buffer             ubo;              /* VPConst at 0, PSConstants at ps_off */
    VkDeviceSize          ps_off;
    VkDeviceSize          max_ubo_range;
    vk_buffer             vertices;
    float*                cpu;
    size_t                cpu_cap, cpu_count;   /* in vertices */
    vk_vp_entry           vp[VK_VP_CACHE];     u32 vp_count;
    vk_fp_entry           fp[VK_FP_CACHE];     u32 fp_count;
    vk_gpipe_entry        pipes[VK_GPIPE_CACHE]; u32 pipe_count;
    rsx_fp_constant_block consts;
    u32                   draws, last_draws;
    u32                   warned;
} s_g;

int rsx_vulkan_backend_guest_programs(void)
{
    const char* v = getenv("PS3RECOMP_VK_GUEST_PROGRAMS");
    return rsx_hlsl_to_spirv_available() && v && v[0] && v[0] != '0';
}

static u32 vk_fnv1a32(const u8* p, u32 n)
{
    u32 h = 2166136261u;
    for (u32 i = 0; i < n; i++) { h ^= p[i]; h *= 16777619u; }
    return h;
}

static u64 vk_fnv1a64(const void* d, size_t n, u64 h)
{
    const u8* p = (const u8*)d;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

/* Built from the registers, as the Metal and D3D12 backends do. */
static u32 vk_cube_mask(const rsx_state* st)
{
    u32 m = 0;
    for (u32 u = 0; u < RSX_MAX_TEXTURES; u++) {
        const rsx_texture_state* t = &st->textures[u];
        const u32 w = (t->image_rect >> 16) & 0xFFFFu, h = t->image_rect & 0xFFFFu;
        if ((t->control0 & 0x80000000u) && (t->format & 4u) && w && w == h) m |= 1u << u;
    }
    return m;
}

static u32 vk_vtex_mask(const rsx_state* st)
{
    u32 m = 0;
    for (u32 u = 0; u < RSX_MAX_VERTEX_TEXTURES; u++)
        if (st->vertex_textures[u].control0 & 0x80000000u) m |= 1u << u;
    return m;
}

static VkShaderModule vk_guest_module(const char* what, int stage)
{
    u32 n = 0;
    if (rsx_hlsl_to_spirv(s_g.hlsl, stage, s_g.spv, VK_SPV_WORDS, &n,
                          s_g.log, sizeof s_g.log) != 0) {
        VK_LOG("%s: %s\n", what, s_g.log);
        return VK_NULL_HANDLE;
    }
    VkShaderModuleCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                    .codeSize = (size_t)n * 4u, .pCode = s_g.spv };
    VkShaderModule m = VK_NULL_HANDLE;
    if (pvkCreateShaderModule(s_vk.device, &ci, NULL, &m) != VK_SUCCESS) {
        VK_LOG("%s: vkCreateShaderModule failed\n", what);
        return VK_NULL_HANDLE;
    }
    return m;
}

/* The vertex program, keyed on its own bytes to its end bit (as Metal). */
static int vk_vp_slot(const rsx_state* st)
{
    if (st->vp_ucode_bytes < 16) return -1;
    u32 vstart = st->transform_program_start * 16u;
    if (vstart >= st->vp_ucode_bytes) vstart = 0;
    const u8* uc = st->vp_ucode + vstart;
    const u32 avail = st->vp_ucode_bytes - vstart;
    const u32 instrs = rsx_vp_program_size_instrs(uc, avail);
    const u32 len = instrs ? instrs * 16u : avail;
    const u32 hash = vk_fnv1a32(uc, len);
    for (u32 i = 0; i < s_g.vp_count; i++)
        if (s_g.vp[i].hash == hash) return s_g.vp[i].mod ? (int)i : -1;
    if (s_g.vp_count >= VK_VP_CACHE) return -1;

    char what[64];
    snprintf(what, sizeof what, "vertex program %08X", hash);
    VkShaderModule m = VK_NULL_HANDLE;
    const int ni = rsx_vp_decompile_ex(uc, len, 0, s_g.hlsl, VK_HLSL_BYTES);
    if (ni <= 0) VK_LOG("%s: decompile failed (%d)\n", what, ni);
    else         m = vk_guest_module(what, RSX_SHADER_STAGE_VERTEX);
    if (s_g.vp_count < 32)
        VK_LOG("%s: %d instrs -> %s\n", what, ni, m ? "ok" : "FAILED (fixed-function instead)");
    const int slot = (int)s_g.vp_count++;
    s_g.vp[slot].hash = hash;
    s_g.vp[slot].mod  = m;
    return m ? slot : -1;
}

/* The fragment program, resolved and keyed as the Metal backend's
 * fp_slot_for: structure (inline constants live in PSConstants), export
 * width, and the alpha test patched into the source. No cube units here --
 * the caller has already sent those to the fixed-function path. */
static int vk_fp_slot(const rsx_state* st, const u8** uc)
{
    if (!vm_base || st->shader_program == 0) return -1;
    const u32 off = cellGcmResolveLocated((st->shader_program & 3u) == 1u,
                                          st->shader_program & ~3u);
    if (off == 0xFFFFFFFFu) return -1;
    *uc = vm_base + off;
    u64 key = rsx_fp_structural_hash(*uc, VK_FP_MAX_BYTES, 1469598103934665603ull);
    if (!key) return -1;                       /* malformed or unterminated */
    const u32 ctrl     = st->shader_control;
    const u32 ctrl_key = ctrl & CELL_GCM_SHADER_CONTROL_32_BITS_EXPORTS;
    const u32 alpha_en = (st->alpha_test_enable && st->alpha_func != 0x0207u) ? 1u : 0u;
    const u32 alpha_fn = alpha_en ? st->alpha_func : 0u;
    key = vk_fnv1a64(&ctrl_key, sizeof ctrl_key, key);
    key = vk_fnv1a64(&alpha_en, sizeof alpha_en, key);
    key = vk_fnv1a64(&alpha_fn, sizeof alpha_fn, key);
    for (u32 i = 0; i < s_g.fp_count; i++)
        if (s_g.fp[i].key == key) return s_g.fp[i].mod ? (int)i : -1;
    if (s_g.fp_count >= VK_FP_CACHE) return -1;

    char what[64];
    snprintf(what, sizeof what, "fragment program %016llX", (unsigned long long)key);
    VkShaderModule m = VK_NULL_HANDLE;
    u32 nconst = 0;
    int ni = rsx_fp_decompile_buffered_ex(*uc, VK_FP_MAX_BYTES, ctrl, 0,
                                          s_g.hlsl, VK_HLSL_BYTES, &nconst);
    if (ni > 0 && alpha_en &&
        rsx_fp_apply_alpha_test_buffered(s_g.hlsl, VK_HLSL_BYTES, st->alpha_func) < 0)
        ni = -1;
    if (ni <= 0) VK_LOG("%s: decompile failed (%d)\n", what, ni);
    else         m = vk_guest_module(what, RSX_SHADER_STAGE_FRAGMENT);
    if (s_g.fp_count < 32)
        VK_LOG("%s: %d instrs, %u constants -> %s\n", what, ni, nconst,
               m ? "ok" : "FAILED (fixed-function instead)");
    const int slot = (int)s_g.fp_count++;
    s_g.fp[slot].key    = key;
    s_g.fp[slot].mod    = m;
    s_g.fp[slot].nconst = nconst;
    return m ? slot : -1;
}

static VkPipeline vk_guest_pipeline(int vs, int fs, int ztest, int zwrite, u32 cmp)
{
    const u32 dkey = (u32)ztest | ((u32)zwrite << 1) | (cmp << 2);
    for (u32 i = 0; i < s_g.pipe_count; i++)
        if (s_g.pipes[i].vs == vs && s_g.pipes[i].fs == fs && s_g.pipes[i].depth_key == dkey)
            return s_g.pipes[i].pipe;
    if (s_g.pipe_count >= VK_GPIPE_CACHE) return VK_NULL_HANDLE;

    VkPipelineShaderStageCreateInfo stages[2] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = s_g.vp[vs].mod, .pName = "main" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = s_g.fp[fs].mod, .pName = "main" },
    };
    VkVertexInputBindingDescription vb = { 0, VK_GUEST_FLOATS * 4u, VK_VERTEX_INPUT_RATE_VERTEX };
    VkVertexInputAttributeDescription va[VK_GUEST_ATTRS];
    for (u32 a = 0; a < VK_GUEST_ATTRS; a++) {
        va[a].location = a;
        va[a].binding  = 0;
        va[a].format   = VK_FORMAT_R32G32B32A32_SFLOAT;
        va[a].offset   = a * 16u;
    }
    VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &vb,
        .vertexAttributeDescriptionCount = VK_GUEST_ATTRS, .pVertexAttributeDescriptions = va };
    VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST };
    VkPipelineViewportStateCreateInfo vp = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1, .scissorCount = 1 };
    VkPipelineRasterizationStateCreateInfo rs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f };
    VkPipelineMultisampleStateCreateInfo ms = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT };
    VkPipelineDepthStencilStateCreateInfo ds = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = ztest ? VK_TRUE : VK_FALSE,
        .depthWriteEnable = zwrite ? VK_TRUE : VK_FALSE,
        .depthCompareOp = (VkCompareOp)cmp };
    VkPipelineColorBlendAttachmentState cba = { .colorWriteMask = 0xF };
    VkPipelineColorBlendStateCreateInfo cb = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1, .pAttachments = &cba };
    VkDynamicState dyn[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dy = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 2, .pDynamicStates = dyn };
    VkGraphicsPipelineCreateInfo gci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2, .pStages = stages, .pVertexInputState = &vi,
        .pInputAssemblyState = &ia, .pViewportState = &vp, .pRasterizationState = &rs,
        .pMultisampleState = &ms, .pDepthStencilState = &ds, .pColorBlendState = &cb,
        .pDynamicState = &dy, .layout = s_g.pipe_layout, .renderPass = s_vk.render_pass,
        .subpass = 0 };
    VkPipeline p = VK_NULL_HANDLE;
    VkResult r = vk_create_graphics_pipeline(&gci, &p);
    if (r != VK_SUCCESS) {
        VK_LOG("guest pipeline: vkCreateGraphicsPipelines failed (%d)\n", (int)r);
        return VK_NULL_HANDLE;
    }
    vk_gpipe_entry* e = &s_g.pipes[s_g.pipe_count++];
    e->vs = vs; e->fs = fs; e->depth_key = dkey; e->pipe = p;
    return p;
}

/* One vertex: all sixteen attributes as float4, attribute n at float 4n. */
static int vk_guest_push(const rsx_state* st, u32 idx)
{
    if (s_g.cpu_count == s_g.cpu_cap) {
        size_t cap = s_g.cpu_cap ? s_g.cpu_cap * 2 : 1024;
        float* n = (float*)realloc(s_g.cpu, cap * VK_GUEST_FLOATS * sizeof(float));
        if (!n) return -1;
        s_g.cpu = n; s_g.cpu_cap = cap;
    }
    float* v = s_g.cpu + s_g.cpu_count * VK_GUEST_FLOATS;
    for (u32 a = 0; a < VK_GUEST_ATTRS; a++) rsx_fetch_attrib(st, (int)a, idx, v + a * 4u);
    s_g.cpu_count++;
    return 0;
}

static void vk_guest_tri(const rsx_state* st, u32 i0, u32 i1, u32 i2)
{
    vk_guest_push(st, i0);
    vk_guest_push(st, i1);
    vk_guest_push(st, i2);
}

static int vk_guest_init(void)
{
    if (!rsx_vulkan_backend_guest_programs()) return 0;
    s_g.hlsl = (char*)malloc(VK_HLSL_BYTES);
    s_g.spv  = (u32*)malloc(VK_SPV_WORDS * sizeof(u32));
    if (!s_g.hlsl || !s_g.spv) { VK_LOG("guest programs: out of memory\n"); return -1; }

    VkPhysicalDeviceProperties p;
    pvkGetPhysicalDeviceProperties(s_vk.phys, &p);
    s_g.max_ubo_range = p.limits.maxUniformBufferRange;
    VkDeviceSize align = p.limits.minUniformBufferOffsetAlignment;
    if (align == 0) align = 256;
    s_g.ps_off = (VK_VPCONST_BYTES + align - 1u) / align * align;
    if (VK_VPCONST_BYTES > s_g.max_ubo_range) {
        VK_LOG("guest programs: maxUniformBufferRange %llu < VPConst\n",
               (unsigned long long)s_g.max_ubo_range);
        return -1;
    }

    const VkShaderStageFlags both = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutBinding b[4] = {
        { RSX_SPIRV_VPCONST_BINDING, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, both, NULL },
        { RSX_SPIRV_PSCONST_BINDING, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, both, NULL },
        { RSX_SPIRV_TEXTURE_BINDING, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, RSX_MAX_TEXTURES,
          VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        { RSX_SPIRV_SAMPLER_BINDING, VK_DESCRIPTOR_TYPE_SAMPLER, RSX_MAX_TEXTURES,
          VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
    };
    VkDescriptorSetLayoutCreateInfo lci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 4, .pBindings = b };
    VK_CHECK(pvkCreateDescriptorSetLayout(s_vk.device, &lci, NULL, &s_g.set_layout),
             "vkCreateDescriptorSetLayout(guest)");
    VkDescriptorPoolSize ps[3] = {
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 2 },
        { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, RSX_MAX_TEXTURES },
        { VK_DESCRIPTOR_TYPE_SAMPLER, RSX_MAX_TEXTURES },
    };
    VkDescriptorPoolCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                       .maxSets = 1, .poolSizeCount = 3, .pPoolSizes = ps };
    VK_CHECK(pvkCreateDescriptorPool(s_vk.device, &pci, NULL, &s_g.pool),
             "vkCreateDescriptorPool(guest)");
    VkDescriptorSetAllocateInfo dai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                        .descriptorPool = s_g.pool, .descriptorSetCount = 1,
                                        .pSetLayouts = &s_g.set_layout };
    VK_CHECK(pvkAllocateDescriptorSets(s_vk.device, &dai, &s_g.set), "vkAllocateDescriptorSets(guest)");
    VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                        .setLayoutCount = 1, .pSetLayouts = &s_g.set_layout };
    VK_CHECK(pvkCreatePipelineLayout(s_vk.device, &plci, NULL, &s_g.pipe_layout),
             "vkCreatePipelineLayout(guest)");
    if (vk_create_host_buffer(&s_g.ubo,
                              s_g.ps_off + (RSX_FP_MAX_INLINE_CONSTANTS + 1u) * 16u,
                              VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) || !s_g.ubo.coherent) {
        VK_LOG("guest programs: no host-coherent uniform memory\n");
        return -1;
    }
    s_g.on = 1;
    VK_LOG("guest programs: on (HLSL -> SPIR-V through glslang)\n");
    return 0;
}

static void vk_guest_shutdown(void)
{
    if (s_vk.device) {
        for (u32 i = 0; i < s_g.pipe_count; i++)
            if (s_g.pipes[i].pipe) pvkDestroyPipeline(s_vk.device, s_g.pipes[i].pipe, NULL);
        for (u32 i = 0; i < s_g.vp_count; i++)
            if (s_g.vp[i].mod) pvkDestroyShaderModule(s_vk.device, s_g.vp[i].mod, NULL);
        for (u32 i = 0; i < s_g.fp_count; i++)
            if (s_g.fp[i].mod) pvkDestroyShaderModule(s_vk.device, s_g.fp[i].mod, NULL);
        if (s_g.pipe_layout) pvkDestroyPipelineLayout(s_vk.device, s_g.pipe_layout, NULL);
        if (s_g.pool)        pvkDestroyDescriptorPool(s_vk.device, s_g.pool, NULL);
        if (s_g.set_layout)  pvkDestroyDescriptorSetLayout(s_vk.device, s_g.set_layout, NULL);
        vk_destroy_buffer(&s_g.ubo);
        vk_destroy_buffer(&s_g.vertices);
    }
    free(s_g.hlsl);
    free(s_g.spv);
    free(s_g.cpu);
    memset(&s_g, 0, sizeof s_g);
}

static int vk_ensure_buffer(vk_buffer* b, VkDeviceSize bytes, VkBufferUsageFlags usage)
{
    if (b->buf && b->size >= bytes) return 0;
    VkDeviceSize size = b->size ? b->size : 64 * 1024;
    while (size < bytes) size *= 2;
    vk_destroy_buffer(b);                 /* idle: every submission is waited on */
    if (vk_create_host_buffer(b, size, usage)) return -1;
    if (!b->coherent) { VK_LOG("vertex memory is not host-coherent\n"); return -1; }
    return 0;
}


/* Returns 1 when the draw went through the guest programs (or had nothing to
 * draw), 0 when the caller must use the fixed-function path instead. */
static int vk_guest_draw(const rsx_state* st, u32 prim, u32 first, u32 count)
{
    if (!s_g.on) return 0;
    if (vk_cube_mask(st) || vk_vtex_mask(st)) {
        if (!(s_g.warned & 1u)) {
            VK_LOG("guest programs: cube maps and vertex textures are not supported "
                   "yet; those draws use the fixed-function path\n");
            s_g.warned |= 1u;
        }
        return 0;
    }
    const int vs = vk_vp_slot(st);
    if (vs < 0) return 0;
    const u8* fp_uc = NULL;
    const int fs = vk_fp_slot(st, &fp_uc);
    if (fs < 0) return 0;
    /* The constant count must be what the program was compiled against. */
    if (rsx_fp_collect_constants(fp_uc, VK_FP_MAX_BYTES, &s_g.consts) < 0 ||
        s_g.consts.count != s_g.fp[fs].nconst)
        return 0;
    const u32 nslots = s_g.consts.count ? s_g.consts.count : 1u;
    const u32 fp_len = (nslots + 1u) * 16u;
    if (fp_len > s_g.max_ubo_range) return 0;

    const int ztest  = st->depth_test_enable ? 1 : 0;
    const int zwrite = ztest && st->depth_mask;
    VkPipeline pipe = vk_guest_pipeline(vs, fs, ztest, zwrite, vk_compare_slot(st->depth_func));
    if (!pipe) return 0;

    s_g.cpu_count = 0;
    vk_expand(st, prim, first, count, vk_guest_tri);
    if (!s_g.cpu_count) return 1;
    const VkDeviceSize bytes = (VkDeviceSize)s_g.cpu_count * VK_GUEST_FLOATS * sizeof(float);
    if (vk_ensure_buffer(&s_g.vertices, bytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)) return 0;
    memcpy(s_g.vertices.ptr, s_g.cpu, (size_t)bytes);

    /* VPConst: the 512 transform constants, then the viewport epilogue as the
     * Metal and D3D12 backends write it -- x/y identity, and z remapped from
     * GL clip space to [0, 1] when the guest programmed a z scale. */
    u8* vpc = (u8*)s_g.ubo.ptr;
    memcpy(vpc, st->vertex_constants, RSX_MAX_VERTEX_CONSTANTS * 16u);
    float* vpx = (float*)(vpc + RSX_MAX_VERTEX_CONSTANTS * 16u);
    vpx[0] = vpx[1] = vpx[3] = 1.0f;
    vpx[4] = vpx[5] = vpx[7] = 0.0f;
    if (st->viewport_scale[2] != 0.0f) { vpx[2] = st->viewport_scale[2]; vpx[6] = st->viewport_offset[2]; }
    else                                { vpx[2] = 1.0f;                  vpx[6] = 0.0f; }
    /* PSConstants: inline constants as host-order bit patterns, then fp_alpha. */
    u8* fpc = (u8*)s_g.ubo.ptr + s_g.ps_off;
    memset(fpc, 0, fp_len);
    if (s_g.consts.count) memcpy(fpc, s_g.consts.values, s_g.consts.count * 16u);
    float* alpha = (float*)(fpc + nslots * 16u);
    alpha[0] = rsx_fp_alpha_ref(st->alpha_ref, st->surface_format & 0x1Fu);

    /* Descriptors: rewritten per draw, which is safe because every submission
     * is waited on before the next one is recorded. */
    VkDescriptorBufferInfo bi[2] = {
        { s_g.ubo.buf, 0, VK_VPCONST_BYTES },
        { s_g.ubo.buf, 0, fp_len },
    };
    VkDescriptorImageInfo ii[RSX_MAX_TEXTURES], si[RSX_MAX_TEXTURES];
    for (u32 u = 0; u < RSX_MAX_TEXTURES; u++) {
        ii[u] = (VkDescriptorImageInfo){ VK_NULL_HANDLE,
                                         s_vk.tex_ready[u] ? s_vk.tex[u].view : s_vk.dummy.view,
                                         VK_IMAGE_LAYOUT_GENERAL };
        si[u] = (VkDescriptorImageInfo){ s_vk.tex_sampler[u] ? s_vk.tex_sampler[u] : s_vk.sampler,
                                         VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED };
    }
    VkWriteDescriptorSet w[4] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = s_g.set,
          .dstBinding = RSX_SPIRV_VPCONST_BINDING, .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .pBufferInfo = &bi[0] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = s_g.set,
          .dstBinding = RSX_SPIRV_PSCONST_BINDING, .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .pBufferInfo = &bi[1] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = s_g.set,
          .dstBinding = RSX_SPIRV_TEXTURE_BINDING, .descriptorCount = RSX_MAX_TEXTURES,
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = ii },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = s_g.set,
          .dstBinding = RSX_SPIRV_SAMPLER_BINDING, .descriptorCount = RSX_MAX_TEXTURES,
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER, .pImageInfo = si },
    };
    pvkUpdateDescriptorSets(s_vk.device, 4, w, 0, NULL);

    if (vk_begin()) return 0;
    vk_barrier_image(s_vk.color.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
    vk_barrier_image(s_vk.depth.img, s_vk.depth_aspect, VK_IMAGE_LAYOUT_GENERAL);
    VkRenderPassBeginInfo rbi = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                                  .renderPass = s_vk.render_pass, .framebuffer = s_vk.framebuffer,
                                  .renderArea = { { 0, 0 }, { s_vk.width, s_vk.height } } };
    pvkCmdBeginRenderPass(s_vk.cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    pvkCmdBindPipeline(s_vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkViewport vpt = { 0.0f, 0.0f, (float)s_vk.width, (float)s_vk.height, 0.0f, 1.0f };
    VkRect2D sc = { { 0, 0 }, { s_vk.width, s_vk.height } };
    pvkCmdSetViewport(s_vk.cmd, 0, 1, &vpt);
    pvkCmdSetScissor(s_vk.cmd, 0, 1, &sc);
    const u32 dyn[2] = { 0u, (u32)s_g.ps_off };
    pvkCmdBindDescriptorSets(s_vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_g.pipe_layout,
                             0, 1, &s_g.set, 2, dyn);
    VkDeviceSize off = 0;
    pvkCmdBindVertexBuffers(s_vk.cmd, 0, 1, &s_g.vertices.buf, &off);
    pvkCmdDraw(s_vk.cmd, (u32)s_g.cpu_count, 1, 0, 0);
    pvkCmdEndRenderPass(s_vk.cmd);
    if (vk_submit_and_wait()) return 0;
    s_g.draws++;
    return 1;
}

static void vk_draw(u32 prim, u32 first, u32 count)
{
    const rsx_state* st = s_vk.state;
    if (!st || !s_vk.device || count < 3) return;
    if (vk_guest_draw(st, prim, first, count)) return;

    s_vk.cpu_count = 0;
    vk_expand(st, prim, first, count, vk_emit_tri);
    if (!s_vk.cpu_count) return;

    const VkDeviceSize bytes = (VkDeviceSize)s_vk.cpu_count * sizeof(vk_vertex);
    if (vk_ensure_vertex_buffer(bytes)) return;
    memcpy(s_vk.vertices.ptr, s_vk.cpu_verts, (size_t)bytes);

    /* Depth writes need the test enabled, as on the hardware and in both
     * reference backends. */
    const int ztest  = st->depth_test_enable ? 1 : 0;
    const int zwrite = ztest && st->depth_mask;
    VkPipeline pipe = vk_get_pipeline(ztest, zwrite, vk_compare_slot(st->depth_func));
    if (!pipe) return;
    const int32_t textured = (s_vk.tex_ready[0] && st->vertex_attribs[8].enabled) ? 1 : 0;

    if (vk_begin()) return;
    vk_barrier_image(s_vk.color.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
    vk_barrier_image(s_vk.depth.img, s_vk.depth_aspect, VK_IMAGE_LAYOUT_GENERAL);
    VkRenderPassBeginInfo rbi = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                                  .renderPass = s_vk.render_pass, .framebuffer = s_vk.framebuffer,
                                  .renderArea = { { 0, 0 }, { s_vk.width, s_vk.height } } };
    pvkCmdBeginRenderPass(s_vk.cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    pvkCmdBindPipeline(s_vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    /* Whole target, as the null backend's ndc_to_px maps it. */
    VkViewport vp = { 0.0f, 0.0f, (float)s_vk.width, (float)s_vk.height, 0.0f, 1.0f };
    VkRect2D sc = { { 0, 0 }, { s_vk.width, s_vk.height } };
    pvkCmdSetViewport(s_vk.cmd, 0, 1, &vp);
    pvkCmdSetScissor(s_vk.cmd, 0, 1, &sc);
    pvkCmdBindDescriptorSets(s_vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_vk.pipe_layout,
                             0, 1, &s_vk.desc_set, 0, NULL);
    pvkCmdPushConstants(s_vk.cmd, s_vk.pipe_layout, VK_SHADER_STAGE_FRAGMENT_BIT,
                        0, sizeof textured, &textured);
    VkDeviceSize off = 0;
    pvkCmdBindVertexBuffers(s_vk.cmd, 0, 1, &s_vk.vertices.buf, &off);
    pvkCmdDraw(s_vk.cmd, (u32)s_vk.cpu_count, 1, 0, 0);
    pvkCmdEndRenderPass(s_vk.cmd);
    vk_submit_and_wait();
}

static void vk_cb_draw_arrays(void* ud, u32 primitive, u32 first, u32 count)
{
    (void)ud;
    vk_draw(primitive, first, count);
}

static void vk_cb_draw_indexed(void* ud, u32 primitive, u32 offset, u32 count)
{
    /* Not read yet, as in the null backend: the harness geometry is
     * non-indexed. Real titles need this; it lands with the index fetch. */
    (void)ud; (void)primitive; (void)offset; (void)count;
}

/* ---------------------------------------------------------------------------
 * Clear and present
 * -------------------------------------------------------------------------*/
static void vk_cb_clear(void* ud, u32 flags, u32 color, float depth, u8 stencil)
{
    (void)ud; (void)stencil;                       /* no stencil buffer yet */
    s_vk.clear_argb = color;
    /* CLEAR_SURFACE bits: 0x01 depth, 0x02 stencil, 0xF0 the colour channels
     * (all or nothing, as in the null backend). */
    const int do_color = (flags & 0xF0u) != 0;
    const int do_depth = (flags & 0x01u) != 0;
    if (!s_vk.device || (!do_color && !do_depth)) return;

    if (vk_begin()) return;
    if (do_color) {
        VkClearColorValue v;
        v.float32[0] = (float)((color >> 16) & 0xFFu) / 255.0f;   /* R */
        v.float32[1] = (float)((color >>  8) & 0xFFu) / 255.0f;   /* G */
        v.float32[2] = (float)( color        & 0xFFu) / 255.0f;   /* B */
        v.float32[3] = (float)((color >> 24) & 0xFFu) / 255.0f;   /* A */
        VkImageSubresourceRange r = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        vk_barrier_image(s_vk.color.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
        pvkCmdClearColorImage(s_vk.cmd, s_vk.color.img, VK_IMAGE_LAYOUT_GENERAL, &v, 1, &r);
    }
    if (do_depth) {
        VkClearDepthStencilValue d = { depth, 0 };
        VkImageSubresourceRange r = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
        vk_barrier_image(s_vk.depth.img, s_vk.depth_aspect, VK_IMAGE_LAYOUT_GENERAL);
        pvkCmdClearDepthStencilImage(s_vk.cmd, s_vk.depth.img, VK_IMAGE_LAYOUT_GENERAL, &d, 1, &r);
    }
    vk_submit_and_wait();
}

/* ---------------------------------------------------------------------------
 * Optional window: PS3RECOMP_VK_WINDOW=1
 *
 * An SDL2 window with a Vulkan swapchain. Rendering still targets the
 * offscreen image, so readback and every test are unchanged; a present then
 * also blits that image into the next swapchain image. Any failure on this
 * path drops back to headless with a message instead of failing the run.
 * -------------------------------------------------------------------------*/
static int vk_env_on(const char* name)
{
    const char* v = getenv(name);
    return v && v[0] && v[0] != '0';
}

static void vk_window_drop(const char* why)
{
    if (why) VK_LOG("window disabled, continuing headless: %s\n", why);
    if (s_vk.device && pvkDeviceWaitIdle) {
        vk_device_idle();
        for (u32 i = 0; i < 8; i++)
            if (s_vk.sc_done[i]) {
                pvkDestroySemaphore(s_vk.device, s_vk.sc_done[i], NULL);
                s_vk.sc_done[i] = VK_NULL_HANDLE;
            }
        if (s_vk.sem_acquire) pvkDestroySemaphore(s_vk.device, s_vk.sem_acquire, NULL);
        if (s_vk.swapchain && pvkDestroySwapchainKHR)
            pvkDestroySwapchainKHR(s_vk.device, s_vk.swapchain, NULL);
    }
    if (s_vk.surface && s_vk.instance && pvkDestroySurfaceKHR)
        pvkDestroySurfaceKHR(s_vk.instance, s_vk.surface, NULL);
    if (s_vk.window) {
#ifdef _WIN32
        if (s_vk.fullscreen) ShowCursor(TRUE);
        s_vk.fullscreen = 0;
        DestroyWindow(s_vk.window);
#else
        SDL_DestroyWindow(s_vk.window);
        SDL_QuitSubSystem(SDL_INIT_VIDEO);
#endif
    }
    s_vk.window = NULL;
    s_vk.surface = VK_NULL_HANDLE;
    s_vk.swapchain = VK_NULL_HANDLE;
    s_vk.sem_acquire = VK_NULL_HANDLE;
    s_vk.sc_count = 0;
    s_vk.windowed = 0;
}

#ifdef _WIN32
static int s_vk_resized;   /* defined here on Windows: the window procedure sets it */

/* Borderless fullscreen on the window's monitor, and back to the placement
 * the window had. */
static void vk_window_set_fullscreen(int on)
{
    if (!s_vk.window || on == s_vk.fullscreen) return;
    if (on) {
        MONITORINFO mi;
        memset(&mi, 0, sizeof mi);
        mi.cbSize = sizeof mi;
        s_vk.restore.length = sizeof s_vk.restore;
        if (!GetWindowPlacement(s_vk.window, &s_vk.restore) ||
            !GetMonitorInfoA(MonitorFromWindow(s_vk.window, MONITOR_DEFAULTTONEAREST), &mi))
            return;
        SetWindowLongPtrA(s_vk.window, GWL_STYLE, WS_POPUP | WS_VISIBLE);
        SetWindowPos(s_vk.window, HWND_TOP, mi.rcMonitor.left, mi.rcMonitor.top,
                     mi.rcMonitor.right - mi.rcMonitor.left, mi.rcMonitor.bottom - mi.rcMonitor.top,
                     SWP_NOOWNERZORDER | SWP_FRAMECHANGED);
        ShowCursor(FALSE);
    } else {
        SetWindowLongPtrA(s_vk.window, GWL_STYLE, WS_OVERLAPPEDWINDOW | WS_VISIBLE);
        SetWindowPlacement(s_vk.window, &s_vk.restore);
        SetWindowPos(s_vk.window, NULL, 0, 0, 0, 0,
                     SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOOWNERZORDER | SWP_FRAMECHANGED);
        ShowCursor(TRUE);
    }
    s_vk.fullscreen = on;
    s_vk_resized = 1;
}

static LRESULT CALLBACK vk_wndproc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp)
{
    switch (msg) {
    case WM_CLOSE:
        s_vk.window_closed = 1;
        return 0;   /* vk_window_drop destroys it on the backend's own terms */
    case WM_SIZE:
        s_vk_resized = 1;
        return 0;
    case WM_GETMINMAXINFO: {
        RECT r = { 0, 0, 320, 180 };
        AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE);
        ((MINMAXINFO*)lp)->ptMinTrackSize.x = r.right - r.left;
        ((MINMAXINFO*)lp)->ptMinTrackSize.y = r.bottom - r.top;
        return 0;
    }
    case WM_KEYDOWN:
        if (wp == VK_ESCAPE) { s_vk.window_closed = 1; return 0; }
        if (wp == VK_F11 && !(lp & (1 << 30))) { vk_window_set_fullscreen(!s_vk.fullscreen); return 0; }
        break;
    case WM_SYSKEYDOWN:   /* Alt+Enter */
        if (wp == VK_RETURN && (lp & (1 << 29)) && !(lp & (1 << 30))) {
            vk_window_set_fullscreen(!s_vk.fullscreen);
            return 0;
        }
        break;
    }
    return DefWindowProcA(hwnd, msg, wp, lp);
}

static void vk_window_open(const char* title)
{
    if (!vk_env_on("PS3RECOMP_VK_WINDOW")) return;
    WNDCLASSEXA wc;
    memset(&wc, 0, sizeof wc);
    wc.cbSize = sizeof wc;
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = vk_wndproc;
    wc.hInstance = GetModuleHandleA(NULL);
    wc.hCursor = LoadCursor(NULL, IDC_ARROW);
    wc.lpszClassName = "ps3recomp_vulkan";
    RegisterClassExA(&wc);   /* a second init finds the class already registered */
    RECT wr = { 0, 0, (LONG)s_vk.width, (LONG)s_vk.height };
    AdjustWindowRect(&wr, WS_OVERLAPPEDWINDOW, FALSE);
    /* Keep the display awake, as the D3D12 and null backends do. */
    SetThreadExecutionState(ES_CONTINUOUS | ES_DISPLAY_REQUIRED | ES_SYSTEM_REQUIRED);
    s_vk.window_closed = 0;
    s_vk.fullscreen = 0;
    s_vk.window = CreateWindowExA(0, "ps3recomp_vulkan",
                                  title && title[0] ? title : "ps3recomp",
                                  WS_OVERLAPPEDWINDOW | WS_VISIBLE, CW_USEDEFAULT, CW_USEDEFAULT,
                                  wr.right - wr.left, wr.bottom - wr.top,
                                  NULL, NULL, GetModuleHandleA(NULL), NULL);
    s_vk.windowed = 1;
    if (!s_vk.window) {
        char why[128];
        snprintf(why, sizeof why, "CreateWindowEx failed (error %lu)", GetLastError());
        vk_window_drop(why);
        return;
    }
    /* PS3RECOMP_FULLSCREEN=1 (--fullscreen), the same for every backend; PS3RECOMP_VK_FULLSCREEN is the older name. */
    if (vk_env_on("PS3RECOMP_FULLSCREEN") || vk_env_on("PS3RECOMP_VK_FULLSCREEN"))
        vk_window_set_fullscreen(1);
    s_vk.inst_exts[0] = VK_KHR_SURFACE_EXTENSION_NAME;
    s_vk.inst_exts[1] = VK_KHR_WIN32_SURFACE_EXTENSION_NAME;
    s_vk.inst_ext_count = 2;
    const char* hold = getenv("PS3RECOMP_VK_HOLD");
    s_vk.hold_seconds = hold ? atof(hold) : 0.0;
    VK_LOG("window: Win32, %u surface extension(s)\n", s_vk.inst_ext_count);
}

static int vk_create_window_surface(void)
{
    PFN_vkCreateWin32SurfaceKHR create = (PFN_vkCreateWin32SurfaceKHR)
        pvkGetInstanceProcAddr(s_vk.instance, "vkCreateWin32SurfaceKHR");
    if (!create) return -1;
    VkWin32SurfaceCreateInfoKHR info = { .sType = VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR,
                                         .hinstance = GetModuleHandleA(NULL), .hwnd = s_vk.window };
    return create(s_vk.instance, &info, NULL, &s_vk.surface) == VK_SUCCESS ? 0 : -1;
}

static void vk_window_drawable_size(int* w, int* h)
{
    RECT r = { 0, 0, 0, 0 };
    GetClientRect(s_vk.window, &r);
    *w = (int)(r.right - r.left); *h = (int)(r.bottom - r.top);
}

static int vk_window_minimized(void) { return IsIconic(s_vk.window) != 0; }

static const char* vk_window_error(void) { return "vkCreateWin32SurfaceKHR failed"; }
#else
static void vk_window_open(const char* title)
{
    if (!vk_env_on("PS3RECOMP_VK_WINDOW")) return;
    if (SDL_InitSubSystem(SDL_INIT_VIDEO) != 0) {
        VK_LOG("window disabled, continuing headless: SDL video init failed: %s\n", SDL_GetError());
        return;
    }
    /* Resizable and maximizable; F11 or Alt+Enter switches to borderless fullscreen and back. The frame keeps its
     * aspect ratio inside whatever size the window has (vk_window_fit). */
    Uint32 flags = SDL_WINDOW_VULKAN | SDL_WINDOW_SHOWN | SDL_WINDOW_RESIZABLE;
    /* PS3RECOMP_FULLSCREEN=1 (--fullscreen), the same for every backend; PS3RECOMP_VK_FULLSCREEN is the older name. */
    if (vk_env_on("PS3RECOMP_FULLSCREEN") || vk_env_on("PS3RECOMP_VK_FULLSCREEN")) flags |= SDL_WINDOW_FULLSCREEN_DESKTOP;
    s_vk.window = SDL_CreateWindow(title && title[0] ? title : "ps3recomp",
                                   SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
                                   (int)s_vk.width, (int)s_vk.height, flags);
    s_vk.windowed = 1;          /* so vk_window_drop also shuts SDL video down */
    if (!s_vk.window) {
        char why[256];
        snprintf(why, sizeof why, "SDL_CreateWindow failed: %s", SDL_GetError());
        vk_window_drop(why);
        return;
    }
    SDL_SetWindowMinimumSize(s_vk.window, 320, 180);
    if (flags & SDL_WINDOW_FULLSCREEN_DESKTOP) SDL_ShowCursor(SDL_DISABLE);
    unsigned n = 0;
    if (!SDL_Vulkan_GetInstanceExtensions(s_vk.window, &n, NULL) || n == 0 || n > 16 ||
        !SDL_Vulkan_GetInstanceExtensions(s_vk.window, &n, s_vk.inst_exts)) {
        char why[256];
        snprintf(why, sizeof why, "no Vulkan surface extensions (%s)", SDL_GetError());
        vk_window_drop(why);
        return;
    }
    s_vk.inst_ext_count = n;
    const char* hold = getenv("PS3RECOMP_VK_HOLD");
    s_vk.hold_seconds = hold ? atof(hold) : 0.0;
    VK_LOG("window: SDL video driver '%s', %u surface extension(s)\n",
           SDL_GetCurrentVideoDriver(), n);
}

#if defined(__ANDROID__)
#include <SDL2/SDL_syswm.h>
/* PS3_SURFACE_FPS=<n> (Android; unset = nothing is asked): tells the system the
 * window shows n frames a second (ANativeWindow_setFrameRate, API 30+, looked
 * up at run time), so the compositor may run the panel at a lower rate (e.g.
 * 60 Hz instead of 120) -- less display and compositor power. It changes no
 * frame: presents land on the refreshes the panel has. Asked again whenever
 * the surface is made. From the inFAMOUS 1 port (toolkit 0aa261f). */
static void vk_surface_fps_hint(void)
{
    static double fps = -1.0;
    if (fps < 0.0) { const char* e = getenv("PS3_SURFACE_FPS"); fps = (e && *e) ? atof(e) : 0.0; }
    if (fps < 1.0 || fps > 240.0 || !s_vk.window) return;
    SDL_SysWMinfo wm; SDL_VERSION(&wm.version);
    if (!SDL_GetWindowWMInfo(s_vk.window, &wm) || wm.subsystem != SDL_SYSWM_ANDROID || !wm.info.android.window) {
        VK_LOG("PS3_SURFACE_FPS: no native window (%s)\n", SDL_GetError());
        return;
    }
    typedef int32_t (*fr2_fn)(void*, float, int8_t, int8_t);
    typedef int32_t (*fr1_fn)(void*, float, int8_t);
    /* Not RTLD_DEFAULT: in an app that only searches the global group (app_process
     * and its deps), not the classloader namespace libmain/libandroid live in, so
     * the lookup came back empty (-1, "not available"). Ask libandroid itself. */
    void* la = dlopen("libandroid.so", RTLD_NOW | RTLD_NOLOAD);
    if (!la) la = dlopen("libandroid.so", RTLD_NOW);
    fr2_fn fr2 = la ? (fr2_fn)dlsym(la, "ANativeWindow_setFrameRateWithChangeStrategy") : NULL;
    fr1_fn fr1 = la ? (fr1_fn)dlsym(la, "ANativeWindow_setFrameRate") : NULL;
    /* compatibility FIXED_SOURCE (1): the content has its own rate; strategy ALWAYS (1) */
    const int32_t r = fr2 ? fr2(wm.info.android.window, (float)fps, 1, 1)
                    : fr1 ? fr1(wm.info.android.window, (float)fps, 1) : -1;
    VK_LOG("PS3_SURFACE_FPS: asked for %.1f fps (%s): %d\n", fps,
           fr2 ? "setFrameRateWithChangeStrategy" : fr1 ? "setFrameRate" : "not available", (int)r);
}
#else
static void vk_surface_fps_hint(void) {}
#endif

static int vk_create_window_surface(void)
{
    if (!SDL_Vulkan_CreateSurface(s_vk.window, s_vk.instance, &s_vk.surface)) return -1;
    vk_surface_fps_hint();
    return 0;
}

static void vk_window_drawable_size(int* w, int* h)
{
    SDL_Vulkan_GetDrawableSize(s_vk.window, w, h);
}

static int vk_window_minimized(void)
{
    return (SDL_GetWindowFlags(s_vk.window) & SDL_WINDOW_MINIMIZED) != 0;
}

static const char* vk_window_error(void) { return SDL_GetError(); }
#endif

/* 0 on success, 1 when the window has no drawable area right now (the old swapchain is kept), -1 on failure. */
static int vk_create_swapchain(void)
{
    VkSurfaceCapabilitiesKHR caps;
    if (!s_vk.surface && (vk_create_window_surface() != 0 || !s_vk.surface)) {
        s_vk.surface = VK_NULL_HANDLE;
        return 1;                    /* a lost surface whose window is not back yet */
    }
    VkResult cr = pvkGetPhysicalDeviceSurfaceCapabilitiesKHR(s_vk.phys, s_vk.surface, &caps);
    if (cr == VK_ERROR_SURFACE_LOST_KHR) {
        /* Android destroys a window's surface when the app goes to the
         * background, and SDL's window gets a new native window when it comes
         * back: the old VkSurfaceKHR is dead for good. The swapchain goes
         * first (it belongs to the surface; the caller has idled the device),
         * then a new surface is made for the window. If the window is not
         * back yet, 1: the caller tries again later. */
        VK_LOG("surface lost (the app went to the background?); making a new one\n");
        if (s_vk.swapchain) { pvkDestroySwapchainKHR(s_vk.device, s_vk.swapchain, NULL); s_vk.swapchain = VK_NULL_HANDLE; }
        if (s_vk.surface) { pvkDestroySurfaceKHR(s_vk.instance, s_vk.surface, NULL); s_vk.surface = VK_NULL_HANDLE; }
        if (vk_create_window_surface() != 0 || !s_vk.surface) {
            VK_LOG("new surface not ready: %s\n", vk_window_error());
            s_vk.surface = VK_NULL_HANDLE;
            return 1;
        }
        cr = pvkGetPhysicalDeviceSurfaceCapabilitiesKHR(s_vk.phys, s_vk.surface, &caps);
    }
    if (cr != VK_SUCCESS) {
        VK_LOG("vkGetPhysicalDeviceSurfaceCapabilitiesKHR failed (VkResult %d)\n", (int)cr);
        return -1;
    }
    if (!(caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
        VK_LOG("swapchain images cannot be blit destinations\n"); return -1;
    }

    u32 nf = 0;
    VK_CHECK(pvkGetPhysicalDeviceSurfaceFormatsKHR(s_vk.phys, s_vk.surface, &nf, NULL),
             "vkGetPhysicalDeviceSurfaceFormatsKHR");
    if (nf == 0) { VK_LOG("surface reports no formats\n"); return -1; }
    if (nf > 64) nf = 64;
    VkSurfaceFormatKHR fmts[64];
    VK_CHECK(pvkGetPhysicalDeviceSurfaceFormatsKHR(s_vk.phys, s_vk.surface, &nf, fmts),
             "vkGetPhysicalDeviceSurfaceFormatsKHR");
    /* UNORM, not SRGB: the offscreen target holds the guest's values as-is. */
    VkSurfaceFormatKHR fmt = fmts[0];
    if (nf == 1 && fmts[0].format == VK_FORMAT_UNDEFINED) {
        fmt.format = VK_FORMAT_B8G8R8A8_UNORM;
    } else {
        static const VkFormat pref[] = { VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM };
        int found = 0;
        for (size_t k = 0; k < 2 && !found; k++)
            for (u32 i = 0; i < nf; i++)
                if (fmts[i].format == pref[k]) { fmt = fmts[i]; found = 1; break; }
    }
    VkFormatProperties fp;
    pvkGetPhysicalDeviceFormatProperties(s_vk.phys, fmt.format, &fp);
    if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT)) {
        VK_LOG("swapchain format %d cannot be a blit destination\n", (int)fmt.format); return -1;
    }

    VkExtent2D ext = caps.currentExtent;
    if (ext.width == 0xFFFFFFFFu) {
        int w = 0, hh = 0;
        vk_window_drawable_size(&w, &hh);
        ext.width = (u32)w; ext.height = (u32)hh;
        if (ext.width  < caps.minImageExtent.width)  ext.width  = caps.minImageExtent.width;
        if (ext.height < caps.minImageExtent.height) ext.height = caps.minImageExtent.height;
        if (ext.width  > caps.maxImageExtent.width)  ext.width  = caps.maxImageExtent.width;
        if (ext.height > caps.maxImageExtent.height) ext.height = caps.maxImageExtent.height;
    }
    if (!ext.width || !ext.height) return 1;   /* minimized: no drawable area, try again once it is shown */
    /* PS3RECOMP_VK_SWAPCHAIN_MAX_H=<pixels>: a swapchain at most that tall,
     * same aspect ratio, which the compositor scales to the window (Android
     * scales a smaller buffer to the surface). A tablet's panel is 2190+
     * rows; the guest frame is 720, so a native-size swapchain spends the
     * present blit and the composition on pixels the frame does not have.
     * Unset or 0: the window's size. */
    {
        static int max_h = -1;
        if (max_h < 0) { const char* e = getenv("PS3RECOMP_VK_SWAPCHAIN_MAX_H"); max_h = e ? atoi(e) : 0; }
        if (max_h > 0 && ext.height > (u32)max_h) {
            u32 w = (u32)(((u64)ext.width * (u32)max_h + ext.height / 2) / ext.height);
            u32 h = (u32)max_h;
            if (w < caps.minImageExtent.width)  w = caps.minImageExtent.width;
            if (h < caps.minImageExtent.height) h = caps.minImageExtent.height;
            if (w <= caps.maxImageExtent.width && h <= caps.maxImageExtent.height) {
                ext.width = w; ext.height = h;
            }
        }
    }

    u32 count = caps.minImageCount + 1;
    if (caps.maxImageCount && count > caps.maxImageCount) count = caps.maxImageCount;

    static const VkCompositeAlphaFlagBitsKHR alphas[] = {
        VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
        VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR, VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR,
    };
    VkCompositeAlphaFlagBitsKHR alpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    for (size_t k = 0; k < 4; k++)
        if (caps.supportedCompositeAlpha & alphas[k]) { alpha = alphas[k]; break; }

    /* PS3_VSYNC (as on Metal): 1 waits for the display (FIFO, every acquire
     * blocks until a vblank frees an image); otherwise MAILBOX, which shows
     * the newest finished frame at each vblank without tearing and never
     * blocks the thread that also walks the FIFO, then IMMEDIATE, then FIFO.
     * With FIFO a frame that missed a vblank by a hair waited for the next,
     * and the game ran at 30. */
    VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR;
    {
        const char* v = getenv("PS3_VSYNC");
        const int vsync = v && v[0] == '1';
        VkPresentModeKHR modes[16];
        u32 nm = 16;
        if (!vsync && pvkGetPhysicalDeviceSurfacePresentModesKHR &&
            pvkGetPhysicalDeviceSurfacePresentModesKHR(s_vk.phys, s_vk.surface, &nm, modes) >= 0) {
            int has_mailbox = 0, has_immediate = 0;
            for (u32 k = 0; k < nm && k < 16; k++) {
                if (modes[k] == VK_PRESENT_MODE_MAILBOX_KHR) has_mailbox = 1;
                if (modes[k] == VK_PRESENT_MODE_IMMEDIATE_KHR) has_immediate = 1;
            }
            mode = has_mailbox ? VK_PRESENT_MODE_MAILBOX_KHR
                 : has_immediate ? VK_PRESENT_MODE_IMMEDIATE_KHR : VK_PRESENT_MODE_FIFO_KHR;
        }
        if (mode == VK_PRESENT_MODE_MAILBOX_KHR && count < 3) count = caps.maxImageCount && caps.maxImageCount < 3
                                                                       ? caps.maxImageCount : 3;
    }

    VkSwapchainKHR old = s_vk.swapchain;
    VkSwapchainCreateInfoKHR sci = {
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .surface = s_vk.surface, .minImageCount = count,
        .imageFormat = fmt.format, .imageColorSpace = fmt.colorSpace,
        .imageExtent = ext, .imageArrayLayers = 1,
        .imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .preTransform = caps.currentTransform, .compositeAlpha = alpha,
        .presentMode = mode,   /* logged below */
        .clipped = VK_TRUE, .oldSwapchain = old,
    };
    VkSwapchainKHR sc = VK_NULL_HANDLE;
    VkResult r = pvkCreateSwapchainKHR(s_vk.device, &sci, NULL, &sc);
    if (old) pvkDestroySwapchainKHR(s_vk.device, old, NULL);
    s_vk.swapchain = VK_NULL_HANDLE;
    if (r != VK_SUCCESS) { VK_LOG("vkCreateSwapchainKHR failed (VkResult %d)\n", (int)r); return -1; }
    s_vk.swapchain = sc;

    u32 n = 0;
    VK_CHECK(pvkGetSwapchainImagesKHR(s_vk.device, sc, &n, NULL), "vkGetSwapchainImagesKHR");
    if (n == 0 || n > 8) { VK_LOG("unsupported swapchain image count %u\n", n); return -1; }
    VK_CHECK(pvkGetSwapchainImagesKHR(s_vk.device, sc, &n, s_vk.sc_images), "vkGetSwapchainImagesKHR");

    for (u32 i = 0; i < 8; i++)
        if (s_vk.sc_done[i]) {
            pvkDestroySemaphore(s_vk.device, s_vk.sc_done[i], NULL);
            s_vk.sc_done[i] = VK_NULL_HANDLE;
        }
    VkSemaphoreCreateInfo semi = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    for (u32 i = 0; i < n; i++)
        VK_CHECK(pvkCreateSemaphore(s_vk.device, &semi, NULL, &s_vk.sc_done[i]), "vkCreateSemaphore");

    s_vk.sc_extent = ext;
    s_vk.sc_count = n;
    VK_LOG("window swapchain %ux%u, %u images, format %d\n", ext.width, ext.height, n, (int)fmt.format);
    VK_LOG("present mode %s\n", mode == VK_PRESENT_MODE_MAILBOX_KHR ? "mailbox" : mode == VK_PRESENT_MODE_IMMEDIATE_KHR ? "immediate" : "fifo (vsync)");
    return 0;
}

/* The window changed size (or fullscreen state) since the swapchain was made: it is recreated before the next acquire.
 * Also set while the window is minimized, when there is no drawable area to make one for. (On Windows it is defined
 * with the window procedure, which sets it.) */
#ifndef _WIN32
static int s_vk_resized;
#endif

/* Minimized, or no drawable area: nothing can be presented, and a swapchain cannot be created for it. */
static int vk_window_hidden(void)
{
    int w = 0, h = 0;
    if (vk_window_minimized()) return 1;
    vk_window_drawable_size(&w, &h);
    return w <= 0 || h <= 0;
}

static void vk_swapchain_lost(void)
{
    if (vk_window_hidden()) { s_vk_resized = 1; return; }   /* recreated once it is shown again */
    vk_device_idle();
    const int r = vk_create_swapchain();
    s_vk_resized = r > 0;     /* the surface is 0x0 before SDL reports the window minimized */
    if (r < 0) vk_window_drop("the swapchain could not be recreated");
}

/* Where the frame goes in the swapchain image: the largest rectangle of the frame's aspect ratio, centred. The rest
 * of the image is black (letterbox or pillarbox). */
typedef struct { u32 x, y, w, h; } vk_rect;

static vk_rect vk_window_fit(void)
{
    const u32 dw = s_vk.sc_extent.width, dh = s_vk.sc_extent.height;
    vk_rect r = { 0, 0, dw, dh };
    if (!s_vk.width || !s_vk.height) return r;
    if ((u64)dw * s_vk.height > (u64)dh * s_vk.width) {
        r.w = (u32)(((u64)dh * s_vk.width + s_vk.height / 2) / s_vk.height);
        r.x = (dw - r.w) / 2;
    } else {
        r.h = (u32)(((u64)dw * s_vk.height + s_vk.width / 2) / s_vk.width);
        r.y = (dh - r.h) / 2;
    }
    return r;
}

/* Record the blit of the offscreen target into swapchain image `idx`
 * (letterboxed to the frame's aspect ratio), leaving it in PRESENT_SRC. */
/* VK_PRESENT_PROF=1: where a present's time goes, every 120 presents (ms per
 * present): the wait for the frame's copy (all of the frame's GPU work), the
 * swapchain acquire, the wait for the window blit, vkQueuePresentKHR. */
static double s_pp[4];
static u32 s_pp_n;
static int vk_pp_on(void)
{
    static int on = -1;
    if (on < 0) on = getenv("VK_PRESENT_PROF") ? 1 : 0;
    return on;
}
static double vk_pp_ms(void)
{
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec / 1e6;
}
static void vk_pp_note(void)
{
    if (++s_pp_n < 120) return;
    VK_LOG("present profile: copy wait %.2f, acquire %.2f, blit wait %.2f, present %.2f ms; per frame: "
           "%.1f framebuffer drops, %.1f in-flight waits, %.1f slot waits, %.1f one-off submits\n",
           s_pp[0] / s_pp_n, s_pp[1] / s_pp_n, s_pp[2] / s_pp_n, s_pp[3] / s_pp_n,
           (double)s_pp_fb_drops / s_pp_n, (double)s_pp_inflight_waits / s_pp_n,
           (double)s_pp_slot_waits / s_pp_n, (double)s_pp_sync_waits / s_pp_n);
    VK_LOG("present profile: batch full by (per frame): vertex ring %.2f, index ring %.2f, uniform ring %.2f, "
           "descriptor set %.2f (rings %u/%u/%u MB)\n",
           (double)s_pp_full[0] / s_pp_n, (double)s_pp_full[1] / s_pp_n, (double)s_pp_full[2] / s_pp_n,
           (double)s_pp_full[3] / s_pp_n, vk_eb_ring_mb(0), vk_eb_ring_mb(1), vk_eb_ring_mb(2));
    if (s_ubp_blocks) {
        VK_LOG("present profile: packed uniform ring: %.0f blocks a frame, %.0f ring bytes a block\n",
               (double)s_ubp_blocks / s_pp_n, (double)s_ubp_bytes / (double)s_ubp_blocks);
        s_ubp_blocks = s_ubp_bytes = 0;
    }
    {
        char buf[256]; int o = 0;
        for (int i = 0; i < 16 && s_pp_sites[i].line && o < 200; i++)
            o += snprintf(buf + o, sizeof buf - (size_t)o, " %d:%.1f", s_pp_sites[i].line,
                          (double)s_pp_sites[i].n / s_pp_n);
        buf[o < (int)sizeof buf ? o : (int)sizeof buf - 1] = 0;
        VK_LOG("present profile: waits per frame by line:%s; %.1f deferred destroys\n", buf,
               (double)s_dq_deferred / s_pp_n);
        memset(s_pp_sites, 0, sizeof s_pp_sites);
        o = 0;
        for (int i = 0; i < 16 && s_pp_fsites[i].line && o < 200; i++)
            o += snprintf(buf + o, sizeof buf - (size_t)o, " %d:%.1f", s_pp_fsites[i].line,
                          (double)s_pp_fsites[i].n / s_pp_n);
        buf[o < (int)sizeof buf ? o : (int)sizeof buf - 1] = 0;
        VK_LOG("present profile: batch flushes per frame by line:%s\n", buf);
        vk_ebf_pp_note(s_pp_n);
        {
            static double last;
            const double now = vk_pp_ms();
            VK_LOG("present profile: %.1f ms a frame, %.1f of it waiting on GPU fences; "
                   "GPU time of the walker's batches %.1f ms a frame\n",
                   last > 0.0 ? (now - last) / s_pp_n : 0.0, s_pp_fence_ms / s_pp_n, s_ts.gpu_ms / s_pp_n);
            last = now; s_pp_fence_ms = 0.0; s_ts.gpu_ms = 0.0;
        }
        {   /* the walker's other queue waits (the fence figure above starts after them) */
            pthread_mutex_lock(&s_sq.mu);
            const double sq = s_sq_submit_ms; s_sq_submit_ms = 0.0;
            pthread_mutex_unlock(&s_sq.mu);
            VK_LOG("present profile: walker ms a frame: submit ring full %.2f, waiting for the submit thread %.2f, "
                   "its own vkQueueSubmit %.2f; submit thread inside vkQueueSubmit %.2f\n",
                   s_pp_qwait_ms[0] / s_pp_n, s_pp_qwait_ms[1] / s_pp_n, s_pp_qwait_ms[2] / s_pp_n, sq / s_pp_n);
            s_pp_qwait_ms[0] = s_pp_qwait_ms[1] = s_pp_qwait_ms[2] = 0.0;
        }
        memset(s_pp_fsites, 0, sizeof s_pp_fsites);
        s_dq_deferred = 0;
        /* Render passes: how many a frame, begun where, and what ended them
         * (kind: commands recorded / of them ending an open pass). */
        o = 0;
        for (int i = 0; i < 8 && s_pp_rsites[i].line && o < 200; i++)
            o += snprintf(buf + o, sizeof buf - (size_t)o, " %d:%.1f", s_pp_rsites[i].line,
                          (double)s_pp_rsites[i].n / s_pp_n);
        buf[o < (int)sizeof buf ? o : (int)sizeof buf - 1] = 0;
        VK_LOG("present profile: %.1f render passes a frame (%.1f begin with a clear), %.1f draws per pass, "
               "begun by line:%s; %.1f sub-buffer submits, %.1f colour snapshots, %.1f depth snapshots\n",
               (double)s_pp_rp_begun / s_pp_n, (double)s_pp_rp_clear_begun / s_pp_n,
               s_pp_rp_begun ? (double)s_pp_rp_draws / s_pp_rp_begun : 0.0, buf,
               (double)s_pp_sub_submits / s_pp_n, (double)s_pp_csnaps / s_pp_n, (double)s_pp_dsnaps / s_pp_n);
        if (vk_fbf_mode())
            VK_LOG("present profile: framebuffer fetch: %.1f draws a frame read their own target as an input attachment "
                   "(%.1f behind a barrier), %.1f colour snapshots left\n",
                   (double)s_pp_fbf / s_pp_n, (double)s_pp_fbf_barriers / s_pp_n, (double)s_pp_csnaps / s_pp_n);
        s_pp_fbf = s_pp_fbf_barriers = 0;
#ifdef RSX_BE_INFAMOUS_ENGINE
        VK_LOG("present profile: depth clamp%s: %.1f draws a frame drawn clamped\n",
               s_eng_depth_clamp_ab ? " (VK_DEPTH_CLAMP=2, A/B phases)" : "", (double)s_pp_zclamp_draws / s_pp_n);
#endif
        s_pp_zclamp_draws = 0;
        o = 0;
        for (int i = 0; i < VK_PPR__N && o < 220; i++)
            o += snprintf(buf + o, sizeof buf - (size_t)o, " %s %.1f/%.1f;", s_pp_rp_name[i],
                          (double)s_pp_rp_ops[i] / s_pp_n, (double)s_pp_rp_ended[i] / s_pp_n);
        buf[o < (int)sizeof buf ? o : (int)sizeof buf - 1] = 0;
        VK_LOG("present profile: per frame, recorded / ended an open pass:%s\n", buf);
        memset(s_pp_rsites, 0, sizeof s_pp_rsites);
        memset(s_pp_rp_ops, 0, sizeof s_pp_rp_ops); memset(s_pp_rp_ended, 0, sizeof s_pp_rp_ended);
        s_pp_rp_begun = s_pp_rp_clear_begun = s_pp_rp_draws = s_pp_csnaps = s_pp_dsnaps = s_pp_sub_submits = 0;
    }
    s_pp_fb_drops = s_pp_inflight_waits = s_pp_slot_waits = s_pp_sync_waits = 0;
    s_pp_full[0] = s_pp_full[1] = s_pp_full[2] = s_pp_full[3] = 0;
    s_pp[0] = s_pp[1] = s_pp[2] = s_pp[3] = 0.0;
    s_pp_n = 0;
}

/* ---- PS3_RES_SCALE: internal resolution --------------------------------------
 * Every colour and depth target the engine asks for is made `scale` times the
 * guest's size, and viewports and scissors with it; the engine keeps working
 * in guest pixels. What crosses into guest memory stays at the guest's size:
 * writes from the guest are widened (nearest), read-backs reduced (a box
 * filter for RGBA8, nearest otherwise), so a title that reads its own targets
 * (PES 2013's far-player kits) sees what it would at 1x. Fragment programs get
 * WPOS and unnormalized texture coordinates divided back
 * (rsx_fp_set_wpos_scale). The frame goes to the window from a display image
 * of the scaled size (s_rs_hi).
 *
 *   PS3_RES_SCALE=1..4, or 720p (1), 1080p (1.5), 1440p (2), 4k / 2160p (3)
 *
 * Off (1) changes nothing. Read once, at init. */
static float    s_rs = 1.0f;
static int      s_rs_on;
static vk_image s_rs_hi;             /* the display image at the scaled size */
static u32      s_rs_hw, s_rs_hh;
static u32 vk_rs(u32 v) { return s_rs_on ? (u32)((float)v * s_rs + 0.5f) : v; }
static float vk_rsf(float v) { return s_rs_on ? v * s_rs : v; }

static void vk_record_window_blit_from(VkCommandBuffer cb, u32 idx,
                                       VkImage src_img, u32 src_w, u32 src_h)
{
    vk_barrier_image_on(cb, src_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
    VkImageMemoryBarrier b = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = 0, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = s_vk.sc_images[idx], .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
    };
    pvkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          0, 0, NULL, 0, NULL, 1, &b);
    const vk_rect fit = vk_window_fit();
    if (fit.w != s_vk.sc_extent.width || fit.h != s_vk.sc_extent.height) {
        /* The bars. The clear and the blit write disjoint pixels, so they need no barrier between them. */
        static const VkClearColorValue black = { { 0.0f, 0.0f, 0.0f, 1.0f } };
        pvkCmdClearColorImage(cb, s_vk.sc_images[idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1,
                              &b.subresourceRange);
    }
    VkImageBlit blit = {
        .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .srcOffsets = { { 0, 0, 0 }, { (int32_t)src_w, (int32_t)src_h, 1 } },
        .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .dstOffsets = { { (int32_t)fit.x, (int32_t)fit.y, 0 },
                        { (int32_t)(fit.x + fit.w), (int32_t)(fit.y + fit.h), 1 } },
    };
    pvkCmdBlitImage(cb, src_img, VK_IMAGE_LAYOUT_GENERAL,
                    s_vk.sc_images[idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    1, &blit, VK_FILTER_LINEAR);
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = 0;
    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    pvkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                          0, 0, NULL, 0, NULL, 1, &b);
}

static void vk_record_window_blit(VkCommandBuffer cb, u32 idx)
{
    /* PS3_RES_SCALE: the scaled frame, not the guest-sized copy. */
    const int hi = s_rs_on && s_rs_hi.img && s_vk.eng_active;   /* the engine fills it */
    const VkImage src_img = hi ? s_rs_hi.img : s_vk.color.img;
    const u32 src_w = hi ? s_rs_hw : s_vk.width, src_h = hi ? s_rs_hh : s_vk.height;
    vk_record_window_blit_from(cb, idx, src_img, src_w, src_h);
}

/* Blit the offscreen target into the next swapchain image and present it. */
static void vk_present_window(void)
{
    /* No swapchain and a recreation pending: a lost surface (vk_create_swapchain). */
    if (!s_vk.windowed || (!s_vk.swapchain && !s_vk_resized)) return;
    if (vk_window_hidden()) return;
    if (s_vk_resized) {
        vk_swapchain_lost();
        if (!s_vk.windowed || s_vk_resized) return;
    }

    u32 idx = 0;
    double pp = vk_pp_on() ? vk_pp_ms() : 0.0;
    VkResult r = pvkAcquireNextImageKHR(s_vk.device, s_vk.swapchain, UINT64_MAX,
                                        s_vk.sem_acquire, VK_NULL_HANDLE, &idx);
    if (vk_pp_on()) { const double t = vk_pp_ms(); s_pp[1] += t - pp; pp = t; }
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_ERROR_SURFACE_LOST_KHR) { vk_swapchain_lost(); return; }
    if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) {
        VK_LOG("vkAcquireNextImageKHR failed (VkResult %d)\n", (int)r); return;
    }

    /* The present's own command buffer: free, since every caller has waited
     * for its read-back copy (present_fence) first. */
    VkCommandBuffer cb = s_vk.present_cmd;
    if (pvkResetCommandBuffer(cb, 0) != VK_SUCCESS) { VK_LOG("vkResetCommandBuffer (window) failed\n"); return; }
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    if (pvkBeginCommandBuffer(cb, &bi) != VK_SUCCESS) { VK_LOG("vkBeginCommandBuffer (window) failed\n"); return; }
    vk_record_window_blit(cb, idx);
    if (pvkEndCommandBuffer(cb) != VK_SUCCESS) { VK_LOG("vkEndCommandBuffer failed\n"); return; }

    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount = 1, .pWaitSemaphores = &s_vk.sem_acquire,
        .pWaitDstStageMask = &wait_stage,
        .commandBufferCount = 1, .pCommandBuffers = &cb,
        .signalSemaphoreCount = 1, .pSignalSemaphores = &s_vk.sc_done[idx],
    };
    pvkResetFences(s_vk.device, 1, &s_vk.window_fence);
    if (vk_queue_submit(&si, s_vk.window_fence) != VK_SUCCESS) {
        VK_LOG("vkQueueSubmit (window) failed\n"); return;
    }
    vk_wait_fence_ft(&s_vk.window_fence, 1, __LINE__);
    if (vk_pp_on()) { const double t = vk_pp_ms(); s_pp[2] += t - pp; pp = t; }

    VkPresentInfoKHR pi = {
        .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .waitSemaphoreCount = 1, .pWaitSemaphores = &s_vk.sc_done[idx],
        .swapchainCount = 1, .pSwapchains = &s_vk.swapchain, .pImageIndices = &idx,
    };
    r = vk_queue_present(&pi);
    if (vk_pp_on()) s_pp[3] += vk_pp_ms() - pp;
    if (s_vk.fps_on && (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR))
        metal_frame_rate_presented(&s_vk.fps, vk_now_seconds());
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_ERROR_SURFACE_LOST_KHR || r == VK_SUBOPTIMAL_KHR) vk_swapchain_lost();
    else if (r != VK_SUCCESS) VK_LOG("vkQueuePresentKHR failed (VkResult %d)\n", (int)r);
}

static double vk_now_seconds(void)
{
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* present_mu held. Same line shape as the Metal backend's, plus the clock.
 * `final` reports the partial last interval at shutdown. */
static void vk_fps_report(int final)
{
    const double now = vk_now_seconds();
    if (final ? (s_vk.fps.guest == 0 && s_vk.fps.displayed == 0) : now - s_vk.fps.epoch < 1.0) return;
    const double ep = s_vk.fps.epoch;
    MetalFrameRateSample r = metal_frame_rate_sample(&s_vk.fps, now);
    /* PS3RECOMP_AB_PERIOD: which half of the in-run A/B this window sat in
     * (1 on, 0 off, - it straddled a flip); nothing when the A/B is off. */
    char ab[8] = "";
    if (rsx_ab_period() > 0.0) {
        const int a0 = rsx_ab_phase_at(ep), a1 = rsx_ab_phase_at(now);
        snprintf(ab, sizeof ab, " ab=%c", a0 != a1 ? '-' : a0 ? '1' : '0');
    }
    fprintf(stderr, "[RSX FPS] display=%.2f guest=%.2f avg_ms=%.2f p95_ms=%.2f max_ms=%.2f age_s=%.2f clock=host_present_call window=%d%s\n",
            r.display_fps, r.guest_fps, r.average_ms, r.p95_ms, r.worst_ms, r.age_seconds, s_vk.windowed && s_vk.swapchain ? 1 : 0, ab);
}

static void vk_dump_ppm(const unsigned char* rgba)
{
    FILE* f = fopen(s_vk.dump_path, "wb");
    if (!f) { VK_LOG("cannot open %s for the frame dump\n", s_vk.dump_path); return; }
    fprintf(f, "P6\n%u %u\n255\n", s_vk.width, s_vk.height);
    for (size_t i = 0; i < (size_t)s_vk.width * s_vk.height; i++)
        fwrite(rgba + i * 4, 1, 3, f);
    fclose(f);
}

/* ---------------------------------------------------------------------------
 * Present
 *
 * A read-back present (the default) comes in two halves. The first records,
 * on the present's own command buffer,
 * whatever puts the frame into the offscreen target (the engine's blit of
 * the flipped surface) and the copy of that target into `readback`, and
 * submits it without waiting. The second waits for it, reads the centre
 * pixel and the frame dump back, and blits the target into the window.
 *
 * The first half reads the frame, so it must not run while the walker is
 * recording; the second touches only the target, `readback` and the
 * present's own objects, none of which the engine path draws into, so a host
 * can run it on a thread of its own beside the walker
 * (rsx_vulkan_backend_present_begin / _finish). On the fixed-function path
 * the walker draws into the target itself, so there the second half always
 * follows the first at once.
 *
 * Each such present waits on the CPU twice: for the copy (and so for all of
 * the frame's GPU work) and for the window blit. With
 * PS3RECOMP_VK_DIRECT_PRESENT=1 an engine-path present is direct instead, as
 * on Metal: the flipped surface's blit and the window blit go into one
 * command buffer that waits for the swapchain image on the GPU and signals
 * its present, and the CPU waits for nothing. A ring of VK_PRESENT_SLOTS
 * command buffers and fences keeps frames in flight. Direct presents read
 * nothing back, so the presents PS3RECOMP_VK_DUMP writes, and every present
 * on the fixed-function path, stay read-back presents.
 * -------------------------------------------------------------------------*/

static int vk_present_direct_wanted(void)
{
    static int enabled = -1;
    if (enabled < 0) enabled = vk_env_on("PS3RECOMP_VK_DIRECT_PRESENT");
    if (!enabled || !s_vk.eng_active) return 0;
    /* A dump reads back only the presents it writes. */
    return !(s_vk.dump_path && ((s_vk.presented + 1u) % s_vk.dump_every) == 0);
}

/* Wait until the GPU is done with every present in flight (an image is about
 * to be destroyed). Safe from any thread: a slot's fence is reset only when a
 * present starts, which never runs alongside the walker. */
static void vk_pt_wait_stages(void);
static void vk_present_wait_gpu(void)
{
    vk_eb_wait_inflight();
    vk_present_wait_present();
}
static void vk_present_wait_present(void)
{
    for (u32 i = 0; i < VK_PRESENT_SLOTS; i++)
        if (__atomic_load_n(&s_vk.present_busy[i], __ATOMIC_ACQUIRE) && s_vk.present_fences[i])
            vk_wait_fence_ft(&s_vk.present_fences[i], 1, __LINE__);
    vk_pt_wait_stages();   /* a present thread's copies out of a surface */
}

/* present_mu held: finish a read-back present -- wait for its copy, keep the
 * centre pixel and the dump, then show it in the window. */

static void vk_present_complete_locked(void)
{
    if (!s_vk.present_inflight) return;
    const double pp0 = vk_pp_on() ? vk_pp_ms() : 0.0;
    vk_wait_fence_ft(&s_vk.present_fence, 1, __LINE__);
    if (vk_pp_on()) s_pp[0] += vk_pp_ms() - pp0;
    __atomic_store_n(&s_vk.present_busy[s_vk.present_slot], 0, __ATOMIC_RELEASE);
    __atomic_store_n(&s_vk.present_inflight, 0, __ATOMIC_RELEASE);

    vk_invalidate(&s_vk.readback);
    const unsigned char* px = (const unsigned char*)s_vk.readback.ptr;
    size_t c = ((size_t)(s_vk.height / 2) * s_vk.width + s_vk.width / 2) * 4;
    s_vk.last_center = ((u32)px[c] << 16) | ((u32)px[c + 1] << 8) | (u32)px[c + 2];
    s_vk.presented++;
    s_vk.present_readback_count++;
    if (s_vk.dump_path && (s_vk.presented % s_vk.dump_every) == 0) vk_dump_ppm(px);
    if (s_vk.fps_on) metal_frame_rate_guest(&s_vk.fps);
    vk_present_window();
    if (s_vk.fps_on) vk_fps_report(0);
    if (vk_pp_on()) vk_pp_note();
}

/* present_mu held: a previous read-back present finished, the next ring
 * slot's earlier present complete, and its command buffer begun after
 * everything submitted so far. */
static VkCommandBuffer vk_present_record_begin(void)
{
    vk_present_complete_locked();
    const u32 slot = (s_vk.present_slot + 1u) % VK_PRESENT_SLOTS;
    if (s_vk.present_busy[slot]) {
        vk_wait_fence_ft(&s_vk.present_fences[slot], 1, __LINE__);
        __atomic_store_n(&s_vk.present_busy[slot], 0, __ATOMIC_RELEASE);
    }
    s_vk.present_slot = slot;
    s_vk.present_cmd = s_vk.present_cmds[slot];
    s_vk.present_fence = s_vk.present_fences[slot];
    VkCommandBuffer cb = s_vk.present_cmd;
    if (pvkResetCommandBuffer(cb, 0) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    if (pvkBeginCommandBuffer(cb, &bi) != VK_SUCCESS) return VK_NULL_HANDLE;
    vk_cmd_after_everything(cb);
    return cb;
}

/* present_mu held: a direct present -- the window blit recorded after the
 * frame's, the submission waiting for the swapchain image on the GPU and
 * signalling its present. Nothing waits on the CPU. */
static void vk_present_direct_end(VkCommandBuffer cb)
{
    const u32 slot = s_vk.present_slot;
    u32 idx = 0;
    int window = s_vk.windowed && (s_vk.swapchain || s_vk_resized) && !vk_window_hidden();
    if (window && s_vk_resized) {
        vk_swapchain_lost();
        window = s_vk.windowed && s_vk.swapchain && !s_vk_resized;
    }
    VkSemaphore acquire = VK_NULL_HANDLE;
    if (window) {
        if (!s_vk.present_acquire[slot]) {
            VkSemaphoreCreateInfo semi = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
            if (pvkCreateSemaphore(s_vk.device, &semi, NULL, &s_vk.present_acquire[slot]) != VK_SUCCESS)
                s_vk.present_acquire[slot] = VK_NULL_HANDLE;
        }
        acquire = s_vk.present_acquire[slot];
        VkResult r = acquire ? pvkAcquireNextImageKHR(s_vk.device, s_vk.swapchain, UINT64_MAX,
                                                      acquire, VK_NULL_HANDLE, &idx)
                             : VK_ERROR_INITIALIZATION_FAILED;
        if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_ERROR_SURFACE_LOST_KHR) { vk_swapchain_lost(); window = 0; }
        else if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) {
            VK_LOG("vkAcquireNextImageKHR failed (VkResult %d)\n", (int)r); window = 0;
        }
        if (window) vk_record_window_blit(cb, idx);
    }
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                        .waitSemaphoreCount = window ? 1u : 0u, .pWaitSemaphores = &acquire,
                        .pWaitDstStageMask = &wait_stage,
                        .commandBufferCount = 1, .pCommandBuffers = &cb,
                        .signalSemaphoreCount = window ? 1u : 0u,
                        .pSignalSemaphores = window ? &s_vk.sc_done[idx] : NULL };
    pvkResetFences(s_vk.device, 1, &s_vk.present_fence);
    if (pvkEndCommandBuffer(cb) != VK_SUCCESS || vk_queue_submit(&si, s_vk.present_fence) != VK_SUCCESS) {
        VK_LOG("vkQueueSubmit (direct present) failed\n");
        if (window) {
            /* The acquire signalled a semaphore nothing will wait on: retire it. */
            vk_device_idle();
            pvkDestroySemaphore(s_vk.device, acquire, NULL);
            s_vk.present_acquire[slot] = VK_NULL_HANDLE;
        }
        return;
    }
    __atomic_store_n(&s_vk.present_busy[slot], 1, __ATOMIC_RELEASE);
    s_vk.present_order = 1;
    s_vk.presented++;
    s_vk.present_direct++;
    if (window) {
        VkPresentInfoKHR pi = {
            .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
            .waitSemaphoreCount = 1, .pWaitSemaphores = &s_vk.sc_done[idx],
            .swapchainCount = 1, .pSwapchains = &s_vk.swapchain, .pImageIndices = &idx,
        };
        VkResult r = vk_queue_present(&pi);
        if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_ERROR_SURFACE_LOST_KHR || r == VK_SUBOPTIMAL_KHR) vk_swapchain_lost();
        else if (r != VK_SUCCESS) VK_LOG("vkQueuePresentKHR failed (VkResult %d)\n", (int)r);
    }
}

/* present_mu held: end the present's recording and submit it -- direct when
 * asked for (above), else copy the target out, submit, and finish at once
 * unless a host asked for the halves separately on the engine path. */
static void vk_present_record_end(VkCommandBuffer cb)
{
    if (vk_present_direct_wanted()) { vk_present_direct_end(cb); return; }
    const u32 slot = s_vk.present_slot;
    vk_barrier_image_on(cb, s_vk.color.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
    VkBufferImageCopy region = {
        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .imageExtent = { s_vk.width, s_vk.height, 1 },
    };
    pvkCmdCopyImageToBuffer(cb, s_vk.color.img, VK_IMAGE_LAYOUT_GENERAL,
                            s_vk.readback.buf, 1, &region);
    VkBufferMemoryBarrier host = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = s_vk.readback.buf, .offset = 0, .size = VK_WHOLE_SIZE,
    };
    pvkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                          0, 0, NULL, 1, &host, 0, NULL);
    if (pvkEndCommandBuffer(cb) != VK_SUCCESS) { VK_LOG("vkEndCommandBuffer (present) failed\n"); return; }
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                        .commandBufferCount = 1, .pCommandBuffers = &cb };
    pvkResetFences(s_vk.device, 1, &s_vk.present_fence);
    if (vk_queue_submit(&si, s_vk.present_fence) != VK_SUCCESS) {
        VK_LOG("vkQueueSubmit (present) failed\n"); return;
    }
    __atomic_store_n(&s_vk.present_busy[slot], 1, __ATOMIC_RELEASE);
    __atomic_store_n(&s_vk.present_inflight, 1, __ATOMIC_RELEASE);
    s_vk.present_order = 1;
    if (!(s_vk.present_split && s_vk.eng_active)) vk_present_complete_locked();
}

static void vk_cb_present(void* ud, u32 buffer_id)
{
    (void)ud; (void)buffer_id;
    if (!s_vk.device) return;
    pthread_mutex_lock(&s_vk.present_mu);
    VkCommandBuffer cb = vk_present_record_begin();
    if (cb) vk_present_record_end(cb);
    pthread_mutex_unlock(&s_vk.present_mu);
    s_g.last_draws = s_g.draws;
    s_g.draws = 0;
}

/* ---------------------------------------------------------------------------
 * Register-file draw engine backend (rsx_draw_engine.h)
 *
 * The path the Metal backend takes: the shared engine walks the register
 * file, owns surfaces, texture caching, vertex compaction and pipeline keys,
 * and drives this backend through rsx_draw_backend. Selected with
 * PS3RECOMP_RSX_ENGINE=dispatch; only one of the two paths is registered at a
 * time, since the FIFO walker feeds both and would record every draw twice.
 *
 * Every operation is still one synchronous submission, so submit_and_wait has
 * nothing left to do by the time the engine calls it -- which is exactly the
 * contract it asks for (staging is free to reuse on return).
 *
 * Stage E1: colour and depth targets, clears, present and readback.
 * Pipelines, draws and textures are the next stages; until then
 * pipeline_create reports 0, which the engine caches as "cannot build".
 * -------------------------------------------------------------------------*/
#define VK_ENG_MAX_OBJ 8192          /* Resistance: 1024 textures + 512 colour + 512 depth targets + their views and snapshots; 2048 filled up ("object table full") and draws lost their textures and targets */


enum { VK_ENG_FREE = 0, VK_ENG_COLOR, VK_ENG_DEPTH, VK_ENG_TEXTURE, VK_ENG_VIEW };

typedef struct vk_eng_obj {
    u8       kind;
    VkFormat fmt;
    u32      bpp;                    /* bytes per texel, 0 for depth     */
    u32      w, h;                   /* the image's own size             */
    u32      lw, lh;                 /* COLOR/DEPTH: the guest's size (PS3_RES_SCALE) */
    vk_image im;                     /* a VIEW owns only im.view            */
    u32      block;                  /* bytes per 4x4 block, 0 = not BC     */
    u32      soft_bc;                /* 1/2/3: BC1-3 decoded to RGBA8 on upload (no textureCompressionBC) */
    u32      surface, remap, rsx_fmt;/* VIEW: what it is a view of          */
    u8       cube;                   /* TEXTURE: 1 six layers, a CUBE view; 2 a 3D image */
    u32      depth3d;                /* TEXTURE with cube 2: its slices      */
    u8       snapshot;               /* COLOR: a feedback copy, never a target */
    u32      csnap;                  /* COLOR target: its feedback copy, kept */
    u32      mips;                   /* TEXTURE: levels the image was created with */
    u32      depth_sample;           /* DEPTH: optional sampled view it owns */
    u32      depth_color;            /* DEPTH: converted image the engine owns */
    u32      view_head;              /* COLOR: intrusive list of VK_ENG_VIEWs */
    u32      view_next;              /* VIEW: next view of the same surface   */
    u8       clr_pending;            /* COLOR/DEPTH: a deferred clear (VK_DEFER_CLEAR) */
    VkImageAspectFlags clr_aspect;   /* what it clears                    */
    VkClearValue clr_value;
} vk_eng_obj;

static vk_eng_obj s_eobj[VK_ENG_MAX_OBJ];

/* ---------------------------------------------------------------------------
 * Deferred clears (VK_DEFER_CLEAR, default on, batched mode only)
 *
 * A clear used to be its own vkCmdClear*Image outside any render pass. On a
 * tile-based GPU (Adreno, Mali) that is the least efficient clear there is:
 * it closes a merged pass (VK_RP_MERGE), and the next pass loads the cleared
 * image back from memory into tile memory. Now a clear is noted on the target
 * and nothing is recorded. The next draw whose framebuffer has that target as
 * an attachment of the same size clears it with vkCmdClearAttachments inside
 * its render pass (the open merged one included). Anything else that reads or
 * writes the image first -- a draw that samples it or uses it at another size,
 * a snapshot, a readback, a present, a CPU write, a view -- records the old
 * vkCmdClear*Image first, so it sees exactly what it saw before. A later clear
 * of the same target replaces the pending one (depth and stencil merge).
 * VK_DEFER_CLEAR=0: every clear recorded at once, as before. */
#define VK_CLR_MAX 256
static u32 s_clr_list[VK_CLR_MAX];
static u32 s_clr_n;
static int vk_clr_on(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("VK_DEFER_CLEAR"); on = !(e && e[0] == '0'); }
    return on;
}
static void vk_clr_forget(u32 h)
{
    if (!h || h >= VK_ENG_MAX_OBJ || !s_eobj[h].clr_pending) return;
    s_eobj[h].clr_pending = 0;
    for (u32 i = 0; i < s_clr_n; i++)
        if (s_clr_list[i] == h) { s_clr_list[i] = s_clr_list[--s_clr_n]; break; }
}

/* Defined with the E2 pipeline state further down. */
static void vk_eng_drop_framebuffers(void);
static void vk_eng_forget_framebuffers(u32 handle);
static void vk_eng2_shutdown(void* user);

static struct {
    u32 rt[RSX_BE_MAX_COLOR_TARGETS], nrt, depth;
} s_eng_bound;

static VkFormat vk_eng_format(rsx_be_format f, u32* bpp)
{
    switch (f) {
    case RSX_BE_FMT_R8:            *bpp = 1;  return VK_FORMAT_R8_UNORM;
    case RSX_BE_FMT_R8G8:          *bpp = 2;  return VK_FORMAT_R8G8_UNORM;
    case RSX_BE_FMT_R8G8B8A8:      *bpp = 4;  return VK_FORMAT_R8G8B8A8_UNORM;
    case RSX_BE_FMT_R16:           *bpp = 2;  return VK_FORMAT_R16_UNORM;
    case RSX_BE_FMT_R16G16:        *bpp = 4;  return VK_FORMAT_R16G16_UNORM;
    case RSX_BE_FMT_R16G16F:       *bpp = 4;  return VK_FORMAT_R16G16_SFLOAT;
    case RSX_BE_FMT_R16G16B16A16F: *bpp = 8;  return VK_FORMAT_R16G16B16A16_SFLOAT;
    case RSX_BE_FMT_R32F:          *bpp = 4;  return VK_FORMAT_R32_SFLOAT;
    case RSX_BE_FMT_R32G32B32A32F: *bpp = 16; return VK_FORMAT_R32G32B32A32_SFLOAT;
    case RSX_BE_FMT_BC1:           *bpp = 8;  return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;  /* per block */
    case RSX_BE_FMT_BC2:           *bpp = 16; return VK_FORMAT_BC2_UNORM_BLOCK;
    case RSX_BE_FMT_BC3:           *bpp = 16; return VK_FORMAT_BC3_UNORM_BLOCK;
    default:                       *bpp = 0;  return VK_FORMAT_UNDEFINED;
    }
}

/* Colour formats the E2 passes render into: RGBA8 for ordinary and display
 * targets, RGBA16F for SET_SURFACE_FORMAT 0xB HDR targets, and R32F / RGBA32F
 * for the float targets a title renders small reductions into. All four are
 * required colour attachment formats in Vulkan 1.0; blending is guaranteed only
 * for the first two (see vk_eng_rt_blendable). */
#define VK_ENG_RT_FORMATS 4
static int vk_eng_rt_index(VkFormat f)
{
    switch (f) {
    case VK_FORMAT_R8G8B8A8_UNORM:      return 0;
    case VK_FORMAT_R16G16B16A16_SFLOAT: return 1;
    case VK_FORMAT_R32_SFLOAT:          return 2;
    case VK_FORMAT_R32G32B32A32_SFLOAT: return 3;
    default:                            return -1;
    }
}

/* Whether the device blends into colour format `f` (guaranteed for RGBA8 and
 * RGBA16F, optional for 32-bit float formats). */
static int vk_eng_rt_blendable(VkFormat f)
{
    if (f == VK_FORMAT_R8G8B8A8_UNORM || f == VK_FORMAT_R16G16B16A16_SFLOAT) return 1;
    VkFormatProperties fp;
    pvkGetPhysicalDeviceFormatProperties(s_vk.phys, f, &fp);
    return (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT) != 0;
}

/* The largest image side the engine creates: the device's own limit once a
 * device is picked, the 4096 Vulkan guarantees before. */
static u32 vk_max_dim(void) { return s_vk.max_dim ? s_vk.max_dim : 4096u; }

static u32 vk_eng_alloc(void)
{
    /* Hand out slots round-robin rather than lowest-first, so a handle the
     * engine releases is not immediately reused: a late or duplicated release
     * of an old handle then finds a free slot instead of a live object. */
    static u32 cursor;
    for (u32 step = 0; step < VK_ENG_MAX_OBJ - 1; step++) {
        const u32 i = 1 + (cursor + step) % (VK_ENG_MAX_OBJ - 1);
        if (s_eobj[i].kind == VK_ENG_FREE) {
            cursor = i % (VK_ENG_MAX_OBJ - 1);
            return i;
        }
    }
    VK_LOG("engine: object table full (%d)\n", VK_ENG_MAX_OBJ);
    return 0;
}

static vk_eng_obj* vk_eng_get(u32 handle, int kind)
{
    if (!handle || handle >= VK_ENG_MAX_OBJ) return NULL;
    vk_eng_obj* o = &s_eobj[handle];
    return (o->kind == kind) ? o : NULL;
}

/* Host staging kept across readbacks and uploads. One buffer allocated,
 * mapped and freed per call is three driver round trips, and on Windows
 * those took from tens of milliseconds to seconds each under load. Each
 * grows to the largest request and is reused after its submission
 * completes; every user waits for that before returning. */
static vk_buffer s_rb_stage, s_up_stage;
static vk_buffer* vk_stage_get(vk_buffer* b, VkDeviceSize size, VkBufferUsageFlags usage)
{
    if (b->buf && b->size >= size) return b;
    if (b->buf) vk_destroy_buffer(b);
    VkDeviceSize cap = (VkDeviceSize)1 << 20;
    while (cap < size) cap *= 2u;
    if (vk_create_host_buffer(b, cap, usage)) { vk_destroy_buffer(b); return NULL; }
    return b;
}

/* Copy `rows` rows of `w` texels from host memory into a w x h rectangle at
 * (x, y) of one level / layer of an image that is in GENERAL. */
/* `z`: the slice of a 3D image (0 for 2D and cube images). */
static int vk_eng_upload_region_z(VkImage img, u32 layer, u32 mip, u32 x, u32 y, u32 z,
                                  u32 w, u32 h, size_t tight, u32 rows,
                                  const void* src, u32 row_bytes)
{
    if (tight > row_bytes) tight = row_bytes;
    {   /* VK_DRAW_BATCH: staged in a ring and recorded into the open batch. */
        VkBufferImageCopy region = {
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, mip, layer, 1 },
            .imageOffset = { (int32_t)x, (int32_t)y, (int32_t)z },
            .imageExtent = { w, h, 1 },
        };
        const int b = vk_eb_upload(img, &region, src, tight, rows, row_bytes);
        if (b != -2) return b;
    }
    /* Unbatched: #552's reused upload staging rather than a buffer created and
     * destroyed per region. */
    vk_buffer* const st = vk_stage_get(&s_up_stage, (VkDeviceSize)tight * rows, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    if (!st || !st->coherent) return -1;
    for (u32 y = 0; y < rows; y++)
        memcpy((u8*)st->ptr + (size_t)y * tight, (const u8*)src + (size_t)y * row_bytes, tight);
    int rc = vk_begin();
    if (!rc) {
        vk_barrier_image(img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
        VkBufferImageCopy region = {
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, mip, layer, 1 },
            .imageOffset = { (int32_t)x, (int32_t)y, (int32_t)z },
            .imageExtent = { w, h, 1 },
        };
        pvkCmdCopyBufferToImage(s_vk.cmd, st->buf, img, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
        rc = vk_submit_and_wait();
    }
    return rc;
}

static int vk_eng_upload_region(VkImage img, u32 layer, u32 mip, u32 x, u32 y,
                                u32 w, u32 h, size_t tight, u32 rows,
                                const void* src, u32 row_bytes)
{
    return vk_eng_upload_region_z(img, layer, mip, x, y, 0, w, h, tight, rows, src, row_bytes);
}

/* The same into the whole of a level, from its origin. */
static int vk_eng_upload_rows(VkImage img, u32 layer, u32 mip, u32 w, u32 h,
                              size_t tight, u32 rows, const void* src, u32 row_bytes)
{
    return vk_eng_upload_region(img, layer, mip, 0, 0, w, h, tight, rows, src, row_bytes);
}

static int vk_eng_upload(VkImage img, u32 layer, u32 mip, u32 w, u32 h, u32 bpp,
                         const void* src, u32 row_bytes)
{
    return vk_eng_upload_rows(img, layer, mip, w, h, (size_t)w * bpp, h, src, row_bytes);
}

struct vk_eng_obj;
static int vk_eng_upload_scaled(struct vk_eng_obj* o, u32 x, u32 y, u32 w, u32 h,
                                const void* rows, u32 row_bytes);

/* NV4097 TEXTURE_CONTROL1 crossbar as a Vulkan component mapping: the shared
 * rsx_texture_component_remap() gives, in A,R,G,B order, which uploaded
 * channel (0..3 = R,G,B,A) or constant each output takes -- the table the
 * Metal backend's swizzle_sel reads. */
static VkComponentSwizzle vk_remap_sel(u8 sel)
{
    switch (sel) {
    case 0: return VK_COMPONENT_SWIZZLE_R;
    case 1: return VK_COMPONENT_SWIZZLE_G;
    case 2: return VK_COMPONENT_SWIZZLE_B;
    case 3: return VK_COMPONENT_SWIZZLE_A;
    case RSX_REMAP_ONE: return VK_COMPONENT_SWIZZLE_ONE;
    default: return VK_COMPONENT_SWIZZLE_ZERO;
    }
}
static VkComponentMapping vk_remap(u32 remap, u32 rsx_fmt)
{
    u8 sel[4];
    rsx_texture_component_remap(remap, rsx_fmt & 0x9Fu, sel);
    VkComponentMapping m = { vk_remap_sel(sel[1]), vk_remap_sel(sel[2]),
                             vk_remap_sel(sel[3]), vk_remap_sel(sel[0]) };
    return m;
}
static int vk_eng_make_view(VkImage img, VkFormat fmt, u32 levels, VkComponentMapping map,
                            int cube, VkImageView* out)
{
    VkImageViewCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = img,
        .viewType = cube == 2 ? VK_IMAGE_VIEW_TYPE_3D : cube ? VK_IMAGE_VIEW_TYPE_CUBE : VK_IMAGE_VIEW_TYPE_2D,
        .format = fmt, .components = map,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, levels ? levels : 1, 0, cube == 1 ? 6u : 1u },
    };
    return pvkCreateImageView(s_vk.device, &vci, NULL, out) == VK_SUCCESS ? 0 : -1;
}

static void vk_pt_start(void);
static void vk_pt_stop(void);
static int vk_fg_start(void);    /* PS3_FRAMEGEN (rsx_vk_framegen.h): 0 when off */
static void vk_fg_stop(void);
static int vk_eng_init(void* user, u32 width, u32 height)
{
    (void)user; (void)width; (void)height;
    memset(s_eobj, 0, sizeof s_eobj);
    memset(&s_eng_bound, 0, sizeof s_eng_bound);
    if (!s_vk.device) return -1;
    if (!vk_fg_start() && rsx_present_thread_requested()) vk_pt_start();
    return 0;
}

static void vk_eng_snapshot_recycle(vk_eng_obj* o);

static void vk_eng_release(void* user, u32 handle)
{
    (void)user;
    if (!handle || handle >= VK_ENG_MAX_OBJ || s_eobj[handle].kind == VK_ENG_FREE) return;
    vk_clr_forget(handle);            /* nobody will see it now */
    if (s_dq_n) vk_dq_drain(0);
    if (s_eobj[handle].kind == VK_ENG_VIEW && s_eobj[handle].surface &&
        s_eobj[handle].surface < VK_ENG_MAX_OBJ) {
        u32* pp = &s_eobj[s_eobj[handle].surface].view_head;
        while (*pp && *pp != handle) pp = &s_eobj[*pp].view_next;
        if (*pp == handle) *pp = s_eobj[handle].view_next;
    }
    if (s_eobj[handle].kind == VK_ENG_COLOR) {
        u32 vi = s_eobj[handle].view_head;
        s_eobj[handle].view_head = 0;
        while (vi) {
            const u32 next = s_eobj[vi].view_next;
            if (s_eobj[vi].kind == VK_ENG_VIEW && s_eobj[vi].surface == handle) {
                vk_dispose_image(&s_eobj[vi].im);
                memset(&s_eobj[vi], 0, sizeof s_eobj[vi]);
            }
            vi = next;
        }
    }
    if (s_eobj[handle].kind == VK_ENG_COLOR && s_eobj[handle].csnap) {
        const u32 c = s_eobj[handle].csnap;   /* vk_eng_color_snapshot's kept copy */
        s_eobj[handle].csnap = 0;
        if (vk_eng_get(c, VK_ENG_COLOR)) vk_eng_release(user, c);
    }
    if (s_eobj[handle].kind == VK_ENG_DEPTH && s_eobj[handle].depth_sample)
        vk_eng_release(user, s_eobj[handle].depth_sample);
    if (s_eobj[handle].kind == VK_ENG_DEPTH && s_eobj[handle].depth_color) {
        const u32 c = s_eobj[handle].depth_color;   /* vk_eng_depth_snapshot_rgba8's copy */
        s_eobj[handle].depth_color = 0;
        if (vk_eng_get(c, VK_ENG_COLOR)) vk_eng_release(user, c);
    }
    if (s_eobj[handle].kind == VK_ENG_DEPTH && s_eobj[handle].surface) {
        const u32 snap = s_eobj[handle].surface;
        s_eobj[handle].surface = 0;
        if (vk_eng_get(snap, VK_ENG_TEXTURE)) vk_eng_release(user, snap);
    }
    if (s_eobj[handle].kind == VK_ENG_COLOR && s_eobj[handle].snapshot) {
        /* Never an attachment, so no framebuffer names it; the image goes
         * back to the pool for the next feedback draw. */
        vk_eng_snapshot_recycle(&s_eobj[handle]);
        memset(&s_eobj[handle], 0, sizeof s_eobj[handle]);
        return;
    }
    if (s_eobj[handle].kind == VK_ENG_COLOR || s_eobj[handle].kind == VK_ENG_DEPTH) {
        if (vk_dq_on()) vk_eng_forget_framebuffers(handle);
        else vk_eng_drop_framebuffers();
    }
    vk_dispose_image(&s_eobj[handle].im);      /* now if idle, else after the batch */
    memset(&s_eobj[handle], 0, sizeof s_eobj[handle]);
}

/* The engine releases each object through the call for its kind: colour
 * targets through color_target_release, depth targets through
 * depth_target_release, and textures, views and colour feedback copies
 * through texture_release. Handles are slots that get reused, so a release
 * naming an object of another kind can only be a stale handle, and freeing
 * it would destroy the live object that now owns the slot. It is refused and
 * reported instead. Free slots pass through: vk_eng_release ignores them. */
static int vk_eng_release_kind_ok(u32 handle, int want_color, int want_depth)
{
    if (!handle || handle >= VK_ENG_MAX_OBJ) return 1;
    const vk_eng_obj* o = &s_eobj[handle];
    if (o->kind == VK_ENG_FREE) return 1;
    const int color = o->kind == VK_ENG_COLOR && !o->snapshot, depth = o->kind == VK_ENG_DEPTH;
    const int ok = want_color ? color : want_depth ? depth : (!color && !depth);
    if (!ok) {
        static u32 logs;
        if (logs++ < 16)
            VK_LOG("engine: stale %s release of object %u (kind %d%s, %ux%u) refused\n",
                   want_color ? "colour target" : want_depth ? "depth target" : "texture", handle,
                   (int)o->kind, o->snapshot ? " snapshot" : "", o->w, o->h);
    }
    return ok;
}
static void vk_eng_texture_release(void* user, u32 handle)
{
    if (vk_eng_release_kind_ok(handle, 0, 0)) vk_eng_release(user, handle);
}
static void vk_eng_color_target_release(void* user, u32 handle)
{
    if (vk_eng_release_kind_ok(handle, 1, 0)) vk_eng_release(user, handle);
}
static void vk_eng_depth_target_release(void* user, u32 handle)
{
    if (vk_eng_release_kind_ok(handle, 0, 1)) vk_eng_release(user, handle);
}

static void vk_eng_snapshot_pool_drain(void);

static void vk_eng_shutdown(void* user)
{
    vk_pt_stop();   /* joins the show thread before anything it uses goes */
    vk_eng2_shutdown(user);
    for (u32 i = 1; i < VK_ENG_MAX_OBJ; i++) vk_eng_release(user, i);
    vk_eng_snapshot_pool_drain();
    vk_ip_drain();                  /* VK_IMG_POOL: after every release above */
    vk_eb_release();
    vk_destroy_buffer(&s_rb_stage);
    vk_destroy_buffer(&s_up_stage);
}

static void vk_eng_submit_and_wait(void* user, u32 reason)
{
    (void)user; (void)reason;      /* every other submission has already completed */
    if (s_eb_pending) vk_eng_flush();
    vk_eb_wait_inflight();          /* VK_FLUSH_NOWAIT: and the frame slots' */
}

static u32 vk_eng_color_target_create(void* user, rsx_be_format fmt, u32 w, u32 h,
                                      const void* seed, u32 seed_row_bytes)
{
    (void)user;
    u32 bpp;
    const VkFormat vf = vk_eng_format(fmt, &bpp);
    const u32 lw = w, lh = h;
    w = vk_rs(w); h = vk_rs(h);
    /* Only formats the E2 passes are built for (vk_eng_rt_index). */
    if (vk_eng_rt_index(vf) < 0 || !w || !h || w > vk_max_dim() || h > vk_max_dim()) {
        VK_LOG("engine: colour target format %d %ux%u not supported yet\n", (int)fmt, w, h);
        return 0;
    }
    const u32 hd = vk_eng_alloc();
    if (!hd) return 0;
    vk_eng_obj* o = &s_eobj[hd];
    if (vk_create_image_pooled(__LINE__, &o->im, vf, w, h,
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                        /* a draw may read it as its own input attachment (vk_fbf_mode) */
                        (vk_fbf_mode() ? VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT : 0),
                        VK_IMAGE_ASPECT_COLOR_BIT)) {
        vk_destroy_image(&o->im); return 0;
    }
    o->kind = VK_ENG_COLOR; o->fmt = vf; o->bpp = bpp; o->w = w; o->h = h;
    o->lw = lw; o->lh = lh;
    /* UNDEFINED -> GENERAL, then the guest's own bytes when the engine could
     * resolve them, else transparent black so the contents are defined. */
    /* With draw batching the init joins the open batch (as the scratch depth
     * and the snapshots do): a round trip per new target was 4-5 GPU waits a
     * frame on Adreno. The draws into the target come after it in the same
     * command buffer, behind the full barrier each batched command starts with. */
    const int batch = vk_eb_active() && vk_init_batch_on();
    if (!(batch && s_eb_pending) && vk_begin()) { vk_eng_release(user, hd); return 0; }
    if (batch) vk_cmd_after_everything(s_vk.cmd);
    vk_barrier_image(o->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
    VkClearColorValue zero = { .float32 = { 0.0f, 0.0f, 0.0f, 0.0f } };
    VkImageSubresourceRange r = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    pvkCmdClearColorImage(s_vk.cmd, o->im.img, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &r);
    vk_barrier_image(o->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
    if (batch) { if (++s_eb_pending >= vk_eb_max()) vk_eng_flush_cap(); }
    else if (vk_submit_and_wait()) { vk_eng_release(user, hd); return 0; }
    if (seed && seed_row_bytes)
        vk_eng_upload_scaled(o, 0, 0, lw, lh, seed, seed_row_bytes);
    return hd;
}

static u32 vk_eng_depth_target_create(void* user, u32 w, u32 h)
{
    (void)user;
    const u32 lw = w, lh = h;
    w = vk_rs(w); h = vk_rs(h);
    if (!w || !h || w > vk_max_dim() || h > vk_max_dim()) return 0;
    const u32 hd = vk_eng_alloc();
    if (!hd) return 0;
    vk_eng_obj* o = &s_eobj[hd];
    VkFormatProperties properties;
    pvkGetPhysicalDeviceFormatProperties(s_vk.phys, s_vk.depth_format, &properties);
    VkImageUsageFlags usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)
        usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if (vk_create_image_pooled(__LINE__, &o->im, s_vk.depth_format, w, h, usage, s_vk.depth_aspect)) {
        vk_destroy_image(&o->im); return 0;
    }
    o->kind = VK_ENG_DEPTH; o->fmt = s_vk.depth_format; o->w = w; o->h = h;
    o->lw = lw; o->lh = lh;
    if (usage & VK_IMAGE_USAGE_SAMPLED_BIT) {
        const u32 view = vk_eng_alloc();
        if (view) {
            VkImageViewCreateInfo vi = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                .image = o->im.img, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = o->fmt,
                .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 },
            };
            if (pvkCreateImageView(s_vk.device, &vi, NULL, &s_eobj[view].im.view) == VK_SUCCESS) {
                s_eobj[view].kind = VK_ENG_VIEW;
                o->depth_sample = view;
            }
        }
    }
    /* Far plane, for the reason the display depth starts there. */
    const int batch = vk_eb_active() && vk_init_batch_on();
    if (!(batch && s_eb_pending) && vk_begin()) { vk_eng_release(user, hd); return 0; }
    if (batch) vk_cmd_after_everything(s_vk.cmd);
    vk_barrier_image(o->im.img, s_vk.depth_aspect, VK_IMAGE_LAYOUT_UNDEFINED);
    VkClearDepthStencilValue far_plane = { 1.0f, 0 };
    VkImageSubresourceRange r = { s_vk.depth_aspect, 0, 1, 0, 1 };
    pvkCmdClearDepthStencilImage(s_vk.cmd, o->im.img, VK_IMAGE_LAYOUT_GENERAL, &far_plane, 1, &r);
    vk_barrier_image(o->im.img, s_vk.depth_aspect, VK_IMAGE_LAYOUT_GENERAL);
    if (batch) { if (++s_eb_pending >= vk_eb_max()) vk_eng_flush_cap(); }
    else if (vk_submit_and_wait()) { vk_eng_release(user, hd); return 0; }
    return hd;
}

static void vk_eng_bind_targets(void* user, const u32* surfaces, u32 count, u32 depth)
{
    (void)user;
    if (count > RSX_BE_MAX_COLOR_TARGETS) count = RSX_BE_MAX_COLOR_TARGETS;
    for (u32 i = 0; i < RSX_BE_MAX_COLOR_TARGETS; i++)
        s_eng_bound.rt[i] = (i < count && surfaces) ? surfaces[i] : 0;
    s_eng_bound.nrt = count;
    s_eng_bound.depth = depth;
}

/* The clear as it was always recorded: outside a pass, into the batch. */
static void vk_clr_record_image(vk_eng_obj* o, VkImageAspectFlags aspect, const VkClearValue* v)
{
    if (o->kind == VK_ENG_COLOR) {
        VkImageSubresourceRange r = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        vk_barrier_image(o->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
        pvkCmdClearColorImage(s_vk.cmd, o->im.img, VK_IMAGE_LAYOUT_GENERAL, &v->color, 1, &r);
    } else {
        VkImageSubresourceRange r = { aspect, 0, 1, 0, 1 };
        vk_barrier_image(o->im.img, s_vk.depth_aspect, VK_IMAGE_LAYOUT_GENERAL);
        pvkCmdClearDepthStencilImage(s_vk.cmd, o->im.img, VK_IMAGE_LAYOUT_GENERAL,
                                     &v->depthStencil, 1, &r);
    }
}

/* Record object h's pending clear now, outside any pass. */
static void vk_clr_resolve(u32 h)
{
    if (!h || h >= VK_ENG_MAX_OBJ || !s_eobj[h].clr_pending) return;
    vk_eng_obj* o = &s_eobj[h];
    const VkImageAspectFlags aspect = o->clr_aspect;
    const VkClearValue v = o->clr_value;
    vk_clr_forget(h);
    if (o->kind != VK_ENG_COLOR && o->kind != VK_ENG_DEPTH) return;
    if (!s_eb_pending && vk_begin()) return;
    vk_clr_record_image(o, aspect, &v);
    vk_eb_recorded();
}
static void vk_clr_resolve_all(void)
{
    while (s_clr_n) vk_clr_resolve(s_clr_list[s_clr_n - 1]);
}
/* Note a clear on o (batched mode); 0 when it has to be recorded now. */
static int vk_clr_defer(u32 h, VkImageAspectFlags aspect, const VkClearValue* v)
{
    if (!vk_clr_on() || !vk_eb_active()) return 0;
    vk_eng_obj* o = &s_eobj[h];
    if (o->clr_pending) {
        if (o->kind == VK_ENG_COLOR) o->clr_value.color = v->color;
        else {
            if (aspect & VK_IMAGE_ASPECT_DEPTH_BIT) o->clr_value.depthStencil.depth = v->depthStencil.depth;
            if (aspect & VK_IMAGE_ASPECT_STENCIL_BIT) o->clr_value.depthStencil.stencil = v->depthStencil.stencil;
        }
        o->clr_aspect |= aspect;
        return 1;
    }
    if (s_clr_n >= VK_CLR_MAX) return 0;
    o->clr_pending = 1;
    o->clr_aspect = aspect;
    o->clr_value = *v;
    s_clr_list[s_clr_n++] = h;
    return 1;
}

static void vk_eng_clear_color(void* user, u32 surface, const float rgba[4])
{
    (void)user;
    /* The debug hook reports the last colour asked for, as Metal's does. */
    s_vk.clear_argb = ((u32)(rgba[3] * 255.0f + 0.5f) << 24) |
                      ((u32)(rgba[0] * 255.0f + 0.5f) << 16) |
                      ((u32)(rgba[1] * 255.0f + 0.5f) <<  8) |
                       (u32)(rgba[2] * 255.0f + 0.5f);
    vk_eng_obj* o = vk_eng_get(surface, VK_ENG_COLOR);
    if (!o) return;
    {
        VkClearValue cv;
        memcpy(cv.color.float32, rgba, sizeof cv.color.float32);
        if (vk_clr_defer(surface, VK_IMAGE_ASPECT_COLOR_BIT, &cv)) return;
        vk_clr_forget(surface);       /* recorded below; nothing older stays pending */
    }
    const int batched = vk_eb_active();
    if (batched ? (!s_eb_pending && vk_begin()) : vk_begin()) return;
    VkClearColorValue v;
    memcpy(v.float32, rgba, sizeof v.float32);
    VkImageSubresourceRange r = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    vk_barrier_image(o->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
    pvkCmdClearColorImage(s_vk.cmd, o->im.img, VK_IMAGE_LAYOUT_GENERAL, &v, 1, &r);
    if (batched) vk_eb_recorded();
    else vk_submit_and_wait();
}

static void vk_eng_clear_depth_stencil(void* user, u32 depth, u32 flags,
                                       float depth_value, u8 stencil)
{
    (void)user;
    vk_eng_obj* o = vk_eng_get(depth, VK_ENG_DEPTH);
    VkImageAspectFlags aspect = 0;
    if (flags & RSX_BE_CLEAR_DEPTH) aspect |= VK_IMAGE_ASPECT_DEPTH_BIT;
    if (flags & RSX_BE_CLEAR_STENCIL) aspect |= s_vk.depth_aspect & VK_IMAGE_ASPECT_STENCIL_BIT;
    if (!o || !aspect) return;
    {
        VkClearValue cv;
        cv.depthStencil.depth = depth_value; cv.depthStencil.stencil = stencil;
        if (vk_clr_defer(depth, aspect, &cv)) return;
        /* Recorded now. An older pending clear of the other aspect goes first. */
        if (o->clr_pending) vk_clr_resolve(depth);
    }
    const int batched = vk_eb_active();
    if (batched ? (!s_eb_pending && vk_begin()) : vk_begin()) return;
    VkClearDepthStencilValue d = { depth_value, stencil };
    VkImageSubresourceRange r = { aspect, 0, 1, 0, 1 };
    vk_barrier_image(o->im.img, s_vk.depth_aspect, VK_IMAGE_LAYOUT_GENERAL);
    pvkCmdClearDepthStencilImage(s_vk.cmd, o->im.img, VK_IMAGE_LAYOUT_GENERAL, &d, 1, &r);
    if (batched) vk_eb_recorded();
    else vk_submit_and_wait();
}

/* ---------------------------------------------------------------------------
 * Opt-in present thread (PS3RECOMP_RSX_PRESENT_THREAD=1)
 *
 * rsx_present_thread.h owns the ring, the show thread and the counters; these
 * are the Vulkan halves, on the register-file engine path. The vtable path
 * keeps the ordinary present, with a one-time message. A periodic frame dump
 * (PS3RECOMP_VK_DUMP, every PS3RECOMP_VK_DUMP_EVERY-th frame) is copied from
 * the staging image of each dumped frame and written by the presenting
 * thread; the show thread and the window are untouched.
 *
 * Stage (the presenting thread, under present_mu like vk_eng_present): after
 * a full dependency on everything submitted before, blit the flipped surface
 * into this slot's staging image on a command buffer of the stage's own pool,
 * and submit. present_order then makes the walker's next command buffer wait
 * for that copy, so no later write reaches the surface before it is read.
 * Nothing waits for a swapchain image.
 *
 * Show (the present thread): acquire a swapchain image with a finite timeout,
 * so a shutdown is never stuck behind it; on the show's own pool blit the
 * staging image into the offscreen target and that into the image (the same
 * letterboxed window blit as every present); submit, waiting for the image on
 * the GPU, and present. The stage it shows was submitted before the slot was
 * handed over, so queue order puts the show after it, and a later stage into
 * the same slot after the show. In this mode only the show thread uses the
 * offscreen target and the swapchain.
 *
 * Off (the default) none of this is created and vk_eng_present is unchanged.
 * -------------------------------------------------------------------------*/
#define VK_PT_STAGE_CMDS 6
#define VK_PT_SHOW_SLOTS 3
static struct {
    rsx_present_thread* pt;
    int stopping;                                   /* atomic */
    VkCommandPool stage_pool;                       /* presenting thread */
    VkCommandBuffer stage_cmds[VK_PT_STAGE_CMDS];
    VkFence stage_fences[VK_PT_STAGE_CMDS];
    int stage_busy[VK_PT_STAGE_CMDS];               /* atomic: submitted, not yet waited */
    u32 stage_next;
    unsigned long long staged;                      /* presenting thread: frames staged */
    vk_image img[RSX_PRESENT_THREAD_MAX_DEPTH];     /* the staging images */
    u32 img_w[RSX_PRESENT_THREAD_MAX_DEPTH], img_h[RSX_PRESENT_THREAD_MAX_DEPTH];
    int img_fresh[RSX_PRESENT_THREAD_MAX_DEPTH];    /* still UNDEFINED */
    VkCommandPool show_pool;                        /* present thread */
    VkCommandBuffer show_cmds[VK_PT_SHOW_SLOTS];
    VkFence show_fences[VK_PT_SHOW_SLOTS];
    VkSemaphore show_acquire[VK_PT_SHOW_SLOTS];
    int show_busy[VK_PT_SHOW_SLOTS];
    u32 show_next;
} s_vpt;

/* Any thread: every stage copy submitted so far has finished (a surface is
 * about to be destroyed). */
static void vk_pt_wait_stages(void)
{
    for (u32 i = 0; i < VK_PT_STAGE_CMDS; i++)
        if (__atomic_load_n(&s_vpt.stage_busy[i], __ATOMIC_ACQUIRE) && s_vpt.stage_fences[i])
            vk_wait_fence_ft(&s_vpt.stage_fences[i], 1, __LINE__);
}

/* 1 when one of the fences vk_present_wait_present would wait on has not
 * signalled yet. Reads only: a fence the present thread resets meanwhile
 * reads as unsignalled, which errs on the side of "busy". */
static int vk_present_busy_nb(void)
{
    for (u32 i = 0; i < VK_PRESENT_SLOTS; i++)
        if (__atomic_load_n(&s_vk.present_busy[i], __ATOMIC_ACQUIRE) && s_vk.present_fences[i] &&
            pvkGetFenceStatus(s_vk.device, s_vk.present_fences[i]) != VK_SUCCESS) return 1;
    for (u32 i = 0; i < VK_PT_STAGE_CMDS; i++)
        if (__atomic_load_n(&s_vpt.stage_busy[i], __ATOMIC_ACQUIRE) && s_vpt.stage_fences[i] &&
            pvkGetFenceStatus(s_vk.device, s_vpt.stage_fences[i]) != VK_SUCCESS) return 1;
    return 0;
}

static void vk_pt_destroy_image(u32 slot)   /* the queue is idle */
{
    vk_image* im = &s_vpt.img[slot];
    if (im->view) pvkDestroyImageView(s_vk.device, im->view, NULL);
    if (im->img)  pvkDestroyImage(s_vk.device, im->img, NULL);
    if (im->mem)  pvkFreeMemory(s_vk.device, im->mem, NULL);
    memset(im, 0, sizeof *im);
    s_vpt.img_w[slot] = s_vpt.img_h[slot] = 0;
}

static int vk_pt_stage(void* user, uint32_t slot, uint32_t surface)
{
    (void)user;
    vk_eng_obj* o = vk_eng_get(surface, VK_ENG_COLOR);
    if (!o || slot >= RSX_PRESENT_THREAD_MAX_DEPTH) return 0;
    /* The staging image has the offscreen target's size, which the window
     * blit reads. vk_create_image makes a view, so it needs a viewable usage
     * besides the transfers. */
    if (!s_vpt.img[slot].img) {
        if (vk_create_image(&s_vpt.img[slot], VK_FORMAT_R8G8B8A8_UNORM, s_vk.width, s_vk.height,
                            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                            VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT)) {
            VK_LOG("present thread: staging image could not be created\n");
            return 0;
        }
        s_vpt.img_w[slot] = s_vk.width; s_vpt.img_h[slot] = s_vk.height;
        s_vpt.img_fresh[slot] = 1;
    }
    const u32 c = s_vpt.stage_next;
    s_vpt.stage_next = (c + 1u) % VK_PT_STAGE_CMDS;
    if (__atomic_load_n(&s_vpt.stage_busy[c], __ATOMIC_ACQUIRE)) {   /* six stages back: GPU lag only */
        vk_wait_fence_ft(&s_vpt.stage_fences[c], 1, __LINE__);
        __atomic_store_n(&s_vpt.stage_busy[c], 0, __ATOMIC_RELEASE);
    }
    pthread_mutex_lock(&s_vk.present_mu);
    VkCommandBuffer cb = s_vpt.stage_cmds[c];
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    if (pvkResetCommandBuffer(cb, 0) != VK_SUCCESS || pvkBeginCommandBuffer(cb, &bi) != VK_SUCCESS) {
        pthread_mutex_unlock(&s_vk.present_mu);
        VK_LOG("present thread: stage recording failed\n");
        return 0;
    }
    vk_cmd_after_everything(cb);
    vk_barrier_image_on(cb, o->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
    vk_barrier_image_on(cb, s_vpt.img[slot].img, VK_IMAGE_ASPECT_COLOR_BIT,
                        s_vpt.img_fresh[slot] ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL);
    VkImageBlit blit = {
        .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .srcOffsets = { { 0, 0, 0 }, { (int32_t)o->w, (int32_t)o->h, 1 } },
        .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .dstOffsets = { { 0, 0, 0 }, { (int32_t)s_vk.width, (int32_t)s_vk.height, 1 } },
    };
    pvkCmdBlitImage(cb, o->im.img, VK_IMAGE_LAYOUT_GENERAL,
                    s_vpt.img[slot].img, VK_IMAGE_LAYOUT_GENERAL, 1, &blit,
                    (o->w == s_vk.width && o->h == s_vk.height) ? VK_FILTER_NEAREST : VK_FILTER_LINEAR);
    /* PS3RECOMP_VK_DUMP: every dump_every-th staged frame is also copied from
     * its staging image into `readback` (which only a read-back present uses,
     * and there is none in this mode) and written out once the stage has run,
     * on this thread, as the read-back present does. */
    const int dump = s_vk.dump_path && s_vk.readback.buf && (++s_vpt.staged % s_vk.dump_every) == 0;
    if (dump) {
        vk_barrier_image_on(cb, s_vpt.img[slot].img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
        VkBufferImageCopy region = {
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .imageExtent = { s_vk.width, s_vk.height, 1 },
        };
        pvkCmdCopyImageToBuffer(cb, s_vpt.img[slot].img, VK_IMAGE_LAYOUT_GENERAL,
                                s_vk.readback.buf, 1, &region);
        VkBufferMemoryBarrier host = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = s_vk.readback.buf, .offset = 0, .size = VK_WHOLE_SIZE,
        };
        pvkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                              0, 0, NULL, 1, &host, 0, NULL);
    }
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                        .commandBufferCount = 1, .pCommandBuffers = &cb };
    pvkResetFences(s_vk.device, 1, &s_vpt.stage_fences[c]);
    if (pvkEndCommandBuffer(cb) != VK_SUCCESS || vk_queue_submit(&si, s_vpt.stage_fences[c]) != VK_SUCCESS) {
        pthread_mutex_unlock(&s_vk.present_mu);
        VK_LOG("present thread: stage submission failed\n");
        return 0;
    }
    __atomic_store_n(&s_vpt.stage_busy[c], 1, __ATOMIC_RELEASE);
    s_vpt.img_fresh[slot] = 0;
    s_vk.present_order = 1;                 /* later writes wait for this copy */
    pthread_mutex_unlock(&s_vk.present_mu);
    if (dump) {
        /* Outside present_mu, so a held stage can leave its hold. Only this
         * thread stages, so `readback` is not reused meanwhile. A dumped
         * frame waits for its copy, as a read-back present does. */
        vk_wait_fence_ft(&s_vpt.stage_fences[c], 1, __LINE__);
        vk_invalidate(&s_vk.readback);
        const unsigned char* px = (const unsigned char*)s_vk.readback.ptr;
        const size_t centre = ((size_t)(s_vk.height / 2) * s_vk.width + s_vk.width / 2) * 4;
        s_vk.last_center = ((u32)px[centre] << 16) | ((u32)px[centre + 1] << 8) | (u32)px[centre + 2];
        s_vk.present_readback_count++;
        vk_dump_ppm(px);
    }
    /* VK_PRESENT_PROF with the present thread: the walker's per-frame waits,
     * reported from here, once per staged guest frame. */
    if (vk_pp_on()) vk_pp_note();
    return 1;
}

static int vk_pt_show(void* user, uint32_t slot, rsx_present_show_timing* timing)
{
    (void)user;
    if (slot >= RSX_PRESENT_THREAD_MAX_DEPTH || !s_vpt.img[slot].img) return 0;
    const uint64_t t0 = rsx_present_thread_now();
    const u32 k = s_vpt.show_next;
    s_vpt.show_next = (k + 1u) % VK_PT_SHOW_SLOTS;
    if (s_vpt.show_busy[k]) {
        vk_wait_fence_ft(&s_vpt.show_fences[k], 1, __LINE__);
        s_vpt.show_busy[k] = 0;
    }
    u32 idx = 0;
    int window = s_vk.windowed && (s_vk.swapchain || s_vk_resized) && !vk_window_hidden();
    if (window && s_vk_resized) {
        vk_swapchain_lost();
        window = s_vk.windowed && s_vk.swapchain && !s_vk_resized;
    }
    if (window) {
        VkResult r;
        for (;;) {
            r = pvkAcquireNextImageKHR(s_vk.device, s_vk.swapchain, 100000000ull /* 100 ms */,
                                       s_vpt.show_acquire[k], VK_NULL_HANDLE, &idx);
            if ((r == VK_TIMEOUT || r == VK_NOT_READY) && !__atomic_load_n(&s_vpt.stopping, __ATOMIC_ACQUIRE))
                continue;
            break;
        }
        if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_ERROR_SURFACE_LOST_KHR) { vk_swapchain_lost(); window = 0; }
        else if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) {
            if (r != VK_TIMEOUT && r != VK_NOT_READY)
                VK_LOG("present thread: vkAcquireNextImageKHR failed (VkResult %d)\n", (int)r);
            window = 0;
        }
        if (!window) { timing->acquire_ns = rsx_present_thread_now() - t0; return 0; }
    }
    const uint64_t t1 = rsx_present_thread_now();
    timing->acquire_ns = t1 - t0;
    VkCommandBuffer cb = s_vpt.show_cmds[k];
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    if (pvkResetCommandBuffer(cb, 0) != VK_SUCCESS || pvkBeginCommandBuffer(cb, &bi) != VK_SUCCESS) {
        VK_LOG("present thread: show recording failed\n");
        return 0;   /* an acquired image stays unpresented; a later acquire recycles it */
    }
    vk_barrier_image_on(cb, s_vpt.img[slot].img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
    vk_barrier_image_on(cb, s_vk.color.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
    VkImageBlit blit = {
        .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .srcOffsets = { { 0, 0, 0 }, { (int32_t)s_vpt.img_w[slot], (int32_t)s_vpt.img_h[slot], 1 } },
        .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .dstOffsets = { { 0, 0, 0 }, { (int32_t)s_vk.width, (int32_t)s_vk.height, 1 } },
    };
    pvkCmdBlitImage(cb, s_vpt.img[slot].img, VK_IMAGE_LAYOUT_GENERAL,
                    s_vk.color.img, VK_IMAGE_LAYOUT_GENERAL, 1, &blit,
                    (s_vpt.img_w[slot] == s_vk.width && s_vpt.img_h[slot] == s_vk.height)
                        ? VK_FILTER_NEAREST : VK_FILTER_LINEAR);
    if (window) vk_record_window_blit(cb, idx);
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                        .waitSemaphoreCount = window ? 1u : 0u, .pWaitSemaphores = &s_vpt.show_acquire[k],
                        .pWaitDstStageMask = &wait_stage,
                        .commandBufferCount = 1, .pCommandBuffers = &cb,
                        .signalSemaphoreCount = window ? 1u : 0u,
                        .pSignalSemaphores = window ? &s_vk.sc_done[idx] : NULL };
    pvkResetFences(s_vk.device, 1, &s_vpt.show_fences[k]);
    if (pvkEndCommandBuffer(cb) != VK_SUCCESS || vk_queue_submit(&si, s_vpt.show_fences[k]) != VK_SUCCESS) {
        VK_LOG("present thread: show submission failed\n");
        return 0;
    }
    s_vpt.show_busy[k] = 1;
    __atomic_add_fetch(&s_vk.presented, 1, __ATOMIC_RELAXED);
    if (window) {
        VkPresentInfoKHR pi = {
            .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
            .waitSemaphoreCount = 1, .pWaitSemaphores = &s_vk.sc_done[idx],
            .swapchainCount = 1, .pSwapchains = &s_vk.swapchain, .pImageIndices = &idx,
        };
        const VkResult r = vk_queue_present(&pi);
        if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_ERROR_SURFACE_LOST_KHR || r == VK_SUBOPTIMAL_KHR) vk_swapchain_lost();
        else if (r != VK_SUCCESS) VK_LOG("present thread: vkQueuePresentKHR failed (VkResult %d)\n", (int)r);
        /* PS3RECOMP_VK_FPS=1 with the present thread: every shown frame is a
         * guest frame (the staged ones it dropped are in its own stats line). */
        if (s_vk.fps_on && (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR)) {
            metal_frame_rate_guest(&s_vk.fps);
            metal_frame_rate_presented(&s_vk.fps, vk_now_seconds());
            vk_fps_report(0);
        }
    }
    timing->blit_ns = rsx_present_thread_now() - t1;
    return 1;
}

static void vk_pt_discard(void* user, uint32_t slot)
{
    (void)user; (void)slot;   /* the staging image stays for the slot's next frame */
}

static void vk_pt_stop(void)
{
    vk_fg_stop();   /* PS3_FRAMEGEN's presenter, which borrows the stage ring below */
    __atomic_store_n(&s_vpt.stopping, 1, __ATOMIC_RELEASE);
    rsx_present_thread_destroy(s_vpt.pt);   /* joins; discards what is still staged */
    s_vpt.pt = NULL;
    if (!s_vk.device || (!s_vpt.stage_pool && !s_vpt.show_pool)) { memset(&s_vpt, 0, sizeof s_vpt); return; }
    vk_device_idle();
    for (u32 i = 0; i < RSX_PRESENT_THREAD_MAX_DEPTH; i++) vk_pt_destroy_image(i);
    for (u32 i = 0; i < VK_PT_STAGE_CMDS; i++)
        if (s_vpt.stage_fences[i]) pvkDestroyFence(s_vk.device, s_vpt.stage_fences[i], NULL);
    for (u32 i = 0; i < VK_PT_SHOW_SLOTS; i++) {
        if (s_vpt.show_fences[i]) pvkDestroyFence(s_vk.device, s_vpt.show_fences[i], NULL);
        if (s_vpt.show_acquire[i]) pvkDestroySemaphore(s_vk.device, s_vpt.show_acquire[i], NULL);
    }
    if (s_vpt.stage_pool) pvkDestroyCommandPool(s_vk.device, s_vpt.stage_pool, NULL);
    if (s_vpt.show_pool) pvkDestroyCommandPool(s_vk.device, s_vpt.show_pool, NULL);
    memset(&s_vpt, 0, sizeof s_vpt);
}

static void vk_pt_start(void)
{
    if (s_vpt.pt || !s_vk.device) return;
    memset(&s_vpt, 0, sizeof s_vpt);
    VkCommandPoolCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                    .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                                    .queueFamilyIndex = s_vk.queue_family };
    VkCommandBufferAllocateInfo cai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY };
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkSemaphoreCreateInfo semi = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    int ok = pvkCreateCommandPool(s_vk.device, &pci, NULL, &s_vpt.stage_pool) == VK_SUCCESS &&
             pvkCreateCommandPool(s_vk.device, &pci, NULL, &s_vpt.show_pool) == VK_SUCCESS;
    if (ok) {
        cai.commandPool = s_vpt.stage_pool; cai.commandBufferCount = VK_PT_STAGE_CMDS;
        ok = pvkAllocateCommandBuffers(s_vk.device, &cai, s_vpt.stage_cmds) == VK_SUCCESS;
    }
    if (ok) {
        cai.commandPool = s_vpt.show_pool; cai.commandBufferCount = VK_PT_SHOW_SLOTS;
        ok = pvkAllocateCommandBuffers(s_vk.device, &cai, s_vpt.show_cmds) == VK_SUCCESS;
    }
    for (u32 i = 0; ok && i < VK_PT_STAGE_CMDS; i++)
        ok = pvkCreateFence(s_vk.device, &fci, NULL, &s_vpt.stage_fences[i]) == VK_SUCCESS;
    for (u32 i = 0; ok && i < VK_PT_SHOW_SLOTS; i++)
        ok = pvkCreateFence(s_vk.device, &fci, NULL, &s_vpt.show_fences[i]) == VK_SUCCESS &&
             pvkCreateSemaphore(s_vk.device, &semi, NULL, &s_vpt.show_acquire[i]) == VK_SUCCESS;
    if (ok) {
        const rsx_present_hooks hooks = { NULL, vk_pt_stage, vk_pt_show, vk_pt_discard };
        s_vpt.pt = rsx_present_thread_create(&hooks,
                       rsx_present_thread_depth_from(getenv("PS3RECOMP_RSX_PRESENT_THREAD_DEPTH")));
    }
    if (!s_vpt.pt) {
        VK_LOG("present thread could not start; presents stay on the presenting thread\n");
        vk_pt_stop();
    }
}

static u32 vk_post_frame(void* user, u32 surface);   /* the post passes, below */

/* PS3_FRAMEGEN: frame generation (ZeroFG) and its presenter. */
#include "rsx_vk_framegen.h"

/* The named surface becomes the frame: blit it onto the display image, then
 * the existing present does the readback, the PPM dump and the window. */
static void vk_eng_present(void* user, u32 surface)
{
    (void)user;
    if (!s_vk.device) return;
    vk_pc_tick();
    if (vk_ip_enabled()) vk_ip_tick();       /* VK_IMG_POOL: A/B switch, trim, stats */
    if (vk_memstat_on()) vk_memstat_tick();  /* PS3RECOMP_VK_MEMSTAT: churn per frame */
    vk_clr_resolve_all();             /* whatever is shown, and whatever the post passes read */
    if (vk_ebf_busy()) vk_ebf_poll();   /* VK_FLUSH_NOWAIT: what has completed meanwhile */
    if (s_dq_n) vk_dq_drain(0);
    vk_vb_present_drain();
    if (vk_fg_present(user, surface)) {   /* PS3_FRAMEGEN: staged for its presenter (rsx_vk_framegen.h) */
        s_g.last_draws = s_g.draws;
        s_g.draws = 0;
        return;
    }
    if (s_vpt.pt) {   /* present thread: stage the surface and return (above) */
        if (s_eb_pending) vk_eng_flush_cap();
        (void)rsx_present_thread_submit(s_vpt.pt, surface);
        s_g.last_draws = s_g.draws;
        s_g.draws = 0;
        return;
    }
    surface = vk_post_frame(user, surface);   /* PS3_AA, PS3_SHARPEN, ... (or the surface itself) */
    if (s_eb_pending) vk_eng_flush_cap();   /* the present records on its own buffer */
    vk_eng_obj* o = vk_eng_get(surface, VK_ENG_COLOR);
    pthread_mutex_lock(&s_vk.present_mu);
    VkCommandBuffer cb = vk_present_record_begin();
    if (cb) {
        if (o) {
            vk_barrier_image_on(cb, o->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
            vk_barrier_image_on(cb, s_vk.color.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
            VkImageBlit blit = {
                .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                .srcOffsets = { { 0, 0, 0 }, { (int32_t)o->w, (int32_t)o->h, 1 } },
                .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                .dstOffsets = { { 0, 0, 0 }, { (int32_t)s_vk.width, (int32_t)s_vk.height, 1 } },
            };
            pvkCmdBlitImage(cb, o->im.img, VK_IMAGE_LAYOUT_GENERAL,
                            s_vk.color.img, VK_IMAGE_LAYOUT_GENERAL, 1, &blit,
                            (o->w == s_vk.width && o->h == s_vk.height) ? VK_FILTER_NEAREST
                                                                        : VK_FILTER_LINEAR);
            if (s_rs_on && s_rs_hi.img) {   /* and the full-size frame the window gets */
                vk_barrier_image_on(cb, s_rs_hi.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
                VkImageBlit hb = blit;
                hb.dstOffsets[1].x = (int32_t)s_rs_hw; hb.dstOffsets[1].y = (int32_t)s_rs_hh;
                pvkCmdBlitImage(cb, o->im.img, VK_IMAGE_LAYOUT_GENERAL,
                                s_rs_hi.img, VK_IMAGE_LAYOUT_GENERAL, 1, &hb,
                                (o->w == s_rs_hw && o->h == s_rs_hh) ? VK_FILTER_NEAREST : VK_FILTER_LINEAR);
            }
        }
        vk_present_record_end(cb);
    }
    pthread_mutex_unlock(&s_vk.present_mu);
    s_g.last_draws = s_g.draws;
    s_g.draws = 0;
}

/* Pixels a 2D transfer put into guest memory, pushed into the colour target
 * that rectangle belongs to. */
static void vk_eng_color_target_write(void* user, u32 surface, u32 x, u32 y,
                                      u32 w, u32 h, const void* rows, u32 row_bytes)
{
    (void)user;
    vk_clr_resolve(surface);          /* the clear came first */
    vk_eng_obj* o = vk_eng_get(surface, VK_ENG_COLOR);
    if (!o || o->fmt != VK_FORMAT_R8G8B8A8_UNORM) return;   /* rows are R,G,B,A */
    if (!rows || !w || !h || x + w > o->lw || y + h > o->lh) return;
    vk_eng_upload_scaled(o, x, y, w, h, rows, row_bytes);
}

/* Guest rows into a target: as they are at 1x, else each guest pixel widened
 * to the block of image pixels it covers (nearest). */
static int vk_eng_upload_scaled(vk_eng_obj* o, u32 x, u32 y, u32 w, u32 h,
                                const void* rows, u32 row_bytes)
{
    if (!s_rs_on)
        return vk_eng_upload_region(o->im.img, 0, 0, x, y, w, h, (size_t)w * o->bpp, h, rows, row_bytes);
    const u32 px = vk_rs(x), py = vk_rs(y), pw = vk_rs(x + w) - px, ph = vk_rs(y + h) - py;
    if (!pw || !ph || px + pw > o->w || py + ph > o->h || !o->bpp) return -1;
    const size_t tight = (size_t)pw * o->bpp;
    u8* big = (u8*)malloc(tight * ph);
    if (!big) return -1;
    for (u32 r = 0; r < ph; r++) {
        u32 sy = (u32)(((float)(py + r) + 0.5f) / s_rs) ;
        sy = sy < y ? 0 : sy - y >= h ? h - 1 : sy - y;
        const u8* src = (const u8*)rows + (size_t)sy * row_bytes;
        u8* dst = big + (size_t)r * tight;
        for (u32 c = 0; c < pw; c++) {
            u32 sx = (u32)(((float)(px + c) + 0.5f) / s_rs);
            sx = sx < x ? 0 : sx - x >= w ? w - 1 : sx - x;
            memcpy(dst + (size_t)c * o->bpp, src + (size_t)sx * o->bpp, o->bpp);
        }
    }
    const int rc = vk_eng_upload_region(o->im.img, 0, 0, px, py, pw, ph, tight, ph, big, (u32)tight);
    free(big);
    return rc;
}

/* An image region of pw x ph pixels reduced to the guest's w x h: the mean of
 * the pixels each guest pixel covers for 8-bit RGBA, the centre one otherwise. */
static void vk_rs_reduce(const u8* src, u32 pw, u32 ph, u32 bpp, u8* out, u32 out_pitch, u32 w, u32 h)
{
    for (u32 y = 0; y < h; y++) {
        u32 y0 = (u32)((float)y * s_rs), y1 = (u32)((float)(y + 1) * s_rs);
        if (y1 > ph) y1 = ph;
        if (y1 <= y0) y1 = y0 + 1 <= ph ? y0 + 1 : ph, y0 = y1 - 1;
        u8* dst = out + (size_t)y * out_pitch;
        for (u32 x = 0; x < w; x++) {
            u32 x0 = (u32)((float)x * s_rs), x1 = (u32)((float)(x + 1) * s_rs);
            if (x1 > pw) x1 = pw;
            if (x1 <= x0) x1 = x0 + 1 <= pw ? x0 + 1 : pw, x0 = x1 - 1;
            if (bpp == 4) {
                u32 acc[4] = { 0, 0, 0, 0 }, n = 0;
                for (u32 yy = y0; yy < y1; yy++)
                    for (u32 xx = x0; xx < x1; xx++, n++) {
                        const u8* t = src + ((size_t)yy * pw + xx) * 4u;
                        acc[0] += t[0]; acc[1] += t[1]; acc[2] += t[2]; acc[3] += t[3];
                    }
                for (u32 c = 0; c < 4; c++) dst[x * 4u + c] = (u8)((acc[c] + n / 2u) / n);
            } else {
                const u32 cx = (x0 + x1) / 2u, cy = (y0 + y1) / 2u;
                memcpy(dst + (size_t)x * bpp, src + ((size_t)cy * pw + cx) * bpp, bpp);
            }
        }
    }
}

static void vk_eng_readback(void* user, u32 surface, u32 x, u32 y, u32 w, u32 h,
                            void* out, u32 out_pitch)
{
    (void)user;
    vk_clr_resolve(surface);
    vk_eng_obj* o = vk_eng_get(surface, VK_ENG_COLOR);
    if (!o || !out || !out_pitch || !w || !h || x + w > o->lw || y + h > o->lh) return;
    /* Scaled: read the image's own pixels for the rectangle, then reduce. */
    void* const out_guest = out;
    const u32 gx = x, gy = y, gw = w, gh = h, out_pitch_guest = out_pitch;
    u8* big = NULL;
    if (s_rs_on) {
        x = vk_rs(gx); y = vk_rs(gy); w = vk_rs(gx + gw) - x; h = vk_rs(gy + gh) - y;
        if (!w || !h || x + w > o->w || y + h > o->h) return;
        big = (u8*)malloc((size_t)w * h * o->bpp);
        if (!big) return;
        out = big; out_pitch = w * o->bpp;
    }
    const size_t tight = (size_t)w * o->bpp;
    vk_buffer* const st = vk_stage_get(&s_rb_stage, (VkDeviceSize)tight * h, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    if (!st) return;
    if (!vk_begin()) {
        vk_barrier_image(o->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
        VkBufferImageCopy region = {
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .imageOffset = { (int32_t)x, (int32_t)y, 0 }, .imageExtent = { w, h, 1 },
        };
        pvkCmdCopyImageToBuffer(s_vk.cmd, o->im.img, VK_IMAGE_LAYOUT_GENERAL, st->buf, 1, &region);
        VkBufferMemoryBarrier hb = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = st->buf, .offset = 0, .size = VK_WHOLE_SIZE,
        };
        pvkCmdPipelineBarrier(s_vk.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                              0, 0, NULL, 1, &hb, 0, NULL);
        if (!vk_submit_and_wait()) {
            vk_invalidate(st);
            for (u32 row = 0; row < h; row++)
                memcpy((u8*)out + (size_t)row * out_pitch, (const u8*)st->ptr + (size_t)row * tight, tight);
            if (big) vk_rs_reduce(big, w, h, o->bpp, (u8*)out_guest, out_pitch_guest, gw, gh);
        }
    }
    free(big);
}

/* ---- E3: textures ---------------------------------------------------------
 * The engine decodes every level to host rows (rsx_texture_decode) and hands
 * them over one upload each; the crossbar is a property of the view, so it
 * becomes the image view's component mapping. A cube map (faces == 6) is a
 * six-layer cube-compatible image, each face uploaded into its layer, sampled
 * through a CUBE view; the pipelines that sample one use the split set layout
 * (vk_eng_split_layout). */
static u32 vk_eng_texture_create(void* user, rsx_be_format fmt, u32 w, u32 h,
                                 u32 mips, u32 faces, u32 remap, u32 rsx_fmt)
{
    (void)user;
    u32 bpp;
    const VkFormat vf = vk_eng_format(fmt, &bpp);
    int bc = (fmt == RSX_BE_FMT_BC1 || fmt == RSX_BE_FMT_BC2 || fmt == RSX_BE_FMT_BC3);
    /* No textureCompressionBC (Mali and Adreno, every Android GPU): the blocks
     * are decoded on the CPU into an RGBA8 image as they are uploaded. The
     * channels come out in the order a BC format samples them, so the view's
     * crossbar is the same. */
    VkFormat vfu = vf;
    u32 soft_bc = 0;
    if (bc && !s_vk.bc_ok) {
        static int said;
        if (!said) { said = 1; VK_LOG("engine: no textureCompressionBC; DXT textures are decoded on the CPU\n"); }
        soft_bc = fmt == RSX_BE_FMT_BC1 ? 1u : fmt == RSX_BE_FMT_BC2 ? 2u : 3u;
        vfu = VK_FORMAT_R8G8B8A8_UNORM; bpp = 4; bc = 0;
    }
    if (vf == VK_FORMAT_UNDEFINED || !w || !h || w > vk_max_dim() || h > vk_max_dim())
        return 0;
    const int cube = (faces == 6);
    if ((faces != 1 && !cube) || (cube && w != h)) return 0;   /* cube faces are square */
    if (!mips) mips = 1;
    const u32 hd = vk_eng_alloc();
    if (!hd) return 0;
    vk_eng_obj* o = &s_eobj[hd];
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .flags = (cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0) | vk_image_flags(), .imageType = VK_IMAGE_TYPE_2D,
        .format = vfu, .extent = { w, h, 1 }, .mipLevels = mips, .arrayLayers = cube ? 6u : 1u,
        .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED };
    VkMemoryRequirements req;
    u32 type;
    const int pool = vk_ip_enabled();   /* VK_IMG_POOL: an image and memory from the pool */
    vkip_key pk;
    if (pool) vk_ip_key(&pk, &ici, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!pool || !vk_ip_take(__LINE__, &pk, &o->im)) {
    if (pvkCreateImage(s_vk.device, &ici, NULL, &o->im.img) != VK_SUCCESS) goto fail;
    pvkGetImageMemoryRequirements(s_vk.device, o->im.img, &req);
    if (vk_find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &type) &&
        vk_find_memory_type(req.memoryTypeBits, 0, &type)) goto fail;
    VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                 .allocationSize = req.size, .memoryTypeIndex = type };
    if (pvkAllocateMemory(s_vk.device, &mai, NULL, &o->im.mem) != VK_SUCCESS ||
        pvkBindImageMemory(s_vk.device, o->im.img, o->im.mem, 0) != VK_SUCCESS)
        goto fail;
    if (pool) vk_ip_mark(&o->im, &pk, req.size);
    }
    if (vk_eng_make_view(o->im.img, vfu, mips, vk_remap(remap, rsx_fmt), cube, &o->im.view))
        goto fail;
    o->kind = VK_ENG_TEXTURE; o->fmt = vfu; o->soft_bc = soft_bc; o->w = w; o->h = h; o->cube = (u8)cube; o->mips = mips;
    o->bpp = bc ? 0 : bpp; o->block = bc ? bpp : 0;
    /* UNDEFINED -> GENERAL for every level and face before the uploads arrive. */
    {   const int b = vk_eb_image_init(o->im.img);
        if (b == -1) goto fail;
        if (b == -2) {
            if (vk_begin()) goto fail;
            vk_barrier_image(o->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
            if (vk_submit_and_wait()) goto fail;
        }
    }
    return hd;
fail:
    vk_destroy_image(&o->im);
    memset(o, 0, sizeof *o);
    return 0;
}

/* rsx_draw_backend.texture_create_3d / texture_upload_3d: a VK_IMAGE_TYPE_3D
 * image of `depth` slices (the Metal backend's MTLTextureType3D), uploaded a
 * slice at a time. inFAMOUS 2's occlusion volumes read their 8x8x8 cone LUT
 * from one; without it the engine left the unit unbound. Uncompressed formats
 * only (the LUTs are A8R8G8B8); vk_eng_obj.cube = 2 marks the kind. */
static u32 vk_eng_texture_create_3d(void* user, rsx_be_format fmt, u32 w, u32 h,
                                    u32 depth, u32 mips, u32 remap, u32 rsx_fmt)
{
    (void)user;
    u32 bpp;
    const VkFormat vf = vk_eng_format(fmt, &bpp);
    if (vf == VK_FORMAT_UNDEFINED || fmt == RSX_BE_FMT_BC1 || fmt == RSX_BE_FMT_BC2 || fmt == RSX_BE_FMT_BC3 ||
        !w || !h || !depth || w > 2048u || h > 2048u || depth > 2048u)
        return 0;
    if (!mips) mips = 1;
    const u32 hd = vk_eng_alloc();
    if (!hd) return 0;
    vk_eng_obj* o = &s_eobj[hd];
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .flags = vk_image_flags(), .imageType = VK_IMAGE_TYPE_3D,
        .format = vf, .extent = { w, h, depth }, .mipLevels = mips, .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED };
    VkMemoryRequirements req;
    u32 type;
    const int pool = vk_ip_enabled();   /* VK_IMG_POOL, as vk_eng_texture_create */
    vkip_key pk;
    if (pool) vk_ip_key(&pk, &ici, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!pool || !vk_ip_take(__LINE__, &pk, &o->im)) {
    if (pvkCreateImage(s_vk.device, &ici, NULL, &o->im.img) != VK_SUCCESS) goto fail;
    pvkGetImageMemoryRequirements(s_vk.device, o->im.img, &req);
    if (vk_find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &type) &&
        vk_find_memory_type(req.memoryTypeBits, 0, &type)) goto fail;
    VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                 .allocationSize = req.size, .memoryTypeIndex = type };
    if (pvkAllocateMemory(s_vk.device, &mai, NULL, &o->im.mem) != VK_SUCCESS ||
        pvkBindImageMemory(s_vk.device, o->im.img, o->im.mem, 0) != VK_SUCCESS)
        goto fail;
    if (pool) vk_ip_mark(&o->im, &pk, req.size);
    }
    if (vk_eng_make_view(o->im.img, vf, mips, vk_remap(remap, rsx_fmt), 2, &o->im.view))
        goto fail;
    o->kind = VK_ENG_TEXTURE; o->fmt = vf; o->w = w; o->h = h; o->cube = 2; o->mips = mips;
    o->bpp = bpp; o->block = 0; o->depth3d = depth;
    {   const int b = vk_eb_image_init(o->im.img);
        if (b == -1) goto fail;
        if (b == -2) {
            if (vk_begin()) goto fail;
            vk_barrier_image(o->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
            if (vk_submit_and_wait()) goto fail;
        }
    }
    return hd;
fail:
    vk_destroy_image(&o->im);
    memset(o, 0, sizeof *o);
    return 0;
}

static void vk_eng_texture_upload_3d(void* user, u32 texture, u32 z, u32 mip,
                                     u32 w, u32 h, const void* src, u32 row_bytes)
{
    (void)user;
    vk_eng_obj* o = vk_eng_get(texture, VK_ENG_TEXTURE);
    if (!o || o->cube != 2 || !src || !row_bytes || !w || !h || mip >= o->mips) return;
    const u32 dz = o->depth3d >> mip ? o->depth3d >> mip : 1u;
    if (z >= dz) return;
    vk_eng_upload_region_z(o->im.img, 0, mip, 0, 0, z, w, h, (size_t)w * o->bpp, h, src, row_bytes);
}

/* One 4x4 BC1-3 block to RGBA8 texels (little-endian blocks, as a BC VkFormat
 * reads them). `kind` 1 = BC1 (1-bit alpha), 2 = BC2, 3 = BC3. */
static void vk_bc_block(const u8* b, u32 kind, u8 out[16][4])
{
    const u8* cb = kind == 1 ? b : b + 8;
    const u32 c0 = (u32)cb[0] | ((u32)cb[1] << 8), c1 = (u32)cb[2] | ((u32)cb[3] << 8);
    u8 pal[4][4];
    const u32 c[2] = { c0, c1 };
    for (int k = 0; k < 2; k++) {
        pal[k][0] = (u8)(((c[k] >> 11) & 31u) * 255u / 31u);
        pal[k][1] = (u8)(((c[k] >> 5) & 63u) * 255u / 63u);
        pal[k][2] = (u8)((c[k] & 31u) * 255u / 31u);
        pal[k][3] = 255;
    }
    const int four = kind != 1 || c0 > c1;
    for (int ch = 0; ch < 3; ch++) {
        if (four) {
            pal[2][ch] = (u8)((2 * pal[0][ch] + pal[1][ch] + 1) / 3);
            pal[3][ch] = (u8)((pal[0][ch] + 2 * pal[1][ch] + 1) / 3);
        } else {
            pal[2][ch] = (u8)((pal[0][ch] + pal[1][ch] + 1) / 2);
            pal[3][ch] = 0;
        }
    }
    pal[2][3] = 255;
    pal[3][3] = four ? 255 : 0;
    const u32 idx = (u32)cb[4] | ((u32)cb[5] << 8) | ((u32)cb[6] << 16) | ((u32)cb[7] << 24);
    for (int i = 0; i < 16; i++) memcpy(out[i], pal[(idx >> (2 * i)) & 3u], 4);
    if (kind == 2) {
        for (int i = 0; i < 16; i++) out[i][3] = (u8)(((b[i / 2] >> ((i & 1) * 4)) & 15u) * 17u);
    } else if (kind == 3) {
        u8 a[8];
        a[0] = b[0]; a[1] = b[1];
        if (a[0] > a[1]) for (int k = 1; k < 7; k++) a[k + 1] = (u8)(((7 - k) * a[0] + k * a[1] + 3) / 7);
        else { for (int k = 1; k < 5; k++) a[k + 1] = (u8)(((5 - k) * a[0] + k * a[1] + 2) / 5);
               a[6] = 0; a[7] = 255; }
        u64 bits = 0;
        for (int k = 0; k < 6; k++) bits |= (u64)b[2 + k] << (8 * k);
        for (int i = 0; i < 16; i++) out[i][3] = a[(bits >> (3 * i)) & 7u];
    }
}

static void vk_eng_texture_upload(void* user, u32 texture, u32 face, u32 mip, u32 w, u32 h,
                                  const void* src, u32 row_bytes, u32 rows)
{
    (void)user;
    vk_eng_obj* o = vk_eng_get(texture, VK_ENG_TEXTURE);
    if (!o || !src || !row_bytes || !rows || o->cube == 2 || face >= (o->cube ? 6u : 1u) || mip >= o->mips) return;
    if (o->soft_bc) {
        /* `rows` counts block rows; decode them into texel rows. */
        static u8* buf;
        static size_t cap;
        const size_t need = (size_t)w * h * 4u;
        if (!w || !h) return;
        if (need > cap) {
            u8* nb = (u8*)realloc(buf, need);
            if (!nb) return;
            buf = nb; cap = need;
        }
        const u32 bb = o->soft_bc == 1 ? 8u : 16u;
        for (u32 by = 0; by < rows && by * 4u < h; by++)
            for (u32 bx = 0; bx * 4u < w; bx++) {
                const u8* b = (const u8*)src + (size_t)by * row_bytes + (size_t)bx * bb;
                u8 t[16][4];
                vk_bc_block(b, o->soft_bc, t);
                for (u32 i = 0; i < 16; i++) {
                    const u32 x = bx * 4u + (i & 3u), y = by * 4u + (i >> 2);
                    if (x < w && y < h) memcpy(buf + ((size_t)y * w + x) * 4u, t[i], 4);
                }
            }
        vk_eng_upload_rows(o->im.img, face, mip, w, h, (size_t)w * 4u, h, buf, w * 4u);
        return;
    }
    /* A BC row is a row of 4x4 blocks; the engine's `rows` already counts them. */
    const size_t tight = o->block ? (size_t)((w + 3u) / 4u) * o->block : (size_t)w * o->bpp;
    vk_eng_upload_rows(o->im.img, face, mip, w, h, tight, rows, src, row_bytes);
}

/* A colour target sampled with a unit's crossbar: an extra view of the same
 * image, cached by (surface, crossbar, format) and released with the target. */
static u32 vk_eng_surface_view(void* user, u32 surface, u32 remap, u32 rsx_format)
{
    (void)user;
    vk_clr_resolve(surface);
    vk_eng_obj* t = vk_eng_get(surface, VK_ENG_COLOR);
    if (!t) return 0;
    for (u32 i = t->view_head; i; i = s_eobj[i].view_next)
        if (s_eobj[i].kind == VK_ENG_VIEW && s_eobj[i].surface == surface &&
            s_eobj[i].remap == remap && s_eobj[i].rsx_fmt == rsx_format)
            return i;
    const u32 hd = vk_eng_alloc();
    if (!hd) return 0;
    vk_eng_obj* o = &s_eobj[hd];
    if (vk_eng_make_view(t->im.img, t->fmt, 1, vk_remap(remap, rsx_format), 0, &o->im.view)) {
        memset(o, 0, sizeof *o); return 0;
    }
    o->kind = VK_ENG_VIEW; o->fmt = t->fmt; o->w = t->w; o->h = t->h; o->lw = t->lw; o->lh = t->lh;
    o->surface = surface; o->remap = remap; o->rsx_fmt = rsx_format;
    o->view_next = t->view_head;
    t->view_head = hd;
    return hd;
}
/* ---- colour feedback snapshots ---------------------------------------------
 * A draw that samples a colour target it is also writing (in-place deferred
 * lighting: read the albedo, write the lit colour over it) gets a copy of
 * that target taken just before it. The engine asks for one per such draw
 * (rsx_draw_backend.color_snapshot) and releases the previous one; without
 * this hook it falls back to the guest-memory bytes at the target's address,
 * which hold whatever was last stored there -- for Twisted Metal the previous
 * frame's UI, lit and composited into the next frame.
 *
 * Every operation here is one synchronous submission, so the copy is already
 * in command order: after the draws before it, before the draw that samples
 * it. The copy is a COLOR object marked `snapshot` so the engine can take a
 * crossbar view of it (vk_eng_surface_view); it is never an attachment.
 * Released copies keep their images in a small pool, since a lit frame asks
 * for one per light. */
#define VK_SNAP_POOL 8
static struct { vk_image im; VkFormat fmt; u32 w, h; } s_snap_pool[VK_SNAP_POOL];
static u32 s_snap_pool_n;
static vk_buffer s_snap_st;         /* depth snapshot bounce buffer (vk_eng_depth_snapshot) */

static void vk_eng_snapshot_recycle(vk_eng_obj* o)
{
    if (s_snap_pool_n < VK_SNAP_POOL && o->im.img) {
        s_snap_pool[s_snap_pool_n].im = o->im;
        s_snap_pool[s_snap_pool_n].fmt = o->fmt;
        s_snap_pool[s_snap_pool_n].w = o->w;
        s_snap_pool[s_snap_pool_n].h = o->h;
        s_snap_pool_n++;
    } else {
        vk_destroy_image(&o->im);
    }
}

static void vk_eng_snapshot_pool_drain(void)
{
    for (u32 i = 0; i < s_snap_pool_n; i++) vk_destroy_image(&s_snap_pool[i].im);
    s_snap_pool_n = 0;
    vk_destroy_buffer(&s_snap_st);
}

static u32 vk_eng_color_snapshot(void* user, u32 surface)
{
    (void)user;
    s_pp_csnaps++;
    vk_clr_resolve(surface);
    vk_eng_obj* const t = (vk_eng_obj*)vk_eng_get(surface, VK_ENG_COLOR);
    if (!t || t->snapshot) return 0;
    /* One copy per target, refreshed on every call (as Metal's
     * eng_color_snapshot): the engine never releases the handles it gets,
     * so a new object per call leaked one target-sized image per feedback
     * draw -- 6 GB in 40 s of inFAMOUS 2 on Android. Overwriting it is
     * ordered like the pooled reuse below: after every earlier draw that
     * samples it (batched: the full barrier; unbatched: submit and wait). */
    u32 hd = 0;
    int reused = 0;
    if (t->csnap) {
        const vk_eng_obj* k = vk_eng_get(t->csnap, VK_ENG_COLOR);
        if (k && k->snapshot && k->fmt == t->fmt && k->w == t->w && k->h == t->h) { hd = t->csnap; reused = 1; }
        else { if (k && k->snapshot) vk_eng_release(user, t->csnap); t->csnap = 0; }
    }
    if (!hd) hd = vk_eng_alloc();
    if (!hd) return 0;
    vk_eng_obj* o = &s_eobj[hd];
    for (u32 i = 0; !reused && i < s_snap_pool_n; i++)
        if (s_snap_pool[i].fmt == t->fmt && s_snap_pool[i].w == t->w && s_snap_pool[i].h == t->h) {
            o->im = s_snap_pool[i].im;
            s_snap_pool[i] = s_snap_pool[--s_snap_pool_n];
            reused = 1;
            break;
        }
    if (!reused && vk_create_image_pooled(__LINE__, &o->im, t->fmt, t->w, t->h,
                                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                   VK_IMAGE_ASPECT_COLOR_BIT)) {
        vk_destroy_image(&o->im);
        memset(o, 0, sizeof *o);
        return 0;
    }
    o->kind = VK_ENG_COLOR; o->snapshot = 1;
    o->fmt = t->fmt; o->bpp = t->bpp; o->w = t->w; o->h = t->h; o->lw = t->lw; o->lh = t->lh;
    t->csnap = hd;
    /* With draw batching the copy joins the open batch, as the depth snapshot's
     * does: the draws that sample the snapshot come after it in the same
     * command buffer, behind the barrier below and the full barrier every
     * batched draw starts with. A pooled image an earlier draw of this batch
     * still samples is overwritten only after that draw (the full barrier
     * orders the read before the copy). Unbatched: submit and wait, as before. */
    const int batch = vk_eb_active();
    if (!(batch && s_eb_pending) && vk_begin()) { t->csnap = 0; vk_eng_release(user, hd); return 0; }
    if (batch) vk_cmd_after_everything(s_vk.cmd);
    vk_barrier_image(o->im.img, VK_IMAGE_ASPECT_COLOR_BIT,
                     reused ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED);
    vk_barrier_image(t->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
    VkImageCopy c = {
        .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .extent = { t->w, t->h, 1 },
    };
    pvkCmdCopyImage(s_vk.cmd, t->im.img, VK_IMAGE_LAYOUT_GENERAL,
                    o->im.img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
    /* The copy, made visible to whatever samples it next. */
    vk_barrier_image(o->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
    if (batch) {
        if (++s_eb_pending >= vk_eb_max()) vk_eng_flush_cap();
    } else if (vk_submit_and_wait()) { t->csnap = 0; vk_eng_release(user, hd); return 0; }
    return hd;
}

/* rsx_draw_backend.color_snapshot_rect: the top-left w x h (guest pixels) of
 * a colour target as a texture of its own, copied in command order like
 * color_snapshot. Resistance samples its 320x192 and 80x48 bloom/blur
 * targets as 320x180 and 80x45 textures (Metal logs it); bound whole on
 * Vulkan, the texel grid of 192 rows was stretched over 180 and the glow
 * drifted, or the unit was rejected and read stale guest memory. */
static u32 vk_eng_color_snapshot_rect(void* user, u32 surface, u32 w, u32 h)
{
    (void)user;
    vk_clr_resolve(surface);
    const vk_eng_obj* t = vk_eng_get(surface, VK_ENG_COLOR);
    if (!t || t->snapshot || !w || !h) return 0;
    const u32 lw = t->lw ? t->lw : t->w, lh = t->lh ? t->lh : t->h;
    if (w > lw || h > lh) return 0;
    const u32 cw = (u32)(((u64)w * t->w + lw - 1) / lw), ch = (u32)(((u64)h * t->h + lh - 1) / lh);
    const u32 hw = cw > t->w ? t->w : cw, hh = ch > t->h ? t->h : ch;
    const u32 hd = vk_eng_alloc();
    if (!hd) return 0;
    vk_eng_obj* o = &s_eobj[hd];
    int reused = 0;
    for (u32 i = 0; i < s_snap_pool_n; i++)
        if (s_snap_pool[i].fmt == t->fmt && s_snap_pool[i].w == hw && s_snap_pool[i].h == hh) {
            o->im = s_snap_pool[i].im;
            s_snap_pool[i] = s_snap_pool[--s_snap_pool_n];
            reused = 1;
            break;
        }
    if (!reused && vk_create_image_pooled(__LINE__, &o->im, t->fmt, hw, hh,
                                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                   VK_IMAGE_ASPECT_COLOR_BIT)) {
        vk_destroy_image(&o->im);
        memset(o, 0, sizeof *o);
        return 0;
    }
    o->kind = VK_ENG_COLOR; o->snapshot = 1;
    o->fmt = t->fmt; o->bpp = t->bpp; o->w = hw; o->h = hh; o->lw = w; o->lh = h;
    const int batch = vk_eb_active();
    if (!(batch && s_eb_pending) && vk_begin()) { vk_eng_release(user, hd); return 0; }
    if (batch) vk_cmd_after_everything(s_vk.cmd);
    vk_barrier_image(o->im.img, VK_IMAGE_ASPECT_COLOR_BIT,
                     reused ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED);
    vk_barrier_image(t->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
    VkImageCopy c = {
        .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .extent = { hw, hh, 1 },
    };
    pvkCmdCopyImage(s_vk.cmd, t->im.img, VK_IMAGE_LAYOUT_GENERAL,
                    o->im.img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
    vk_barrier_image(o->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
    if (batch) {
        if (++s_eb_pending >= vk_eb_max()) vk_eng_flush_cap();
    } else if (vk_submit_and_wait()) { vk_eng_release(user, hd); return 0; }
    return hd;
}

/* ---- E4: depth snapshots --------------------------------------------------
 * A depth target read as a texture, which the engine asks for only after a
 * depth-writing draw. Metal resolves it with a fullscreen pass into R32Float;
 * Vulkan can do it with two copies on the GPU, since a D32_SFLOAT depth
 * aspect copies out as 32-bit floats: depth -> buffer -> an R32_SFLOAT
 * texture. Other depth formats would need a conversion pass: they report 0.
 *
 * Each depth target keeps ONE snapshot texture (its handle in `surface`),
 * refilled on every request, so nothing accumulates however often the engine
 * invalidates and asks again; it goes when the depth target goes. */
static u32 vk_eng_depth_snapshot(void* user, u32 depth, u32 w, u32 h)
{
    s_pp_dsnaps++;
    vk_clr_resolve(depth);
    vk_eng_obj* z = vk_eng_get(depth, VK_ENG_DEPTH);
    if (!z) return 0;
    if (s_vk.depth_format != VK_FORMAT_D32_SFLOAT &&
        s_vk.depth_format != VK_FORMAT_D32_SFLOAT_S8_UINT) {
        static int warned_fmt;
        if (!warned_fmt) { VK_LOG("engine: depth snapshots need D32_SFLOAT, this device uses %d\n",
                                  (int)s_vk.depth_format); warned_fmt = 1; }
        return 0;
    }
    w = vk_rs(w); h = vk_rs(h);            /* the engine asks in guest pixels */
    if (w > z->w) w = z->w;
    if (h > z->h) h = z->h;
    if (!w || !h) return 0;

    u32 snap = z->surface;
    vk_eng_obj* t = vk_eng_get(snap, VK_ENG_TEXTURE);
    if (!t || t->w != w || t->h != h) {
        if (t) vk_eng_release(user, snap);
        z->surface = 0;
        snap = vk_eng_alloc();
        if (!snap) return 0;
        t = &s_eobj[snap];
        if (vk_create_image_pooled(__LINE__, &t->im, VK_FORMAT_R32_SFLOAT, w, h,
                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            VK_IMAGE_ASPECT_COLOR_BIT)) {
            vk_destroy_image(&t->im); memset(t, 0, sizeof *t); return 0;
        }
        t->kind = VK_ENG_TEXTURE; t->fmt = VK_FORMAT_R32_SFLOAT; t->bpp = 4; t->w = w; t->h = h;
        z = vk_eng_get(depth, VK_ENG_DEPTH);          /* same slot; reload for clarity */
        z->surface = snap;
        const int ib = vk_eb_active() && vk_init_batch_on();
        if (!(ib && s_eb_pending) && vk_begin()) return 0;
        if (ib) vk_cmd_after_everything(s_vk.cmd);
        vk_barrier_image(t->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
        if (ib) { if (++s_eb_pending >= vk_eb_max()) vk_eng_flush_cap(); }
        else if (vk_submit_and_wait()) return 0;
    }

    /* The bounce buffer stays (device-local when the device has it, grown as
     * needed): a fresh host buffer per snapshot cost ~4.8 ms each, 375 times
     * in 20 s of God of War: Ascension's first level. With draw batching the
     * copies join the open batch instead of a submission of their own; the
     * draws that sample the snapshot come after them in the same buffer, and
     * each batched draw starts with a full memory barrier. */
    const VkDeviceSize need = (VkDeviceSize)w * h * 4u;
    if (s_snap_st.size < need) {
        vk_destroy_buffer(&s_snap_st);                   /* flushes a pending batch first */
        if (vk_create_device_buffer(&s_snap_st, need,
                                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT)) {
            vk_destroy_buffer(&s_snap_st); return 0;
        }
    }
    vk_buffer st = s_snap_st;
    const int batch = vk_eb_active();
    int rc = (batch && s_eb_pending) ? 0 : vk_begin();
    if (!rc && batch) vk_cmd_after_everything(s_vk.cmd);
    if (!rc) {
        vk_barrier_image(z->im.img, s_vk.depth_aspect, VK_IMAGE_LAYOUT_GENERAL);
        vk_barrier_image(t->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
        VkBufferImageCopy out = { .imageSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1 },
                                  .imageExtent = { w, h, 1 } };
        pvkCmdCopyImageToBuffer(s_vk.cmd, z->im.img, VK_IMAGE_LAYOUT_GENERAL, st.buf, 1, &out);
        VkBufferMemoryBarrier bb = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = st.buf, .offset = 0, .size = VK_WHOLE_SIZE };
        pvkCmdPipelineBarrier(s_vk.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                              0, 0, NULL, 1, &bb, 0, NULL);
        VkBufferImageCopy in = { .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                                 .imageExtent = { w, h, 1 } };
        pvkCmdCopyBufferToImage(s_vk.cmd, st.buf, t->im.img, VK_IMAGE_LAYOUT_GENERAL, 1, &in);
        if (batch) {
            vk_barrier_image(t->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
            if (++s_eb_pending >= vk_eb_max()) vk_eng_flush_cap();
        } else
            rc = vk_submit_and_wait();
    }
    return rc ? 0 : snap;
}
/* The depth aspect of a D32_SFLOAT target copies out as 32-bit floats, which
 * is what the engine asks for; other depth formats report failure. */
static int vk_eng_depth_readback(void* user, u32 depth, u32 x, u32 y, u32 w, u32 h,
                                 float* out, u32 out_pitch)
{
    (void)user;
    vk_clr_resolve(depth);
    vk_eng_obj* z = vk_eng_get(depth, VK_ENG_DEPTH);
    if (!z || !out || !w || !h || x + w > z->lw || y + h > z->lh ||
        out_pitch < w * 4u || (s_vk.depth_format != VK_FORMAT_D32_SFLOAT &&
                                  s_vk.depth_format != VK_FORMAT_D32_SFLOAT_S8_UINT))
        return -1;
    if (s_rs_on) {   /* the image's pixels for the rectangle, then the centre of each guest pixel */
        const u32 px = vk_rs(x), py = vk_rs(y), pw = vk_rs(x + w) - px, ph = vk_rs(y + h) - py;
        if (!pw || !ph || px + pw > z->w || py + ph > z->h) return -1;
        float* big = (float*)malloc((size_t)pw * ph * 4u);
        if (!big) return -1;
        s_rs_on = 0;                        /* the same read at the image's own size */
        const u32 slw = z->lw, slh = z->lh;
        z->lw = z->w; z->lh = z->h;
        const int rc = vk_eng_depth_readback(user, depth, px, py, pw, ph, big, pw * 4u);
        z->lw = slw; z->lh = slh;
        s_rs_on = 1;
        if (!rc)
            for (u32 r = 0; r < h; r++) {
                u32 sy = (u32)(((float)r + 0.5f) * s_rs); if (sy >= ph) sy = ph - 1;
                float* dst = (float*)((u8*)out + (size_t)r * out_pitch);
                for (u32 c = 0; c < w; c++) {
                    u32 sx = (u32)(((float)c + 0.5f) * s_rs); if (sx >= pw) sx = pw - 1;
                    dst[c] = big[(size_t)sy * pw + sx];
                }
            }
        free(big);
        return rc;
    }
    vk_buffer* const st = vk_stage_get(&s_rb_stage, (VkDeviceSize)w * h * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    if (!st) return -1;
    int rc = vk_begin();
    if (!rc) {
        vk_barrier_image(z->im.img, s_vk.depth_aspect, VK_IMAGE_LAYOUT_GENERAL);
        VkBufferImageCopy region = {
            .imageSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1 },
            .imageOffset = { (int32_t)x, (int32_t)y, 0 }, .imageExtent = { w, h, 1 },
        };
        pvkCmdCopyImageToBuffer(s_vk.cmd, z->im.img, VK_IMAGE_LAYOUT_GENERAL, st->buf, 1, &region);
        VkBufferMemoryBarrier hb = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = st->buf, .offset = 0, .size = VK_WHOLE_SIZE,
        };
        pvkCmdPipelineBarrier(s_vk.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                              0, 0, NULL, 1, &hb, 0, NULL);
        rc = vk_submit_and_wait();
        if (!rc) {
            vk_invalidate(st);
            for (u32 row = 0; row < h; row++)
                memcpy((u8*)out + (size_t)row * out_pitch,
                       (const u8*)st->ptr + (size_t)row * w * 4u, (size_t)w * 4u);
        }
    }
    return rc ? -1 : 0;
}
/* ---- E2: pipelines and draws ---------------------------------------------
 * A pipeline handle carries the two translated modules and the render state
 * the engine keyed it on. Topology is not part of that key (Metal sets it on
 * the encoder), but Vulkan 1.0 bakes it into the pipeline, so each handle
 * builds its VkPipeline per topology on first use.
 *
 * Bindings are the translator's contract (rsx_shader_spirv.h), and the set
 * layout, pipeline layout, descriptor set and constant UBO are the ones the
 * vtable guest path already creates. Vertex inputs are the engine's compact
 * layout: slot n is a float4 at n*16, at location n, as Metal reads it.
 * Known gaps, stated rather than guessed: vertex-texture units (their
 * samplers s0..s3 would alias the pixel samplers' binding), colour targets
 * other than RGBA8 and RGBA16F, depth-only passes, and stencil (the depth format
 * has no stencil aspect yet, so the test is inert). */
/* As many as the engine keeps (ENG_MAX_PIPELINES in rsx_draw_engine.c). God of
 * War: Ascension selects ~740 distinct fragment programs in its first level on
 * top of the menu's; with 512 slots every later pipeline failed silently and the
 * level drew nothing but its clears. */
#define VK_ENG_MAX_PIPE   8192
#define VK_ENG_TOPOLOGIES 5
#define VK_ENG_FB_CACHE   64

typedef struct vk_eng_pipe {
    int                 used;
    int                 sync_only;       /* 1: internal copy/pp/fbf pipeline — compile synchronously */
    VkShaderModule      vs, fs;
    rsx_be_render_state rs;
    u32                 nslots, stride, rt_count;
    VkFormat            rt_fmt;          /* picks the render pass it is built against */
    u32                 cube_mask;       /* TextureCube and Texture3D units: the split set layout */
    u32                 vol_mask;        /* the Texture3D ones among them */
    u32                 fbf_mask;        /* colour attachments the pixel program reads (vk_fbf_mode) */
    VkPipeline          variant[VK_ENG_TOPOLOGIES];
    VkPipeline          variant_clamp[VK_ENG_TOPOLOGIES];  /* depthClampEnable (set_depth_clamp) */
    u8                  variant_state[VK_ENG_TOPOLOGIES];       /* 0=empty, 1=pending, 2=ready, 3=failed */
    u8                  variant_clamp_state[VK_ENG_TOPOLOGIES];
    unsigned long long  vs_key, fs_key;  /* the SPIR-V cache file names (vk_eng_hlsl_key) */
} vk_eng_pipe;

static vk_eng_pipe s_epipe[VK_ENG_MAX_PIPE];

/* FNV-1a 64 over the stage digit and the HLSL text: the name
 * rsx_shader_spirv.cpp gives the program's file in PS3RECOMP_SPIRV_CACHE. */
static unsigned long long vk_eng_hlsl_key(const char* hlsl, int stage)
{
    unsigned long long h = 0xcbf29ce484222325ull;
    h ^= (unsigned char)('0' + stage); h *= 0x100000001b3ull;
    for (const unsigned char* c = (const unsigned char*)hlsl; *c; c++) { h ^= *c; h *= 0x100000001b3ull; }
    return h;
}

/* PS3RECOMP_VK_PIPE_GUARD=<existing directory>: some drivers (Adreno's
 * libllvm-qgl) crash inside vkCreateGraphicsPipelines on a program they
 * cannot compile, and no error comes back. Before each pipeline is created,
 * its two program keys go to <dir>/pending; the file is removed when the
 * call returns. If a run finds pending at its first pipeline, the previous
 * run died in that call: the pair is added to <dir>/skip.txt and logged, and
 * from then on that pair is never created (its draws drop, logged once).
 * Unset: no file is touched. */
#define VK_PIPE_SKIP_MAX 256
static struct {
    int  init;
    char dir[512];
    char pending[600];
    unsigned long long skip[VK_PIPE_SKIP_MAX][2];
    u32  nskip;
} s_pg;

static void vk_pipe_guard_init(void)
{
    if (s_pg.init) return;
    s_pg.init = 1;
    const char* e = getenv("PS3RECOMP_VK_PIPE_GUARD");
    if (!e || !*e || strlen(e) >= sizeof s_pg.dir - 16) return;
    snprintf(s_pg.dir, sizeof s_pg.dir, "%s", e);
    snprintf(s_pg.pending, sizeof s_pg.pending, "%s/pending", s_pg.dir);
    char skip_path[600];
    snprintf(skip_path, sizeof skip_path, "%s/skip.txt", s_pg.dir);
    for (int wi = -1; wi < 4; wi++) {
        char ppath[620];
        if (wi < 0) snprintf(ppath, sizeof ppath, "%s", s_pg.pending);
        else snprintf(ppath, sizeof ppath, "%s.%d", s_pg.pending, wi);
        FILE* f = fopen(ppath, "r");
        if (!f) continue;
        unsigned long long v = 0, p = 0;
        char rest[400] = "";
        if (fscanf(f, "%llx %llx", &v, &p) == 2) {
            if (!fgets(rest, sizeof rest, f)) rest[0] = 0;
            rest[strcspn(rest, "\n")] = 0;
            VK_LOG("pipe guard: state of that pipeline:%s\n", rest);
            FILE* o = fopen(skip_path, "a");
            if (o) { fprintf(o, "%016llx %016llx\n", v, p); fclose(o); }
            VK_LOG("pipe guard: the previous run died creating vs=%016llx fs=%016llx; skipping that pair\n",
                   v, p);
        }
        fclose(f);
        remove(ppath);
    }
    FILE* f = fopen(skip_path, "r");
    if (f) {
        unsigned long long v, p;
        while (s_pg.nskip < VK_PIPE_SKIP_MAX && fscanf(f, "%llx %llx", &v, &p) == 2) {
            s_pg.skip[s_pg.nskip][0] = v; s_pg.skip[s_pg.nskip][1] = p; s_pg.nskip++;
        }
        fclose(f);
    }
    VK_LOG("pipe guard on (%s), %u pair(s) skipped\n", s_pg.dir, (unsigned)s_pg.nskip);
}

static int vk_pipe_guard_skipped(unsigned long long vs, unsigned long long fs)
{
    for (u32 i = 0; i < s_pg.nskip; i++)
        if (s_pg.skip[i][0] == vs && s_pg.skip[i][1] == fs) return 1;
    return 0;
}

static struct {
    /* [kind][fmt][n][clear_mask]; kind 1: the colour attachments are input
     * attachments too (framebuffer fetch, vk_fbf_mode). */
    VkRenderPass rp[2][VK_ENG_RT_FORMATS][RSX_BE_MAX_COLOR_TARGETS + 1][64];
    /* key: the colour handles, the depth key, the render pass kind. fset: a
     * kind-1 framebuffer's input attachment set (vk_fbf_set), or NULL. */
    struct { u32 key[RSX_BE_MAX_COLOR_TARGETS + 2]; VkFramebuffer fb; VkDescriptorSet fset; } fb[VK_ENG_FB_CACHE];
    /* Framebuffer fetch: which (format, target count) classes draw all their
     * passes as kind 1 (VK_FBFETCH=1); the input attachments' set layout
     * (binding k = colour attachment k), the pool its sets come from, and the
     * pipeline layouts that end in it, by [VK_SET_SPLIT][cube layout]. */
    u8                    fbf_class[VK_ENG_RT_FORMATS][RSX_BE_MAX_COLOR_TARGETS + 1];
    VkDescriptorSetLayout fbf_layout;
    VkDescriptorPool      fbf_pool;
    u32                   fbf_sets;
    VkPipelineLayout      fbf_pl[2][2];
    u32          fb_count;
    vk_image     scratch_depth;                          /* when no zeta is bound */
    u32          scratch_w, scratch_h;
    u32          pipeline;
    u32          vs_bytes, ps_bytes;
    int          vs_dirty, ps_dirty;
    /* bind_vs_constants_range: only rows [vs_first, vs_first + vs_count) and
     * the vs_tail bytes at row 512 are current in ucpu (and copied on). */
    int          vs_ranged;
    u32          vs_first, vs_count, vs_tail;
    u8*          ucpu;                /* the constants, in the shared UBO's layout */
    u32          tex[RSX_BE_MAX_TEXTURES];
    rsx_be_sampler_desc samp[RSX_BE_MAX_TEXTURES];
    u32          tex_mask;
    float        vp[4];
    u32          sc[4];
    int          have_vp, have_sc;
    u32          stencil_ref;
    float        depth_bounds[2];     /* min, max for the next draw */
    float        depth_bias[2];       /* constant, slope for the next draw */
    float        blend_color[4];      /* r, g, b, a blend constant for the next draw */
    vk_buffer    indices;
    u32          warned;
    /* The split set layout (vk_eng_split_layout) and its one set, made the
     * first time a pipeline samples a cube map; the 1x1 cube a cube unit
     * with nothing bound samples. */
    VkDescriptorSetLayout split_layout;
    VkDescriptorPool      split_pool;
    VkDescriptorSet       split_set;
    VkPipelineLayout      split_pipe_layout;
    u32                   dummy_cube;
    u32                   dummy_2d;
    u32                   dummy_3d;
    u32 depth_color_pipeline;
} s_e2;

/* Distinct sampler states (filters x wraps x LOD x border). 64 filled up in
 * the first level and every later state got the NEAREST + REPEAT, level-0
 * default: blocky distant textures and post-process quads wrapping. */
#define VK_ENG_SAMP_CACHE 1024
static struct { u64 key; VkSampler s; } s_esamp[VK_ENG_SAMP_CACHE];
static u32 s_esamp_count;

static void vk_eng_drop_framebuffers(void)
{
    s_pp_fb_drops++;
    if (s_eb_pending) vk_eng_flush();
    vk_eb_wait_inflight();
    for (u32 i = 0; i < s_e2.fb_count; i++)
        if (s_e2.fb[i].fb) pvkDestroyFramebuffer(s_vk.device, s_e2.fb[i].fb, NULL);
    s_e2.fb_count = 0;
    vk_dq_drain(1);                 /* the GPU is idle */
}

/* Every cached framebuffer out of the cache, destroyed when the batch that may
 * use it is done (deferred destruction). No flush, no wait. */
static void vk_eng_retire_framebuffers(void)
{
    for (u32 i = 0; i < s_e2.fb_count; i++)
        if (s_e2.fb[i].fb) {
            if (vk_dq_idle()) pvkDestroyFramebuffer(s_vk.device, s_e2.fb[i].fb, NULL);
            else vk_dq_push(s_e2.fb[i].fb, NULL);
        }
    s_e2.fb_count = 0;
}

/* Only the framebuffers that name `handle`, whose slot may be reused for
 * another object (the cache is keyed by handle). */
static void vk_eng_forget_framebuffers(u32 handle)
{
    for (u32 i = 0; i < s_e2.fb_count; ) {
        int hit = 0;
        for (u32 k = 0; k <= RSX_BE_MAX_COLOR_TARGETS; k++)
            if (s_e2.fb[i].key[k] == handle) { hit = 1; break; }
        if (!hit) { i++; continue; }
        if (s_e2.fb[i].fb) {
            if (vk_dq_idle()) pvkDestroyFramebuffer(s_vk.device, s_e2.fb[i].fb, NULL);
            else vk_dq_push(s_e2.fb[i].fb, NULL);
        }
        s_e2.fb[i] = s_e2.fb[--s_e2.fb_count];
    }
}

/* The render pass for `n` colour attachments of format `cf` plus depth.
 * Images stay in GENERAL outside the pass, while the subpass itself uses
 * COLOR_ATTACHMENT_OPTIMAL and DEPTH_STENCIL_ATTACHMENT_OPTIMAL (with explicit
 * external dependencies) so tile-based GPUs (Qualcomm Adreno GMEM/LRZ) run
 * their native attachment path instead of the GENERAL fallback.
 * VK_OPT_LAYOUT=0 restores GENERAL inside the subpass. */
static int vk_is_adreno(void)
{
    static int adreno = -1;
    if (adreno < 0 && s_vk.phys) {
        VkPhysicalDeviceProperties p;
        pvkGetPhysicalDeviceProperties(s_vk.phys, &p);
        adreno = (p.vendorID == 0x5143u);
    }
    return adreno > 0;
}
static int vk_opt_layout_on(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("VK_OPT_LAYOUT"); on = !(e && e[0] == '0'); }
    return on;
}
/* VK_FORCE_SYSMEM (default 1 on Qualcomm Adreno, 0 elsewhere):
 * Adreno 825's GMEM tile-binning path has a hardware/driver bug on wide
 * framebuffers (2560x720) that duplicates depth bins across x >= 1280
 * whenever FlexRender selects GMEM binning instead of direct rendering.
 * Declaring a global (non-BY_REGION) subpass self-dependency and emitting a
 * single in-pass pipeline barrier forces FlexRender onto direct (SYSMEM)
 * rendering for every pass regardless of draw count or camera angle.
 *   0 = off, 1 = all passes, 2 = wide passes (fw > 1280) only. */
static int vk_force_sysmem_mode(void)
{
    static int mode = -1;
    if (mode < 0) {
        const char* e = getenv("VK_FORCE_SYSMEM");
        mode = (e && *e) ? atoi(e) : 0;
    }
    return mode;
}
/* VK_RP_MERGE_WIDE_MAX (default 1 on Qualcomm Adreno, 0 elsewhere):
 * Adreno 825's GMEM tile-binning path corrupts depth bins across x >= 1280
 * on wide framebuffers (Resistance's 2560x720 2x-MSAA target) whenever
 * FlexRender selects GMEM binning for multi-draw passes. Keeping wide
 * targets (fw > 1280) at 1 draw per render pass keeps FlexRender in Direct
 * mode while narrow targets (<= 1280) still merge freely. */
static int vk_rp_merge_wide_max(void)
{
    static int lim = -1;
    if (lim < 0) {
        const char* e = getenv("VK_RP_MERGE_WIDE_MAX");
        if (e && *e) lim = atoi(e);
        else lim = vk_is_adreno() ? 1 : 0;
    }
    return lim;
}
/* VK_RP_CLEAR_OP (default 1 on Qualcomm Adreno, 0 elsewhere):
 * Use VK_ATTACHMENT_LOAD_OP_CLEAR at render-pass begin instead of
 * LOAD_OP_LOAD + vkCmdClearAttachments mid-pass, avoiding Adreno LRZ/GMEM
 * clear desync and saving redundant attachment loads. */
static int vk_rp_clear_op_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("VK_RP_CLEAR_OP");
        if (e && *e) on = atoi(e) != 0;
        else on = vk_is_adreno() ? 1 : 0;
    }
    return on;
}
/* `kind` 1 (framebuffer fetch, vk_fbf_mode): every colour attachment is an
 * input attachment of the subpass as well, index k = colour attachment k, so
 * it stays in GENERAL inside the pass (the one layout Vulkan 1.0 allows an
 * attachment that is both). A pass of one kind is not compatible with the
 * other: pipelines and framebuffers are made per kind. */
static VkRenderPass vk_eng_render_pass_ex(VkFormat cf, u32 n, u32 clear_mask, int kind)
{
    const int fi = vk_eng_rt_index(cf);
    clear_mask &= 63u;
    kind = kind ? 1 : 0;
    if (fi < 0 || n < 1 || n > RSX_BE_MAX_COLOR_TARGETS) return VK_NULL_HANDLE;
    if (s_e2.rp[kind][fi][n][clear_mask]) return s_e2.rp[kind][fi][n][clear_mask];
    const int opt = vk_opt_layout_on();
    const int sysmem = vk_force_sysmem_mode() > 0;
    const VkImageLayout cl = (opt && !kind) ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;
    const VkImageLayout dl = opt ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;
    VkAttachmentDescription att[RSX_BE_MAX_COLOR_TARGETS + 1];
    VkAttachmentReference   cref[RSX_BE_MAX_COLOR_TARGETS];
    VkAttachmentReference   iref[RSX_BE_MAX_COLOR_TARGETS];
    for (u32 i = 0; i <= n; i++) {
        const int is_depth = (i == n);
        const VkAttachmentLoadOp lop = is_depth
            ? ((clear_mask & 16u) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD)
            : (((clear_mask >> i) & 1u) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD);
        const VkAttachmentLoadOp slop = (is_depth && (clear_mask & 32u))
            ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        att[i] = (VkAttachmentDescription){
            .format = (i < n) ? cf : s_vk.depth_format,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = lop, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            /* Stencil lives across draws like depth does (a title writes it in
             * one pass and tests it in the next); ignored for colour and for
             * depth formats without stencil. */
            .stencilLoadOp = slop,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE,
            .initialLayout = VK_IMAGE_LAYOUT_GENERAL, .finalLayout = VK_IMAGE_LAYOUT_GENERAL };
        if (i < n) { cref[i] = (VkAttachmentReference){ i, cl }; iref[i] = cref[i]; }
    }
    VkAttachmentReference dref = { n, dl };
    VkSubpassDescription sub = { .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
                                 .colorAttachmentCount = n, .pColorAttachments = cref,
                                 .pDepthStencilAttachment = &dref };
    if (kind) {
        sub.inputAttachmentCount = n; sub.pInputAttachments = iref;
        if (s_vk.roaa_ok) sub.flags |= (VkSubpassDescriptionFlags)VK_ROAA_SUBPASS_FLAG;
    }
    const VkPipelineStageFlags stg = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                     VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                     VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                                     (kind ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : 0);
    const VkAccessFlags acc = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                              VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                              (kind ? VK_ACCESS_INPUT_ATTACHMENT_READ_BIT : 0);
    VkSubpassDependency deps[4];
    u32 ndep = 0;
    if (opt) {
        deps[ndep++] = (VkSubpassDependency){
            .srcSubpass = VK_SUBPASS_EXTERNAL, .dstSubpass = 0,
            .srcStageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, .dstStageMask = stg,
            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT, .dstAccessMask = acc };
        deps[ndep++] = (VkSubpassDependency){
            .srcSubpass = 0, .dstSubpass = VK_SUBPASS_EXTERNAL,
            .srcStageMask = stg, .dstStageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            .srcAccessMask = acc, .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT };
    }
    if (sysmem) {
        deps[ndep++] = (VkSubpassDependency){
            .srcSubpass = 0, .dstSubpass = 0,
            .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
            .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                             VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
            .dependencyFlags = 0 };
    }
    if (kind && !s_vk.roaa_ok) {
        /* The barrier route: what vk_eng_draw's barrier before a fetching
         * draw refers to. A fragment reads what earlier draws wrote at its
         * own pixel only, hence BY_REGION. */
        deps[ndep++] = (VkSubpassDependency){
            .srcSubpass = 0, .dstSubpass = 0,
            .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT,
            .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT };
    }
    VkRenderPassCreateInfo rci = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
                                   .attachmentCount = n + 1, .pAttachments = att,
                                   .subpassCount = 1, .pSubpasses = &sub,
                                   .dependencyCount = ndep, .pDependencies = ndep ? deps : NULL };
    if (pvkCreateRenderPass(s_vk.device, &rci, NULL, &s_e2.rp[kind][fi][n][clear_mask]) != VK_SUCCESS)
        s_e2.rp[kind][fi][n][clear_mask] = VK_NULL_HANDLE;
    return s_e2.rp[kind][fi][n][clear_mask];
}
static VkRenderPass vk_eng_render_pass(VkFormat cf, u32 n)
{
    return vk_eng_render_pass_ex(cf, n, 0u, 0);
}

/* Tables carried from the Metal backend, itself copied from the D3D12 live
 * draw engine a title has shipped on. */
static VkBlendFactor vk_gcm_blend_factor(u32 f)
{
    switch (f) {
    case 0x0000: return VK_BLEND_FACTOR_ZERO;
    case 0x0001: return VK_BLEND_FACTOR_ONE;
    case 0x0300: return VK_BLEND_FACTOR_SRC_COLOR;
    case 0x0301: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case 0x0302: return VK_BLEND_FACTOR_SRC_ALPHA;
    case 0x0303: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case 0x0304: return VK_BLEND_FACTOR_DST_ALPHA;
    case 0x0305: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case 0x0306: return VK_BLEND_FACTOR_DST_COLOR;
    case 0x0307: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case 0x0308: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
    /* The blend constant (vk_eng_set_blend_color). These four used to fall
     * to ONE: a decal faded by the constant came out as a plain add, and a
     * bloom pass weighted by it went in at full strength. */
#ifdef RSX_BE_HAS_BLEND_COLOR
    case 0x8001: return VK_BLEND_FACTOR_CONSTANT_COLOR;
    case 0x8002: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
    case 0x8003: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
    case 0x8004: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
#endif
    /* Without set_blend_color (this engine has no such op) the constant would
     * stay (0,0,0,0): a CONSTANT-weighted pass vanished and a ONE_MINUS one
     * covered what was under it. Fall to ONE, as the Metal backend does. */
    default:     return VK_BLEND_FACTOR_ONE;
    }
}
static VkBlendOp vk_gcm_blend_op(u32 e)
{
    switch (e) {
    case 0x8007: return VK_BLEND_OP_MIN;
    case 0x8008: return VK_BLEND_OP_MAX;
    case 0x800A: return VK_BLEND_OP_SUBTRACT;
    case 0x800B: return VK_BLEND_OP_REVERSE_SUBTRACT;
    default:     return VK_BLEND_OP_ADD;                  /* FUNC_ADD 0x8006 */
    }
}
static VkCompareOp vk_gcm_compare(u32 f)
{
    return (f >= 0x0200u && f <= 0x0206u) ? (VkCompareOp)(f - 0x0200u) : VK_COMPARE_OP_ALWAYS;
}
static VkStencilOp vk_gcm_stencil_op(u32 op)
{
    switch (op) {
    case 0x0000: return VK_STENCIL_OP_ZERO;
    case 0x1E01: return VK_STENCIL_OP_REPLACE;
    case 0x1E02: return VK_STENCIL_OP_INCREMENT_AND_CLAMP;
    case 0x1E03: return VK_STENCIL_OP_DECREMENT_AND_CLAMP;
    case 0x150A: return VK_STENCIL_OP_INVERT;
    case 0x8507: return VK_STENCIL_OP_INCREMENT_AND_WRAP;
    case 0x8508: return VK_STENCIL_OP_DECREMENT_AND_WRAP;
    default:     return VK_STENCIL_OP_KEEP;               /* GL_KEEP 0x1E00 */
    }
}
static VkStencilOpState vk_gcm_stencil_face(u32 func, u32 fail, u32 zfail, u32 zpass,
                                            u32 cmp_mask, u32 write_mask)
{
    VkStencilOpState s = { .failOp = vk_gcm_stencil_op(fail), .passOp = vk_gcm_stencil_op(zpass),
                           .depthFailOp = vk_gcm_stencil_op(zfail),
                           .compareOp = vk_gcm_compare(func),
                           .compareMask = cmp_mask & 0xFFu, .writeMask = write_mask & 0xFFu,
                           .reference = 0 };                /* dynamic */
    return s;
}

/* ---------------------------------------------------------------------------
 * Descriptor sets by frequency (VK_SET_SPLIT, on unless 0). The engine's
 * pipelines used one set: the two constant blocks (dynamic UBOs) and sixteen
 * textures and samplers. The constants move on every draw, so every draw
 * bound that whole set again with new dynamic offsets, and Adreno's
 * vkCmdBindDescriptorSets copies the full set: ~17% of the RSX thread on the
 * tablet (bind plus the memcpy under it). Now set 0 holds only the two
 * UBOs, one set per uniform buffer made once, and set 1 the textures and
 * samplers, rebound only when the material changes. The engine's SPIR-V is
 * moved to match: every resource bound at RSX_SPIRV_TEXTURE_BINDING or above
 * goes to DescriptorSet 1 (vk_ss_patch_spirv). The decision is taken once,
 * before the first engine pipeline, and never changes.
 * -------------------------------------------------------------------------*/
static struct {
    int on;                                   /* -1 undecided */
    VkDescriptorSetLayout u_lay, t_lay, ts_lay;
    VkPipelineLayout pl, pl_split;
    VkDescriptorPool pool, upool;             /* texture sets; the set 0s (reset with the buffers) */
    VkDescriptorSet tset, tset_split;         /* the unbatched path's texture sets */
    VkBuffer ubuf[4]; VkDescriptorSet uset[4]; u32 n_u;
    unsigned long long patched;
} s_ss = { .on = -1 };

static void vk_ss_ubo_ranges(VkDeviceSize* vs_cap, VkDeviceSize* ps_cap)
{
    *vs_cap = s_g.ps_off;
    *ps_cap = s_g.ubo.size > s_g.ps_off ? (s_g.ubo.size - s_g.ps_off) : 16u;
    if (s_g.max_ubo_range) {
        if (*vs_cap > s_g.max_ubo_range) *vs_cap = s_g.max_ubo_range;
        if (*ps_cap > s_g.max_ubo_range) *ps_cap = s_g.max_ubo_range;
    }
}

static int vk_ss_on(void)
{
    if (s_ss.on >= 0) return s_ss.on;
    const char* e = getenv("VK_SET_SPLIT");
    s_ss.on = 0;
    if (e && e[0] == '0') { VK_LOG("descriptor sets by frequency: off\n"); return 0; }
    if (!s_vk.device || !s_g.set_layout) return 0;
    const VkShaderStageFlags both = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutBinding ub[2] = {
        { RSX_SPIRV_VPCONST_BINDING, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, both, NULL },
        { RSX_SPIRV_PSCONST_BINDING, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, both, NULL },
    };
    VkDescriptorSetLayoutBinding tb[2] = {
        { RSX_SPIRV_TEXTURE_BINDING, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, RSX_MAX_TEXTURES,
          VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        { RSX_SPIRV_SAMPLER_BINDING, VK_DESCRIPTOR_TYPE_SAMPLER, RSX_MAX_TEXTURES,
          VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
    };
    VkDescriptorSetLayoutBinding sb[1 + RSX_MAX_TEXTURES];
    sb[0] = (VkDescriptorSetLayoutBinding){ RSX_SPIRV_SAMPLER_BINDING, VK_DESCRIPTOR_TYPE_SAMPLER,
                                            RSX_MAX_TEXTURES, VK_SHADER_STAGE_FRAGMENT_BIT, NULL };
    for (u32 u = 0; u < RSX_MAX_TEXTURES; u++)
        sb[1 + u] = (VkDescriptorSetLayoutBinding){ RSX_SPIRV_TEXTURE_BINDING + u,
                                                    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1,
                                                    VK_SHADER_STAGE_FRAGMENT_BIT, NULL };
    VkDescriptorSetLayoutCreateInfo lci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    lci.bindingCount = 2; lci.pBindings = ub;
    if (pvkCreateDescriptorSetLayout(s_vk.device, &lci, NULL, &s_ss.u_lay) != VK_SUCCESS) goto fail;
    lci.bindingCount = 2; lci.pBindings = tb;
    if (pvkCreateDescriptorSetLayout(s_vk.device, &lci, NULL, &s_ss.t_lay) != VK_SUCCESS) goto fail;
    lci.bindingCount = 1 + RSX_MAX_TEXTURES; lci.pBindings = sb;
    if (pvkCreateDescriptorSetLayout(s_vk.device, &lci, NULL, &s_ss.ts_lay) != VK_SUCCESS) goto fail;
    {
        VkDescriptorSetLayout two[2] = { s_ss.u_lay, s_ss.t_lay };
        VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                            .setLayoutCount = 2, .pSetLayouts = two };
        if (pvkCreatePipelineLayout(s_vk.device, &plci, NULL, &s_ss.pl) != VK_SUCCESS) goto fail;
        two[1] = s_ss.ts_lay;
        if (pvkCreatePipelineLayout(s_vk.device, &plci, NULL, &s_ss.pl_split) != VK_SUCCESS) goto fail;
    }
    {
        VkDescriptorPoolSize ps[2] = {
            { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2u * RSX_MAX_TEXTURES },
            { VK_DESCRIPTOR_TYPE_SAMPLER, 2u * RSX_MAX_TEXTURES },
        };
        VkDescriptorPoolCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                           .maxSets = 2, .poolSizeCount = 2, .pPoolSizes = ps };
        if (pvkCreateDescriptorPool(s_vk.device, &pci, NULL, &s_ss.pool) != VK_SUCCESS) goto fail;
        VkDescriptorPoolSize ups = { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 2u * 4u };
        VkDescriptorPoolCreateInfo upci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                            .maxSets = 4, .poolSizeCount = 1, .pPoolSizes = &ups };
        if (pvkCreateDescriptorPool(s_vk.device, &upci, NULL, &s_ss.upool) != VK_SUCCESS) goto fail;
        VkDescriptorSetLayout two[2] = { s_ss.t_lay, s_ss.ts_lay };
        VkDescriptorSet sets[2];
        VkDescriptorSetAllocateInfo dai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                            .descriptorPool = s_ss.pool, .descriptorSetCount = 2,
                                            .pSetLayouts = two };
        if (pvkAllocateDescriptorSets(s_vk.device, &dai, sets) != VK_SUCCESS) goto fail;
        s_ss.tset = sets[0]; s_ss.tset_split = sets[1];
    }
    s_ss.on = 1;
    VK_LOG("descriptor sets by frequency: on (constants in set 0, textures in set 1)\n");
    return 1;
fail:
    VK_LOG("descriptor sets by frequency: could not be set up, off\n");
    return 0;     /* the half-made objects stay until shutdown; nothing uses them */
}

/* Set 0 for a uniform buffer: its two dynamic UBO descriptors, written once. */
static VkDescriptorSet vk_ss_uset(VkBuffer ubo)
{
    for (u32 i = 0; i < s_ss.n_u; i++) if (s_ss.ubuf[i] == ubo) return s_ss.uset[i];
    if (s_ss.n_u >= 4u || !ubo) return VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                        .descriptorPool = s_ss.upool, .descriptorSetCount = 1,
                                        .pSetLayouts = &s_ss.u_lay };
    if (pvkAllocateDescriptorSets(s_vk.device, &dai, &set) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkDeviceSize vs_cap, ps_cap;
    vk_ss_ubo_ranges(&vs_cap, &ps_cap);
    VkDescriptorBufferInfo bi[2] = { { ubo, 0, vs_cap }, { ubo, 0, ps_cap } };
    VkWriteDescriptorSet w[2] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
          .dstBinding = RSX_SPIRV_VPCONST_BINDING, .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .pBufferInfo = &bi[0] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
          .dstBinding = RSX_SPIRV_PSCONST_BINDING, .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .pBufferInfo = &bi[1] },
    };
    pvkUpdateDescriptorSets(s_vk.device, 2, w, 0, NULL);
    s_ss.ubuf[s_ss.n_u] = ubo; s_ss.uset[s_ss.n_u] = set; s_ss.n_u++;
    return set;
}

/* Move every resource bound at RSX_SPIRV_TEXTURE_BINDING or above to
 * DescriptorSet 1: rewrite its DescriptorSet decoration, or add one after its
 * Binding when it has none. -1 when the module is not what was expected. */
static int vk_ss_patch_spirv(u32* w, u32* nwords, u32 max_words)
{
    enum { OP_DECORATE = 71, DEC_BINDING = 33, DEC_SET = 34 };
    u32 n = *nwords;
    if (n < 5 || w[0] != 0x07230203u) return -1;
    const u32 bound = w[3];
    if (!bound || bound > (1u << 22)) return -1;
    u8* st = (u8*)calloc(bound, 1);          /* 1: moves; 2: has a set decoration */
    if (!st) return -1;
    for (u32 i = 5; i < n; ) {
        const u32 wc = w[i] >> 16, op = w[i] & 0xFFFFu;
        if (!wc || i + wc > n) { free(st); return -1; }
        if (op == OP_DECORATE && wc >= 4 && w[i + 2] == DEC_BINDING && w[i + 1] < bound &&
            w[i + 3] >= RSX_SPIRV_TEXTURE_BINDING)
            st[w[i + 1]] = 1;
        i += wc;
    }
    for (u32 i = 5; i < n; ) {
        const u32 wc = w[i] >> 16, op = w[i] & 0xFFFFu;
        if (op == OP_DECORATE && wc >= 4 && w[i + 2] == DEC_SET && w[i + 1] < bound && st[w[i + 1]]) {
            w[i + 3] = 1u; st[w[i + 1]] = 2; s_ss.patched++;
        }
        i += wc;
    }
    for (u32 i = 5; i < n; ) {
        const u32 wc = w[i] >> 16, op = w[i] & 0xFFFFu;
        if (op == OP_DECORATE && wc >= 4 && w[i + 2] == DEC_BINDING && w[i + 1] < bound &&
            st[w[i + 1]] == 1) {
            if (n + 4u > max_words) { free(st); return -1; }
            memmove(&w[i + wc + 4], &w[i + wc], (size_t)(n - i - wc) * sizeof *w);
            w[i + wc] = (4u << 16) | OP_DECORATE; w[i + wc + 1] = w[i + 1];
            w[i + wc + 2] = DEC_SET; w[i + wc + 3] = 1u;
            st[w[i + 1]] = 2; n += 4; s_ss.patched++;
        }
        i += wc;
    }
    free(st);
    *nwords = n;
    return 0;
}

static int vk_eng_translate(const char* hlsl, int stage, VkShaderModule* out, u32* fbf_mask)
{
    if (fbf_mask) *fbf_mask = 0;
    u32 words = 0;
    if (rsx_hlsl_to_spirv(hlsl, stage, s_g.spv, VK_SPV_WORDS, &words, s_g.log, sizeof s_g.log) || !words) {
        VK_LOG("engine: %s translation failed: %s\n",
               stage == RSX_SHADER_STAGE_VERTEX ? "vertex" : "fragment", s_g.log);
        return -1;
    }
    if (vk_ss_on() && vk_ss_patch_spirv(s_g.spv, &words, VK_SPV_WORDS)) {
        VK_LOG("engine: %s SPIR-V not as expected, set split failed\n",
               stage == RSX_SHADER_STAGE_VERTEX ? "vertex" : "fragment");
        return -1;
    }
    /* Framebuffer fetch: the program's SubpassInputs go to the set after the
     * constants' and the textures', binding k = colour attachment k
     * (vk_fbf_pipe_layout). A program that has them when this backend cannot
     * serve them does not build; the engine then takes its copies. */
    if (stage == RSX_SHADER_STAGE_FRAGMENT) {
        u32 mask = 0;
        if (rsx_spirv_place_input_attachments(s_g.spv, &words, VK_SPV_WORDS, vk_ss_on() ? 2u : 1u, &mask) ||
            (mask && !vk_fbf_mode())) {
            VK_LOG("engine: fragment program reads its attachments and that cannot be bound here\n");
            return -1;
        }
        if (fbf_mask) *fbf_mask = mask;
    }
    VkShaderModuleCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                    .codeSize = (size_t)words * 4u, .pCode = s_g.spv };
    return pvkCreateShaderModule(s_vk.device, &ci, NULL, out) == VK_SUCCESS ? 0 : -1;
}

/* A pixel program with a cube unit declares all sixteen units one by one
 * (TextureCube or Texture2D rsx_texN : register(tN)) instead of the
 * Texture2D array, and register(tN) is binding RSX_SPIRV_TEXTURE_BINDING + N
 * (rsx_shader_spirv.h): sixteen single bindings, where the shared layout has
 * one binding of sixteen. Those pipelines use this layout, made on first use
 * so a title without cube maps never builds it. */
static VkPipelineLayout vk_eng_split_layout(void)
{
    if (s_e2.split_pipe_layout) return s_e2.split_pipe_layout;
    const VkShaderStageFlags both = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutBinding b[3 + RSX_MAX_TEXTURES];
    b[0] = (VkDescriptorSetLayoutBinding){ RSX_SPIRV_VPCONST_BINDING, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, both, NULL };
    b[1] = (VkDescriptorSetLayoutBinding){ RSX_SPIRV_PSCONST_BINDING, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, both, NULL };
    b[2] = (VkDescriptorSetLayoutBinding){ RSX_SPIRV_SAMPLER_BINDING, VK_DESCRIPTOR_TYPE_SAMPLER,
                                           RSX_MAX_TEXTURES, VK_SHADER_STAGE_FRAGMENT_BIT, NULL };
    for (u32 u = 0; u < RSX_MAX_TEXTURES; u++)
        b[3 + u] = (VkDescriptorSetLayoutBinding){ RSX_SPIRV_TEXTURE_BINDING + u,
                                                   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1,
                                                   VK_SHADER_STAGE_FRAGMENT_BIT, NULL };
    VkDescriptorSetLayoutCreateInfo lci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                            .bindingCount = 3 + RSX_MAX_TEXTURES, .pBindings = b };
    VkDescriptorPoolSize ps[3] = {
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 2 },
        { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, RSX_MAX_TEXTURES },
        { VK_DESCRIPTOR_TYPE_SAMPLER, RSX_MAX_TEXTURES },
    };
    VkDescriptorPoolCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                       .maxSets = 1, .poolSizeCount = 3, .pPoolSizes = ps };
    if (pvkCreateDescriptorSetLayout(s_vk.device, &lci, NULL, &s_e2.split_layout) != VK_SUCCESS ||
        pvkCreateDescriptorPool(s_vk.device, &pci, NULL, &s_e2.split_pool) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                        .descriptorPool = s_e2.split_pool, .descriptorSetCount = 1,
                                        .pSetLayouts = &s_e2.split_layout };
    VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                        .setLayoutCount = 1, .pSetLayouts = &s_e2.split_layout };
    if (pvkAllocateDescriptorSets(s_vk.device, &dai, &s_e2.split_set) != VK_SUCCESS ||
        pvkCreatePipelineLayout(s_vk.device, &plci, NULL, &s_e2.split_pipe_layout) != VK_SUCCESS) {
        s_e2.split_pipe_layout = VK_NULL_HANDLE;
        return VK_NULL_HANDLE;
    }
    return s_e2.split_pipe_layout;
}

/* The layouts an engine pipeline and its texture sets use (VK_SET_SPLIT). */
static VkPipelineLayout vk_eng_pipe_layout(int split)
{
    if (vk_ss_on()) return split ? s_ss.pl_split : s_ss.pl;
    return split ? vk_eng_split_layout() : s_g.pipe_layout;
}
static VkDescriptorSetLayout vk_eng_tex_layout(int split)
{
    if (vk_ss_on()) return split ? s_ss.ts_lay : s_ss.t_lay;
    return split ? s_e2.split_layout : s_g.set_layout;
}

/* ---- framebuffer fetch: layouts, sets, pass classes ------------------------ */
#define VK_FBF_SETS 256u
/* The pipeline layout of a pipeline that reads its attachments: the ordinary
 * one's sets, then the input attachments' (binding k = colour attachment k).
 * Its leading sets are the ordinary layout's own set layouts, so the sets
 * vk_eng_draw binds for them are the same objects. */
static VkPipelineLayout vk_fbf_pipe_layout(int split)
{
    const int ss = vk_ss_on() ? 1 : 0;
    split = split ? 1 : 0;
    if (s_e2.fbf_pl[ss][split]) return s_e2.fbf_pl[ss][split];
    if (!s_e2.fbf_layout) {
        VkDescriptorSetLayoutBinding b[RSX_SPIRV_FBFETCH_MAX];
        for (u32 k = 0; k < RSX_SPIRV_FBFETCH_MAX; k++)
            b[k] = (VkDescriptorSetLayoutBinding){ k, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1,
                                                   VK_SHADER_STAGE_FRAGMENT_BIT, NULL };
        VkDescriptorSetLayoutCreateInfo lci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                                .bindingCount = RSX_SPIRV_FBFETCH_MAX, .pBindings = b };
        if (pvkCreateDescriptorSetLayout(s_vk.device, &lci, NULL, &s_e2.fbf_layout) != VK_SUCCESS) {
            s_e2.fbf_layout = VK_NULL_HANDLE; return VK_NULL_HANDLE;
        }
    }
    if (!ss && split && !vk_eng_split_layout()) return VK_NULL_HANDLE;
    VkDescriptorSetLayout sets[3]; u32 ns = 0;
    if (ss) sets[ns++] = s_ss.u_lay;
    sets[ns++] = vk_eng_tex_layout(split);
    sets[ns++] = s_e2.fbf_layout;
    if (!sets[ns - 2]) return VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                        .setLayoutCount = ns, .pSetLayouts = sets };
    if (pvkCreatePipelineLayout(s_vk.device, &plci, NULL, &s_e2.fbf_pl[ss][split]) != VK_SUCCESS)
        s_e2.fbf_pl[ss][split] = VK_NULL_HANDLE;
    return s_e2.fbf_pl[ss][split];
}

/* The input attachment set of the kind-1 framebuffer in cache slot `fbi`:
 * its colour views, in attachment order. Made once per framebuffer; a set is
 * never rewritten while a recorded batch may name it -- when the pool runs
 * out, everything recorded is submitted and waited for before it is reset.
 * May flush the batch: call before the draw takes its slices. */
static VkDescriptorSet vk_fbf_set(int fbi, const u32* rt, u32 n)
{
    if (fbi < 0 || (u32)fbi >= s_e2.fb_count || !s_e2.fbf_layout) return VK_NULL_HANDLE;
    if (s_e2.fb[fbi].fset) return s_e2.fb[fbi].fset;
    if (!s_e2.fbf_pool) {
        VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, RSX_SPIRV_FBFETCH_MAX * VK_FBF_SETS };
        VkDescriptorPoolCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                           .maxSets = VK_FBF_SETS, .poolSizeCount = 1, .pPoolSizes = &ps };
        if (pvkCreateDescriptorPool(s_vk.device, &pci, NULL, &s_e2.fbf_pool) != VK_SUCCESS) {
            s_e2.fbf_pool = VK_NULL_HANDLE; return VK_NULL_HANDLE;
        }
        s_e2.fbf_sets = 0;
    }
    if (s_e2.fbf_sets >= VK_FBF_SETS) {
        if (s_eb_pending) vk_eng_flush();
        vk_eb_wait_inflight();
        pvkResetDescriptorPool(s_vk.device, s_e2.fbf_pool, 0);
        s_e2.fbf_sets = 0;
        for (u32 i = 0; i < s_e2.fb_count; i++) s_e2.fb[i].fset = VK_NULL_HANDLE;
        vk_ds_forget();
    }
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                        .descriptorPool = s_e2.fbf_pool, .descriptorSetCount = 1,
                                        .pSetLayouts = &s_e2.fbf_layout };
    if (pvkAllocateDescriptorSets(s_vk.device, &dai, &set) != VK_SUCCESS) return VK_NULL_HANDLE;
    s_e2.fbf_sets++;
    VkDescriptorImageInfo ii[RSX_SPIRV_FBFETCH_MAX];
    VkWriteDescriptorSet w[RSX_SPIRV_FBFETCH_MAX];
    if (n > RSX_SPIRV_FBFETCH_MAX) n = RSX_SPIRV_FBFETCH_MAX;
    for (u32 k = 0; k < n; k++) {
        /* The very view the framebuffer attaches (vk_eng_framebuffer_k). */
        ii[k] = (VkDescriptorImageInfo){ VK_NULL_HANDLE, s_eobj[rt[k]].im.view, VK_IMAGE_LAYOUT_GENERAL };
        w[k] = (VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
                                       .dstBinding = k, .descriptorCount = 1,
                                       .descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
                                       .pImageInfo = &ii[k] };
    }
    pvkUpdateDescriptorSets(s_vk.device, n, w, 0, NULL);
    s_e2.fb[fbi].fset = set;
    return set;
}

/* Which kind of render pass (vk_eng_render_pass_ex) a pipeline is built
 * against and drawn in. */
static int vk_fbf_kind(const vk_eng_pipe* P)
{
    if (P->fbf_mask) return 1;
    const int fi = vk_eng_rt_index(P->rt_fmt);
    return fi >= 0 && P->rt_count <= RSX_BE_MAX_COLOR_TARGETS && s_e2.fbf_class[fi][P->rt_count];
}

/* VK_FBFETCH=1: from the first fetching pipeline on, every pass with `n`
 * targets of format `cf` is kind 1, so fetching and ordinary draws into one
 * framebuffer stay in one pass. The class's ordinary pipeline variants were
 * built against the kind-0 pass, which is not compatible: they go, and are
 * built again on their next draw (once, here, at the title's first such
 * pass). Nothing recorded may still name them. */
static void vk_fbf_class_switch(VkFormat cf, u32 n)
{
    const int fi = vk_eng_rt_index(cf);
    if (vk_fbf_mode() != 1 || fi < 0 || n > RSX_BE_MAX_COLOR_TARGETS || s_e2.fbf_class[fi][n]) return;
    if (s_eb_pending) vk_eng_flush();
    vk_eb_wait_inflight();
    u32 dropped = 0;
    for (u32 i = 0; i < VK_ENG_MAX_PIPE; i++) {
        vk_eng_pipe* Q = &s_epipe[i];
        if (!Q->used || Q->fbf_mask || Q->rt_fmt != cf || Q->rt_count != n) continue;
        for (u32 t = 0; t < VK_ENG_TOPOLOGIES; t++) {
            if (Q->variant[t]) { pvkDestroyPipeline(s_vk.device, Q->variant[t], NULL); Q->variant[t] = VK_NULL_HANDLE; dropped++; }
            if (Q->variant_clamp[t]) { pvkDestroyPipeline(s_vk.device, Q->variant_clamp[t], NULL); Q->variant_clamp[t] = VK_NULL_HANDLE; dropped++; }
        }
    }
    s_e2.fbf_class[fi][n] = 1;
    vk_ds_forget();
    VK_LOG("framebuffer fetch: %u-target passes of format %d carry input attachments from here on "
           "(%u pipeline variants to rebuild on their next draw)\n", (unsigned)n, (int)cf, (unsigned)dropped);
}

/* Which units a pixel program declares as TextureCube. */
static u32 vk_eng_cube_units(const char* ps_hlsl)
{
    u32 mask = 0;
    char decl[40];
    for (u32 u = 0; u < RSX_MAX_TEXTURES; u++) {
        snprintf(decl, sizeof decl, "TextureCube rsx_tex%u ", u);
        if (strstr(ps_hlsl, decl)) mask |= 1u << u;
    }
    return mask;
}

/* Which units a pixel program declares as Texture3D (the decompiler pads the
 * type to the width of "TextureCube": "Texture3D   rsx_texN"). */
static u32 vk_eng_vol_units(const char* ps_hlsl)
{
    u32 mask = 0;
    char decl[40];
    for (u32 u = 0; u < RSX_MAX_TEXTURES; u++) {
        snprintf(decl, sizeof decl, "rsx_tex%u : register(t%u)", u, u);
        const char* at = strstr(ps_hlsl, decl);
        if (!at) continue;
        const char* ls = at;
        while (ls > ps_hlsl && ls[-1] != '\n') ls--;
        if (!strncmp(ls, "Texture3D", 9)) mask |= 1u << u;
    }
    return mask;
}

/* The view kind a unit samples: 0 2D, 1 cube, 2 3D (vk_eng_obj.cube). */
static int vk_eng_unit_kind(const vk_eng_pipe* P, u32 u)
{
    if (!((P->cube_mask >> u) & 1u)) return 0;
    return ((P->vol_mask >> u) & 1u) ? 2 : 1;
}

/* A pixel program declares SV_TARGET0..3 whatever the pipeline binds; with
 * fewer colour attachments the extra outputs have no attachment. Vulkan
 * discards those writes, but Adreno's compiler (libllvm-qgl) crashes in
 * vkCreateGraphicsPipelines on some such programs (PES 2013: four outputs,
 * one target). Outputs past rt_count are removed from the text: the struct
 * member, its _out.tN assignment and the sRGB rewrite's _rsx_color_out.tN
 * line, the decompiler's own lines. Returns a
 * malloc'd copy, or NULL when nothing changes. PS3RECOMP_VK_TRIM_OUTPUTS=0
 * keeps every output. */
static char* vk_eng_trim_outputs(const char* ps_hlsl, u32 rt_count)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("PS3RECOMP_VK_TRIM_OUTPUTS"); on = e ? atoi(e) != 0 : 1; }
    if (!on) return NULL;
    char* out = NULL;
    for (u32 t = rt_count; t < RSX_BE_MAX_COLOR_TARGETS; t++) {
        char decl[48], asg[24], srgb[40];
        snprintf(decl, sizeof decl, "float4 t%u : SV_TARGET%u;", (unsigned)t, (unsigned)t);
        snprintf(asg, sizeof asg, "_out.t%u = ", (unsigned)t);
        /* fp_srgb_output's per-target line (inFAMOUS 2's sRGB G-buffer). */
        snprintf(srgb, sizeof srgb, "_rsx_color_out.t%u = ", (unsigned)t);
        const char* pats[3] = { decl, asg, srgb };
        for (int k = 0; k < 3; k++) {
            const char* src = out ? out : ps_hlsl;
            const char* hit = strstr(src, pats[k]);
            if (!hit) continue;
            const char* ls = hit; while (ls > src && ls[-1] != '\n') ls--;
            const char* le = strchr(hit, '\n'); le = le ? le + 1 : hit + strlen(hit);
            const size_t n = strlen(src), head = (size_t)(ls - src), tail = n - (size_t)(le - src);
            char* nb = (char*)malloc(head + tail + 1);
            if (!nb) { free(out); return NULL; }
            memcpy(nb, src, head); memcpy(nb + head, le, tail); nb[head + tail] = 0;
            free(out); out = nb;
        }
    }
    return out;
}

static VkPipeline vk_eng_variant(vk_eng_pipe* P, u32 topo_idx, int clamp);
#ifdef RSX_BE_INFAMOUS_ENGINE
static int s_eng_depth_clamp;     /* set_depth_clamp: the next draw clamps instead of clipping */
#endif
static void vk_eng_pipeline_release(void* user, u32 pipeline);
static u32 vk_eng_pipeline_create(void* user, const char* vs_hlsl, const char* ps_hlsl,
                                  const rsx_be_render_state* rs, const rsx_vertex_layout_plan* layout,
                                  u32 vertex_stride, rsx_be_format rt_fmt, u32 rt_count)
{
    (void)user;
    /* Same gate as Metal: no guest programs, no engine pipelines. */
    if (!s_g.on || !vs_hlsl || !ps_hlsl || !rs || !layout || !vertex_stride) return 0;
    u32 rt_bpp;
    const VkFormat cf = vk_eng_format(rt_fmt, &rt_bpp);
    if (vk_eng_rt_index(cf) < 0) {
        if (!(s_e2.warned & 1u)) { VK_LOG("engine: colour format %d not supported yet\n", (int)rt_fmt); s_e2.warned |= 1u; }
        return 0;
    }
    if (!rt_count) rt_count = 1;
    if (rt_count > RSX_BE_MAX_COLOR_TARGETS) rt_count = RSX_BE_MAX_COLOR_TARGETS;
    u32 slot = VK_ENG_MAX_PIPE;
    for (u32 i = 0; i < VK_ENG_MAX_PIPE; i++) if (!s_epipe[i].used) { slot = i; break; }
    if (slot == VK_ENG_MAX_PIPE) {
        if (!(s_e2.warned & 128u)) {
            VK_LOG("engine: pipeline table full (%u), draws will drop\n", (unsigned)VK_ENG_MAX_PIPE);
            s_e2.warned |= 128u;
        }
        return 0;
    }
    vk_eng_pipe* P = &s_epipe[slot];
    memset(P, 0, sizeof *P);
    char* trimmed = vk_eng_trim_outputs(ps_hlsl, rt_count);
    if (trimmed) ps_hlsl = trimmed;
    u32 fbf_mask = 0;
    if (vk_eng_translate(vs_hlsl, RSX_SHADER_STAGE_VERTEX, &P->vs, NULL)) { free(trimmed); return 0; }
    if (vk_eng_translate(ps_hlsl, RSX_SHADER_STAGE_FRAGMENT, &P->fs, &fbf_mask) ||
        (fbf_mask >> rt_count) != 0) {   /* reads an attachment the pass does not have */
        if (P->fs) pvkDestroyShaderModule(s_vk.device, P->fs, NULL);
        pvkDestroyShaderModule(s_vk.device, P->vs, NULL); memset(P, 0, sizeof *P); free(trimmed); return 0;
    }
    P->rs = *rs;
    P->nslots = layout->count;
    P->stride = vertex_stride;
    P->rt_count = rt_count;
    P->rt_fmt = cf;
    P->vol_mask = vk_eng_vol_units(ps_hlsl);
    P->cube_mask = vk_eng_cube_units(ps_hlsl) | P->vol_mask;
    P->vs_key = vk_eng_hlsl_key(vs_hlsl, RSX_SHADER_STAGE_VERTEX);
    P->fs_key = vk_eng_hlsl_key(ps_hlsl, RSX_SHADER_STAGE_FRAGMENT);
    free(trimmed);
    P->fbf_mask = fbf_mask;
    P->used = 1;
    if (fbf_mask) {
        P->sync_only = 1;
        /* A fetching pipeline is proven here, not at its first draw: one that
         * will not build returns 0 and the engine builds the program again
         * without the fetch and takes its copies, where a failure at draw
         * time could only drop the draw. Triangle lists are what such passes
         * draw (quads arrive expanded). */
        vk_fbf_class_switch(cf, rt_count);
        if (!vk_fbf_pipe_layout(P->cube_mask != 0) || !vk_eng_variant(P, 3u, 0)) {
            VK_LOG("engine: framebuffer fetch pipeline fs=%016llx did not build; the engine copies instead\n",
                   P->fs_key);
            vk_eng_pipeline_release(user, slot + 1u);
            return 0;
        }
        static u32 said;
        if (said++ < 8)
            VK_LOG("framebuffer fetch: pipeline %u reads colour attachments 0x%X of %u (fs=%016llx)\n",
                   (unsigned)(slot + 1u), (unsigned)fbf_mask, (unsigned)rt_count, P->fs_key);
    }
    return slot + 1u;
}

static void vk_eng_pipeline_set_sync(u32 pipeline)
{
    if (pipeline && pipeline <= VK_ENG_MAX_PIPE && s_epipe[pipeline - 1].used)
        s_epipe[pipeline - 1].sync_only = 1;
}

/* ---------------------------------------------------------------------------
 * Async graphics pipeline compilation (PS3RECOMP_VK_ASYNC_PIPE=1).
 * Guest pipeline variants are compiled on background worker threads
 * (PS3RECOMP_VK_ASYNC_THREADS, default 2) while the RSX thread skips the
 * first 1-2 frames of that draw instead of stalling 20-150 ms inside
 * vkCreateGraphicsPipelines (Adreno libllvm-qgl). Internal copy/postprocess
 * and framebuffer-fetch pipelines set sync_only=1 and always compile inline.
 * -------------------------------------------------------------------------*/
static VkPipeline vk_eng_build_pipeline(
    const vk_eng_pipe* P, VkRenderPass rp, VkPipelineLayout layout,
    u32 topo_idx, int clamp, int blendable, int mrt_mode, int worker_id)
{
    static const VkPrimitiveTopology topo[VK_ENG_TOPOLOGIES] = {
        VK_PRIMITIVE_TOPOLOGY_POINT_LIST, VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
        VK_PRIMITIVE_TOPOLOGY_LINE_STRIP, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP };
    const rsx_be_render_state* rs = &P->rs;

    VkPipelineShaderStageCreateInfo st[2] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = P->vs, .pName = "main" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = P->fs, .pName = "main" } };
    VkVertexInputBindingDescription vb = { 0, P->stride, VK_VERTEX_INPUT_RATE_VERTEX };
    VkVertexInputAttributeDescription va[VK_GUEST_ATTRS];
    for (u32 s = 0; s < P->nslots; s++)
        va[s] = (VkVertexInputAttributeDescription){ s, 0, VK_FORMAT_R32G32B32A32_SFLOAT, s * 16u };
    VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &vb,
        .vertexAttributeDescriptionCount = P->nslots, .pVertexAttributeDescriptions = va };
    VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = topo[topo_idx] };
    VkPipelineViewportStateCreateInfo vps = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1, .scissorCount = 1 };
    VkPipelineRasterizationStateCreateInfo ras = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .depthClampEnable = ((clamp || VK_RS_DEPTH_CLAMP(rs)) && s_vk.depth_clamp_ok) ? VK_TRUE : VK_FALSE,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = !rs->cull_enable ? VK_CULL_MODE_NONE
                  : (rs->cull_face == 0x0404u || rs->cull_face == 0x0408u) ? VK_CULL_MODE_FRONT_BIT
                                                                           : VK_CULL_MODE_BACK_BIT,
        .frontFace = (rs->front_face == 0x0901u) ? VK_FRONT_FACE_COUNTER_CLOCKWISE
                                                 : VK_FRONT_FACE_CLOCKWISE,
        .depthBiasEnable = VK_TRUE,   /* the values are dynamic (vk_eng_set_depth_bias) */
        .lineWidth = 1.0f };
    VkPipelineMultisampleStateCreateInfo ms = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT };
    VkStencilOpState front = vk_gcm_stencil_face(rs->s_func, rs->s_fail, rs->s_zfail, rs->s_zpass,
                                                 rs->s_func_mask, rs->s_write_mask);
    VkStencilOpState back = rs->stencil_two_sided
        ? vk_gcm_stencil_face(rs->bs_func, rs->bs_fail, rs->bs_zfail, rs->bs_zpass,
                              rs->s_func_mask, rs->s_write_mask)
        : front;
    VkPipelineDepthStencilStateCreateInfo ds = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = rs->depth_test ? VK_TRUE : VK_FALSE,
        .depthWriteEnable = (rs->depth_test && rs->depth_write) ? VK_TRUE : VK_FALSE,
        .depthCompareOp = vk_gcm_compare(rs->depth_func),
        .stencilTestEnable = rs->stencil_enable ? VK_TRUE : VK_FALSE,
        .front = front, .back = back,
        .depthBoundsTestEnable = (VK_RS_DEPTH_BOUNDS(rs) && s_vk.depth_bounds_ok) ? VK_TRUE : VK_FALSE,
        .minDepthBounds = 0.0f, .maxDepthBounds = 1.0f };
    VkColorComponentFlags wm = 0;
    if ((rs->color_mask >> 16) & 0xFFu) wm |= VK_COLOR_COMPONENT_R_BIT;
    if ((rs->color_mask >>  8) & 0xFFu) wm |= VK_COLOR_COMPONENT_G_BIT;
    if ((rs->color_mask >>  0) & 0xFFu) wm |= VK_COLOR_COMPONENT_B_BIT;
    if ((rs->color_mask >> 24) & 0xFFu) wm |= VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendAttachmentState cba[RSX_BE_MAX_COLOR_TARGETS];
    for (u32 r = 0; r < P->rt_count; r++) {
        VkColorComponentFlags twm = wm;
        int tblend = rs->blend_enable != 0;
        if (r > 0 && mrt_mode != 0 && s_vk.indep_blend_ok) {
            const u32 nib = (rs->color_mask_mrt >> (r * 4u)) & 0xFu;
            if (mrt_mode == 1 || nib == 0) {
                twm = 0;
                if (nib & 1u) twm |= VK_COLOR_COMPONENT_A_BIT;
                if (nib & 2u) twm |= VK_COLOR_COMPONENT_R_BIT;
                if (nib & 4u) twm |= VK_COLOR_COMPONENT_G_BIT;
                if (nib & 8u) twm |= VK_COLOR_COMPONENT_B_BIT;
            }
            tblend = (rs->blend_mrt >> r) & 1u;
        }
        if (tblend && !blendable) tblend = 0;
        cba[r] = (VkPipelineColorBlendAttachmentState){
            .blendEnable = tblend ? VK_TRUE : VK_FALSE,
            .srcColorBlendFactor = vk_gcm_blend_factor(rs->sf_rgb),
            .dstColorBlendFactor = vk_gcm_blend_factor(rs->df_rgb),
            .colorBlendOp = vk_gcm_blend_op(rs->eq_rgb),
            .srcAlphaBlendFactor = vk_gcm_blend_factor(rs->sf_a),
            .dstAlphaBlendFactor = vk_gcm_blend_factor(rs->df_a),
            .alphaBlendOp = vk_gcm_blend_op(rs->eq_a),
            .colorWriteMask = twm };
    }
    VkPipelineColorBlendStateCreateInfo cb = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .flags = (P->fbf_mask && s_vk.roaa_ok) ? (VkPipelineColorBlendStateCreateFlags)VK_ROAA_BLEND_FLAG : 0,
        .attachmentCount = P->rt_count, .pAttachments = cba };
    VkDynamicState dyn[6] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                              VK_DYNAMIC_STATE_STENCIL_REFERENCE, VK_DYNAMIC_STATE_DEPTH_BIAS,
                              VK_DYNAMIC_STATE_BLEND_CONSTANTS,
                              VK_DYNAMIC_STATE_DEPTH_BOUNDS };
    VkPipelineDynamicStateCreateInfo dy = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = s_vk.depth_bounds_ok ? 6u : 5u, .pDynamicStates = dyn };
    VkGraphicsPipelineCreateInfo gci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2, .pStages = st, .pVertexInputState = &vi, .pInputAssemblyState = &ia,
        .pViewportState = &vps, .pRasterizationState = &ras, .pMultisampleState = &ms,
        .pDepthStencilState = &ds, .pColorBlendState = &cb, .pDynamicState = &dy,
        .layout = layout, .renderPass = rp, .subpass = 0 };

    char ppath[620];
    int wrote_pend = 0;
    if (s_pg.dir[0]) {
        if (worker_id < 0) snprintf(ppath, sizeof ppath, "%s", s_pg.pending);
        else snprintf(ppath, sizeof ppath, "%s.%d", s_pg.pending, worker_id);
        FILE* pend = fopen(ppath, "w");
        if (pend) {
            fprintf(pend, "%016llx %016llx topo=%u rt=%u fmt=%d cube=0x%x slots=%u stride=%u blend=%u mrt=0x%x mask=0x%x depth=%u/%u stencil=%u zclamp=%d\n",
                    P->vs_key, P->fs_key, (unsigned)topo_idx, (unsigned)P->rt_count, (int)P->rt_fmt,
                    (unsigned)P->cube_mask, (unsigned)P->nslots, (unsigned)P->stride,
                    (unsigned)rs->blend_enable, (unsigned)rs->blend_mrt, (unsigned)rs->color_mask,
                    (unsigned)rs->depth_test, (unsigned)rs->depth_write, (unsigned)rs->stencil_enable, clamp);
            fclose(pend);
            wrote_pend = 1;
        }
    }
    VkPipeline out = VK_NULL_HANDLE;
    if (vk_create_graphics_pipeline(&gci, &out) != VK_SUCCESS) {
        VK_LOG("engine: vkCreateGraphicsPipelines failed\n");
        out = VK_NULL_HANDLE;
    }
    if (wrote_pend) remove(ppath);
    return out;
}

#ifndef _WIN32
#define VK_ASYNC_PIPE_CAP 512u
typedef struct {
    const vk_eng_pipe* P;
    VkPipeline*        slot;
    u8*                st_slot;
    VkRenderPass       rp;
    VkPipelineLayout   layout;
    u32                topo_idx;
    int                clamp;
    int                blendable;
    int                mrt_mode;
} vk_async_pipe_job;

static struct {
    int               inited;
    int               on;
    int               shutdown;
    u32               n_workers;
    pthread_t         workers[4];
    pthread_mutex_t   mu;
    pthread_cond_t    cv_work;
    pthread_cond_t    cv_done;
    vk_async_pipe_job q[VK_ASYNC_PIPE_CAP];
    u32               head;
    u32               tail;
    u32               inflight;
    unsigned long long completed;
    unsigned long long skipped_draws;
} s_ap;

static void* vk_async_pipe_worker(void* arg)
{
    const int wid = (int)(intptr_t)arg;
#if defined(__ANDROID__) || defined(__linux__)
    /* Lower priority so background LLVM shader compiles never preempt
     * the RSX, PPU, or SPU threads. */
    setpriority(PRIO_PROCESS, 0, 4);
#endif
    pthread_mutex_lock(&s_ap.mu);
    for (;;) {
        while (!s_ap.shutdown && s_ap.head == s_ap.tail)
            pthread_cond_wait(&s_ap.cv_work, &s_ap.mu);
        if (s_ap.shutdown && s_ap.head == s_ap.tail) break;
        vk_async_pipe_job job = s_ap.q[s_ap.head & (VK_ASYNC_PIPE_CAP - 1u)];
        s_ap.head++;
        s_ap.inflight++;
        pthread_mutex_unlock(&s_ap.mu);

        VkPipeline pipe = vk_eng_build_pipeline(job.P, job.rp, job.layout,
                                                job.topo_idx, job.clamp,
                                                job.blendable, job.mrt_mode, wid);
        if (pipe != VK_NULL_HANDLE) {
            __atomic_store_n(job.slot, pipe, __ATOMIC_RELEASE);
            __atomic_store_n(job.st_slot, 2u, __ATOMIC_RELEASE);
        } else {
            __atomic_store_n(job.st_slot, 3u, __ATOMIC_RELEASE);
        }

        pthread_mutex_lock(&s_ap.mu);
        s_ap.inflight--;
        s_ap.completed++;
        if (s_ap.inflight == 0 && s_ap.head == s_ap.tail)
            pthread_cond_broadcast(&s_ap.cv_done);
    }
    pthread_mutex_unlock(&s_ap.mu);
    return NULL;
}

static int vk_async_pipe_on(void)
{
    if (!s_ap.inited) {
        s_ap.inited = 1;
        const char* e = getenv("PS3RECOMP_VK_ASYNC_PIPE");
        s_ap.on = (e && *e && atoi(e) != 0) ? 1 : 0;
        if (s_ap.on) {
            const char* te = getenv("PS3RECOMP_VK_ASYNC_THREADS");
            int nw = te ? atoi(te) : 2;
            if (nw < 1) nw = 1;
            if (nw > 4) nw = 4;
            pthread_mutex_init(&s_ap.mu, NULL);
            pthread_cond_init(&s_ap.cv_work, NULL);
            pthread_cond_init(&s_ap.cv_done, NULL);
            s_ap.n_workers = 0;
            for (int i = 0; i < nw; i++) {
                if (pthread_create(&s_ap.workers[s_ap.n_workers], NULL,
                                   vk_async_pipe_worker, (void*)(intptr_t)i) == 0)
                    s_ap.n_workers++;
            }
            if (s_ap.n_workers == 0) {
                s_ap.on = 0;
                pthread_mutex_destroy(&s_ap.mu);
                pthread_cond_destroy(&s_ap.cv_work);
                pthread_cond_destroy(&s_ap.cv_done);
            } else {
                VK_LOG("async pipeline compiler: %u worker thread(s)\n", (unsigned)s_ap.n_workers);
            }
        }
    }
    return s_ap.on;
}

static int vk_async_pipe_busy(void)
{
    if (!s_ap.on) return 0;
    pthread_mutex_lock(&s_ap.mu);
    const int busy = (s_ap.head != s_ap.tail || s_ap.inflight > 0);
    pthread_mutex_unlock(&s_ap.mu);
    return busy;
}

static int vk_async_pipe_enqueue(
    const vk_eng_pipe* P, VkPipeline* slot, u8* st_slot,
    VkRenderPass rp, VkPipelineLayout layout,
    u32 topo_idx, int clamp, int blendable, int mrt_mode)
{
    pthread_mutex_lock(&s_ap.mu);
    if (s_ap.shutdown || (s_ap.tail - s_ap.head) >= VK_ASYNC_PIPE_CAP) {
        pthread_mutex_unlock(&s_ap.mu);
        return 0;
    }
    s_ap.q[s_ap.tail & (VK_ASYNC_PIPE_CAP - 1u)] = (vk_async_pipe_job){
        .P = P, .slot = slot, .st_slot = st_slot,
        .rp = rp, .layout = layout,
        .topo_idx = topo_idx, .clamp = clamp,
        .blendable = blendable, .mrt_mode = mrt_mode };
    s_ap.tail++;
    pthread_cond_signal(&s_ap.cv_work);
    pthread_mutex_unlock(&s_ap.mu);
    return 1;
}

static void vk_async_pipe_drain(void)
{
    if (!s_ap.on) return;
    pthread_mutex_lock(&s_ap.mu);
    while (s_ap.head != s_ap.tail || s_ap.inflight > 0)
        pthread_cond_wait(&s_ap.cv_done, &s_ap.mu);
    pthread_mutex_unlock(&s_ap.mu);
}

static void vk_async_pipe_shutdown(void)
{
    if (!s_ap.on) return;
    pthread_mutex_lock(&s_ap.mu);
    s_ap.shutdown = 1;
    pthread_cond_broadcast(&s_ap.cv_work);
    pthread_mutex_unlock(&s_ap.mu);
    for (u32 i = 0; i < s_ap.n_workers; i++)
        pthread_join(s_ap.workers[i], NULL);
    VK_LOG("async pipeline compiler: %llu compiled, %llu draw(s) skipped while compiling\n",
           s_ap.completed, s_ap.skipped_draws);
    pthread_mutex_destroy(&s_ap.mu);
    pthread_cond_destroy(&s_ap.cv_work);
    pthread_cond_destroy(&s_ap.cv_done);
    memset(&s_ap, 0, sizeof s_ap);
}
#else
static int vk_async_pipe_on(void) { return 0; }
static int vk_async_pipe_busy(void) { return 0; }
static void vk_async_pipe_drain(void) {}
static void vk_async_pipe_shutdown(void) {}
#endif

static void vk_eng_pipeline_release(void* user, u32 pipeline)
{
    (void)user;
    vk_async_pipe_drain();
    if (s_eb_pending) vk_eng_flush();
    vk_eb_wait_inflight();
    if (!pipeline || pipeline > VK_ENG_MAX_PIPE || !s_epipe[pipeline - 1].used) return;
    vk_eng_pipe* P = &s_epipe[pipeline - 1];
    for (u32 t = 0; t < VK_ENG_TOPOLOGIES; t++)
        if (P->variant[t]) pvkDestroyPipeline(s_vk.device, P->variant[t], NULL);
    for (u32 t = 0; t < VK_ENG_TOPOLOGIES; t++)
        if (P->variant_clamp[t]) pvkDestroyPipeline(s_vk.device, P->variant_clamp[t], NULL);
    if (P->vs) pvkDestroyShaderModule(s_vk.device, P->vs, NULL);
    if (P->fs) pvkDestroyShaderModule(s_vk.device, P->fs, NULL);
    memset(P, 0, sizeof *P);
    if (s_e2.pipeline == pipeline) s_e2.pipeline = 0;
}

/* `clamp`: the per-draw depth clamp of the inFAMOUS engine (set_depth_clamp,
 * NV4097_SET_ZMIN_MAX_CONTROL). depthClampEnable is static pipeline state, so
 * a clamped draw gets its own variant, built the first time it is needed. */
static VkPipeline vk_eng_variant(vk_eng_pipe* P, u32 topo_idx, int clamp)
{
    clamp = clamp && s_vk.depth_clamp_ok;
    VkPipeline* const slot = clamp ? &P->variant_clamp[topo_idx] : &P->variant[topo_idx];
    u8* const st_slot = clamp ? &P->variant_clamp_state[topo_idx] : &P->variant_state[topo_idx];
    VkPipeline ready = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    if (__builtin_expect(ready != VK_NULL_HANDLE, 1)) return ready;
    const u8 st = __atomic_load_n(st_slot, __ATOMIC_ACQUIRE);
    if (st == 1u) {
#ifndef _WIN32
        s_ap.skipped_draws++;
#endif
        return VK_NULL_HANDLE;
    }
    if (st == 3u) return VK_NULL_HANDLE;

    VkRenderPass rp = vk_eng_render_pass_ex(P->rt_fmt, P->rt_count, 0u, vk_fbf_kind(P));
    if (!rp || P->nslots > VK_GUEST_ATTRS) return VK_NULL_HANDLE;
    const VkPipelineLayout layout = P->fbf_mask ? vk_fbf_pipe_layout(P->cube_mask != 0)
                                                : vk_eng_pipe_layout(P->cube_mask != 0);
    if (!layout) return VK_NULL_HANDLE;
    const rsx_be_render_state* rs = &P->rs;
    if (VK_RS_DEPTH_BOUNDS(rs) && !s_vk.depth_bounds_ok && !(s_e2.warned & 64u)) {
        VK_LOG("engine: the device has no depthBounds; the depth bounds test is ignored\n");
        s_e2.warned |= 64u;
    }
    static int mrt_mode = -1;
    if (mrt_mode < 0) { const char* e = getenv("PS3RECOMP_VK_MRT_MASK"); mrt_mode = e ? atoi(e) : 1; }
    const int blendable = vk_eng_rt_blendable(P->rt_fmt);
    if (!blendable && (rs->blend_enable || rs->blend_mrt) && !(s_e2.warned & 256u)) {
        VK_LOG("engine: blending unsupported for colour format %d on this device; drawing unblended\n",
               (int)P->rt_fmt);
        s_e2.warned |= 256u;
    }
    vk_pc_init();
    vk_pipe_guard_init();
    if (s_pg.dir[0] && vk_pipe_guard_skipped(P->vs_key, P->fs_key)) {
        static u32 logged;
        if (logged < 32) {
            logged++;
            VK_LOG("pipe guard: vs=%016llx fs=%016llx is on the skip list; its draws drop\n",
                   P->vs_key, P->fs_key);
        }
        __atomic_store_n(st_slot, 3u, __ATOMIC_RELEASE);
        return VK_NULL_HANDLE;
    }
#ifndef _WIN32
    if (!P->sync_only && vk_async_pipe_on()) {
        __atomic_store_n(st_slot, 1u, __ATOMIC_RELEASE);
        if (vk_async_pipe_enqueue(P, slot, st_slot, rp, layout, topo_idx, clamp, blendable, mrt_mode)) {
            s_ap.skipped_draws++;
            return VK_NULL_HANDLE;
        }
        /* Queue full: leave empty so the next frame retries without stalling. */
        __atomic_store_n(st_slot, 0u, __ATOMIC_RELEASE);
        s_ap.skipped_draws++;
        return VK_NULL_HANDLE;
    }
#endif
    const double clamp_t0 = clamp ? vk_pc_now() : 0.0;
    VkPipeline out = vk_eng_build_pipeline(P, rp, layout, topo_idx, clamp, blendable, mrt_mode, -1);
    if (out != VK_NULL_HANDLE) {
        __atomic_store_n(slot, out, __ATOMIC_RELEASE);
        __atomic_store_n(st_slot, 2u, __ATOMIC_RELEASE);
    } else {
        __atomic_store_n(st_slot, 3u, __ATOMIC_RELEASE);
    }
    if (clamp) {
        static u32 n; static double ms;
        ms += (vk_pc_now() - clamp_t0) * 1e3; n++;
        if (n == 1u || n == 16u || n == 64u || !(n % 256u))
            VK_LOG("engine: %u depth-clamp pipeline variants built so far, %.0f ms in all\n", n, ms);
    }
    return out;
}

static void vk_eng_bind_pipeline(void* user, u32 pipeline) { (void)user; s_e2.pipeline = pipeline; }

#ifdef RSX_BE_INFAMOUS_ENGINE
/* rsx_draw_backend.fbfetch: 2 with VK_FBFETCH=1|2 (on unless the engine was
 * told otherwise -- here a copy costs a render pass as well); 0 without, and
 * the engine keeps its copies whatever PS3RECOMP_ENG_FBFETCH says. */
static int vk_eng_fbfetch(void* user) { (void)user; return vk_fbf_mode() ? 2 : 0; }
#endif

static VkRenderPass s_rect_depth_rp;   /* vk_rect_depth_pass, further down */
static void vk_vb_shutdown(void);     /* the vertex cache pool, further down */
static void vk_eng2_shutdown(void* user)
{
    vk_async_pipe_shutdown();
    for (u32 i = 1; i <= VK_ENG_MAX_PIPE; i++) vk_eng_pipeline_release(user, i);
    vk_eng_drop_framebuffers();
    if (s_rect_depth_rp) { pvkDestroyRenderPass(s_vk.device, s_rect_depth_rp, NULL); s_rect_depth_rp = VK_NULL_HANDLE; }
    vk_vb_shutdown();
    for (u32 f = 0; f < VK_ENG_RT_FORMATS; f++)
        for (u32 n = 0; n <= RSX_BE_MAX_COLOR_TARGETS; n++)
            for (u32 cm = 0; cm < 64u; cm++)
                for (u32 k = 0; k < 2u; k++)
                    if (s_e2.rp[k][f][n][cm]) pvkDestroyRenderPass(s_vk.device, s_e2.rp[k][f][n][cm], NULL);
    for (u32 a = 0; a < 2u; a++)
        for (u32 b = 0; b < 2u; b++)
            if (s_e2.fbf_pl[a][b]) pvkDestroyPipelineLayout(s_vk.device, s_e2.fbf_pl[a][b], NULL);
    if (s_e2.fbf_pool)   pvkDestroyDescriptorPool(s_vk.device, s_e2.fbf_pool, NULL);
    if (s_e2.fbf_layout) pvkDestroyDescriptorSetLayout(s_vk.device, s_e2.fbf_layout, NULL);
    vk_destroy_image(&s_e2.scratch_depth);
    vk_destroy_buffer(&s_e2.indices);
    if (s_e2.split_pipe_layout) pvkDestroyPipelineLayout(s_vk.device, s_e2.split_pipe_layout, NULL);
    if (s_e2.split_pool)        pvkDestroyDescriptorPool(s_vk.device, s_e2.split_pool, NULL);
    if (s_e2.split_layout)      pvkDestroyDescriptorSetLayout(s_vk.device, s_e2.split_layout, NULL);
    free(s_e2.ucpu);
    memset(&s_e2, 0, sizeof s_e2);
    for (u32 i = 0; i < s_esamp_count; i++) pvkDestroySampler(s_vk.device, s_esamp[i].s, NULL);
    s_esamp_count = 0;
}

/* Constants are kept in ordinary memory laid out like the shared UBO (vertex
 * at 0, pixel at ps_off) and copied to the GPU per draw: into the draw's ring
 * slice when batched, into the shared UBO otherwise (every such draw is waited
 * on, so overwriting it is safe). Writing them straight into the UBO meant a
 * batched draw read them back out of it, and that memory is host-coherent,
 * i.e. write-combined and uncached on most drivers. */
static u8* vk_eng_ucpu(void)
{
    if (!s_e2.ucpu && s_g.ubo.size) s_e2.ucpu = (u8*)calloc(1, (size_t)s_g.ubo.size);
    return s_e2.ucpu;
}
static void vk_eng_bind_vs_constants(void* user, const void* data, u32 bytes)
{
    (void)user;
    if (!s_g.on || !data || !vk_eng_ucpu()) { s_e2.vs_bytes = 0; return; }
    /* The engine's block ends in the Metal translator's vp_pointsize row (one
     * float4), which this backend's shaders do not declare
     * (RSX_POINT_SIZE_BUILTIN is not defined for them): never read, so it is
     * dropped here. A block longer than that is still reported below. */
    if (bytes > VK_VPCONST_BYTES) {
        if (bytes > VK_VPCONST_BYTES + 16u && !(s_e2.warned & 2u)) {
            VK_LOG("engine: VS constants truncated\n");
            s_e2.warned |= 2u;
        }
        bytes = VK_VPCONST_BYTES;
    }
    const u32 cap = (u32)s_g.ps_off;
    if (bytes > cap) { bytes = cap; if (!(s_e2.warned & 2u)) { VK_LOG("engine: VS constants truncated\n"); s_e2.warned |= 2u; } }
    memcpy(s_e2.ucpu, data, bytes);
    s_e2.vs_bytes = bytes;
    s_e2.vs_dirty = 1;
    s_e2.vs_ranged = 0;
}

/* Only the rows the bound program reads, and the viewport rows after the 512
 * constants: the whole 8 KB block was copied three times per draw (engine
 * block, this CPU copy, the batch ring), ~100 MB of memcpy per frame of
 * inFAMOUS 2 on Android. The other rows of the UBO slot are left as they are;
 * the program never reads them. */
static void vk_eng_bind_vs_constants_range(void* user, const void* rows, u32 first, u32 count,
                                           const void* tail, u32 tail_bytes, u32 total_bytes)
{
    (void)user;
    if (!s_g.on || !rows || !vk_eng_ucpu()) { s_e2.vs_bytes = 0; return; }
    u32 bytes = total_bytes > VK_VPCONST_BYTES ? VK_VPCONST_BYTES : total_bytes;
    if (bytes > (u32)s_g.ps_off) bytes = (u32)s_g.ps_off;
    const u32 tail_at = RSX_MAX_VERTEX_CONSTANTS * 16u;
    if (first > RSX_MAX_VERTEX_CONSTANTS || count > RSX_MAX_VERTEX_CONSTANTS - first ||
        (first + count) * 16u > bytes || bytes < tail_at) {
        /* Not the layout this was written for: the whole block. */
        u8 blk[VK_VPCONST_BYTES];
        memset(blk, 0, sizeof blk);
        memcpy(blk, rows, tail_at);
        if (tail && tail_bytes) memcpy(blk + tail_at, tail, tail_bytes > sizeof blk - tail_at ? sizeof blk - tail_at : tail_bytes);
        vk_eng_bind_vs_constants(user, blk, total_bytes);
        return;
    }
    if (count) memcpy(s_e2.ucpu + first * 16u, (const u8*)rows + first * 16u, count * 16u);
    u32 tb = tail ? tail_bytes : 0u;
    if (tb > bytes - tail_at) tb = bytes - tail_at;
    if (tb) memcpy(s_e2.ucpu + tail_at, tail, tb);
    s_e2.vs_first = first; s_e2.vs_count = count; s_e2.vs_tail = tb;
    s_e2.vs_bytes = bytes;
    s_e2.vs_dirty = 1;
    s_e2.vs_ranged = 1;
}
static int vk_eng_rebind_vs_constants(void* user)
{
    (void)user;
    return s_g.on && s_e2.ucpu && s_e2.vs_bytes != 0;
}
static void vk_eng_bind_ps_constants(void* user, const void* data, u32 bytes)
{
    (void)user;
    if (!s_g.on || !data || !vk_eng_ucpu()) { s_e2.ps_bytes = 0; s_e2.ps_dirty = 1; return; }
    const u32 cap = (u32)(s_g.ubo.size - s_g.ps_off);
    if (bytes > cap) { bytes = cap; if (!(s_e2.warned & 4u)) { VK_LOG("engine: PS constants truncated\n"); s_e2.warned |= 4u; } }
    if (s_e2.ps_bytes == bytes && !s_e2.ps_dirty &&
        memcmp(s_e2.ucpu + s_g.ps_off, data, bytes) == 0)
        return;
    memcpy(s_e2.ucpu + s_g.ps_off, data, bytes);
    s_e2.ps_bytes = bytes;
    s_e2.ps_dirty = 1;
}
static void vk_eng_bind_textures(void* user, const u32* textures,
                                 const rsx_be_sampler_desc* samplers, u32 mask)
{
    (void)user;
    for (u32 u = 0; u < RSX_BE_MAX_TEXTURES; u++) {
        const int on = (mask >> u) & 1u;
        s_e2.tex[u] = on ? textures[u] : 0;
        if (on && samplers) s_e2.samp[u] = samplers[u];
    }
    s_e2.tex_mask = mask;
}
static void vk_eng_bind_vertex_textures(void* user, const u32* textures,
                                        const rsx_be_sampler_desc* samplers, u32 mask)
{
    (void)user; (void)textures; (void)samplers;
    if (mask && !(s_e2.warned & 8u)) { VK_LOG("engine: vertex textures not supported yet\n"); s_e2.warned |= 8u; }
}
static void vk_eng_set_viewport(void* user, float x, float y, float w, float h)
{
    (void)user;
    s_e2.vp[0] = vk_rsf(x); s_e2.vp[1] = vk_rsf(y); s_e2.vp[2] = vk_rsf(w); s_e2.vp[3] = vk_rsf(h);
    s_e2.have_vp = 1;
}
static void vk_eng_set_scissor(void* user, u32 x, u32 y, u32 w, u32 h)
{
    (void)user;
    s_e2.sc[0] = vk_rs(x); s_e2.sc[1] = vk_rs(y);
    s_e2.sc[2] = vk_rs(x + w) - s_e2.sc[0]; s_e2.sc[3] = vk_rs(y + h) - s_e2.sc[1];
    s_e2.have_sc = 1;
}
static void vk_eng_set_stencil_ref(void* user, u32 ref) { (void)user; s_e2.stencil_ref = ref; }
static void vk_eng_set_blend_color(void* user, const float rgba[4])
{
    (void)user;
    memcpy(s_e2.blend_color, rgba, sizeof s_e2.blend_color);
}

/* Vulkan wants the bounds inside [0, 1] without VK_EXT_depth_range_unrestricted;
 * a NaN clamps to the open end so a garbage register cannot reject a draw. */
static float vk_depth_bound(float v, float open)
{
    if (!(v == v)) return open;
    return v < 0.0f ? 0.0f : v > 1.0f ? 1.0f : v;
}

static void vk_eng_set_depth_bounds(void* user, float min, float max)
{
    (void)user;
    s_e2.depth_bounds[0] = vk_depth_bound(min, 0.0f);
    s_e2.depth_bounds[1] = vk_depth_bound(max, 1.0f);
}

/* Polygon offset. glPolygonOffset's units are steps of the guest depth buffer,
 * 2^-16 for Z16 and 2^-24 for Z24S8. On the D32F targets a Vulkan unit is
 * 2^(e-23) for a primitive whose largest depth has exponent e: 2^-24 over
 * [0.5, 1), where nearly all of a perspective scene's depth sits, so Z24 units
 * carry over as they are and a Z16 unit is 256 of them. */
#ifdef RSX_BE_INFAMOUS_ENGINE
/* The inFAMOUS draw engine's per-draw depth clamp (eng_apply_depth_clip:
 * ZMIN_MAX_CONTROL's clamp bit set, or near/far clipping off). This backend
 * used to leave the op out and draw every such draw CLIPPED at the near and
 * far planes. inFAMOUS 2 draws its sun-shadow casters that way ("pancaking":
 * a caster between the sun and the shadow frustum's near plane lands on depth
 * 0), so on Vulkan a caster crossing that plane was cut out of the shadow map
 * -- whole, or the part of it in front of the plane -- and the cut moved with
 * the camera and the sun-fitted frustum from frame to frame: a neighbouring
 * building's shadow on a wall or the street there one moment, partly or
 * wholly gone the next (the Metal backend has honoured the op all along).
 * VK_DEPTH_CLAMP=0: ignore it, as before (read once);
 * PS3RECOMP_ENG_DEPTH_CLAMP=0 in PS3_TOGGLE_FILE does the same live, from
 * the engine's side. A device without depthClamp keeps clipping.
 * VK_DEPTH_CLAMP=2 is a test mode: clamp in rsx_ab_on() phases only
 * (PS3RECOMP_AB_PERIOD), both in one run. */
static void vk_eng_set_depth_clamp(void* user, int clamp)
{
    (void)user;
    static int on = -1;
    if (__builtin_expect(on < 0, 0)) {
        const char* e = getenv("VK_DEPTH_CLAMP");
        on = !(e && *e == '0');
        s_eng_depth_clamp_ab = (e && *e == '2');
        VK_LOG("engine: per-draw depth clamp %s (device depthClamp %d)\n",
               on ? (s_eng_depth_clamp_ab ? "honoured in A/B phases (VK_DEPTH_CLAMP=2)" : "honoured")
                  : "ignored (VK_DEPTH_CLAMP=0)", s_vk.depth_clamp_ok);
    }
    s_eng_depth_clamp = on && clamp;
}
/* The inFAMOUS draw engine passes POLY_OFFSET_BIAS as given and the scale. */
static void vk_eng_set_depth_bias(void* user, float constant, float slope)
{
    (void)user;
    s_e2.depth_bias[0] = constant;
    s_e2.depth_bias[1] = slope;
}
#else
static void vk_eng_set_depth_bias(void* user, float slope, float units, u32 depth_bits)
{
    (void)user;
    s_e2.depth_bias[0] = depth_bits == 16u ? units * 256.0f : units;
    s_e2.depth_bias[1] = slope;
}
#endif

/* `kind`: the render pass kind `rp` is (vk_eng_render_pass_ex); a framebuffer
 * serves passes of its own kind only. *slot, when asked for, is its place in
 * the cache until the next call here (vk_fbf_set). */
static VkFramebuffer vk_eng_framebuffer_k(VkRenderPass rp, int kind, const u32* rt, u32 n, VkImageView dview,
                                          u32 dkey, u32 w, u32 h, int* slot)
{
    u32 key[RSX_BE_MAX_COLOR_TARGETS + 2] = { 0 };
    for (u32 i = 0; i < n; i++) key[i] = rt[i];
    key[RSX_BE_MAX_COLOR_TARGETS] = dkey;
    key[RSX_BE_MAX_COLOR_TARGETS + 1] = kind ? 1u : 0u;
    if (slot) *slot = -1;
    for (u32 i = 0; i < s_e2.fb_count; i++)
        if (!memcmp(s_e2.fb[i].key, key, sizeof key)) { if (slot) *slot = (int)i; return s_e2.fb[i].fb; }
    if (s_e2.fb_count >= VK_ENG_FB_CACHE) {
        if (vk_dq_on()) vk_eng_retire_framebuffers();
        else vk_eng_drop_framebuffers();
    }
    VkImageView views[RSX_BE_MAX_COLOR_TARGETS + 1];
    for (u32 i = 0; i < n; i++) views[i] = s_eobj[rt[i]].im.view;
    views[n] = dview;
    VkFramebufferCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
                                    .renderPass = rp, .attachmentCount = n + 1, .pAttachments = views,
                                    .width = w, .height = h, .layers = 1 };
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (pvkCreateFramebuffer(s_vk.device, &fci, NULL, &fb) != VK_SUCCESS) return VK_NULL_HANDLE;
    memcpy(s_e2.fb[s_e2.fb_count].key, key, sizeof key);
    s_e2.fb[s_e2.fb_count].fset = VK_NULL_HANDLE;
    if (slot) *slot = (int)s_e2.fb_count;
    s_e2.fb[s_e2.fb_count++].fb = fb;
    return fb;
}
static VkFramebuffer vk_eng_framebuffer(VkRenderPass rp, const u32* rt, u32 n, VkImageView dview,
                                        u32 dkey, u32 w, u32 h)
{
    return vk_eng_framebuffer_k(rp, 0, rt, n, dview, dkey, w, h, NULL);
}

/* Depth when the draw names no zeta: one scratch image, grown as needed and
 * cleared to the far plane when (re)created. Key 0xFFFFFFFF in the cache. */
static int vk_zeta_shrink_on(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("VK_ZETA_SHRINK"); on = !(e && e[0] == '0'); }
    return on;
}

static VkImageView vk_eng_scratch_depth(u32 w, u32 h)
{
    if (s_e2.scratch_depth.view && s_e2.scratch_w >= w && s_e2.scratch_h >= h)
        return s_e2.scratch_depth.view;
    if (vk_dq_on()) { vk_eng_retire_framebuffers(); vk_dispose_image(&s_e2.scratch_depth); }
    else { vk_eng_drop_framebuffers(); vk_destroy_image(&s_e2.scratch_depth); }
    /* Grown to the largest width and height asked for so far: draws of two
     * shapes (720p and a tall shadow target) used to recreate it each time. */
    if (s_e2.scratch_w > w) w = s_e2.scratch_w;
    if (s_e2.scratch_h > h) h = s_e2.scratch_h;
    const int batch = vk_eb_active();
    if (vk_create_image(&s_e2.scratch_depth, s_vk.depth_format, w, h,
                        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                        s_vk.depth_aspect) || ((!batch || !s_eb_pending) && vk_begin()))
        return VK_NULL_HANDLE;
    if (batch) vk_cmd_after_everything(s_vk.cmd);
    vk_barrier_image(s_e2.scratch_depth.img, s_vk.depth_aspect, VK_IMAGE_LAYOUT_UNDEFINED);
    VkClearDepthStencilValue far_plane = { 1.0f, 0 };
    VkImageSubresourceRange r = { s_vk.depth_aspect, 0, 1, 0, 1 };
    pvkCmdClearDepthStencilImage(s_vk.cmd, s_e2.scratch_depth.img, VK_IMAGE_LAYOUT_GENERAL, &far_plane, 1, &r);
    if (batch) { if (++s_eb_pending >= vk_eb_max()) vk_eng_flush_cap(); }
    else if (vk_submit_and_wait()) return VK_NULL_HANDLE;
    s_e2.scratch_w = w; s_e2.scratch_h = h;
    return s_e2.scratch_depth.view;
}

/* ---------------------------------------------------------------------------
 * Partial clears (clear_color_rect / clear_depth_stencil_rect)
 *
 * RSX clears only what the scissor and the surface clip let through. Left
 * NULL, the engine turns such a clear into a whole-target clear: Resistance
 * clears one part of a target and keeps drawing into the rest, so on Vulkan
 * the other part was wiped (half-screen seams, white flashes, depth lost
 * under characters mid-frame), where Metal, which has both ops, was right.
 *
 * vkCmdClear*Image has no rectangle; vkCmdClearAttachments inside a render
 * pass does. Colour goes through the draws' own render pass and cached
 * framebuffer (with the scratch depth); depth through a depth-only pass and a
 * framebuffer used once and retired like any other. Any pending deferred
 * clear of the target is recorded first, so the order stays the guest's.
 * The rectangle is in the guest's pixels; a PS3_RES_SCALE target is bigger.
 * -------------------------------------------------------------------------*/
/* VK_RECT_CLEAR=0: every partial clear covers the whole target, as before. */
static int vk_rect_clear_on(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("VK_RECT_CLEAR"); on = !(e && e[0] == '0'); }
    return on;
}

static int vk_rect_scale(const vk_eng_obj* o, u32 x, u32 y, u32 w, u32 h, VkRect2D* r)
{
    const u32 lw = o->lw ? o->lw : o->w, lh = o->lh ? o->lh : o->h;
    u64 x0 = (u64)x * o->w / lw, y0 = (u64)y * o->h / lh;
    u64 x1 = ((u64)(x + w) * o->w + lw - 1) / lw, y1 = ((u64)(y + h) * o->h + lh - 1) / lh;
    if (x1 > o->w) x1 = o->w;
    if (y1 > o->h) y1 = o->h;
    if (x0 >= x1 || y0 >= y1) return 0;
    r->offset.x = (int32_t)x0; r->offset.y = (int32_t)y0;
    r->extent.width = (u32)(x1 - x0); r->extent.height = (u32)(y1 - y0);
    return 1;
}

static void vk_rect_clear_record(VkRenderPass rp, VkFramebuffer fb, u32 fw, u32 fh,
                                 const VkClearAttachment* ca, const VkRect2D* rect)
{
    vk_cmd_after_everything(s_vk.cmd);     /* closes a merged pass too */
    VkRenderPassBeginInfo rbi = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                                  .renderPass = rp, .framebuffer = fb,
                                  .renderArea = { { 0, 0 }, { fw, fh } } };
    pvkCmdBeginRenderPass(s_vk.cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    VkClearRect cr = { .rect = *rect, .baseArrayLayer = 0, .layerCount = 1 };
    pvkCmdClearAttachments(s_vk.cmd, 1, ca, 1, &cr);
    pvkCmdEndRenderPass(s_vk.cmd);
}

static void vk_eng_clear_color_rect(void* user, u32 surface, const float rgba[4],
                                    u32 x, u32 y, u32 w, u32 h)
{
    vk_eng_obj* o = vk_eng_get(surface, VK_ENG_COLOR);
    if (!o) return;
    if (!vk_rect_clear_on()) { vk_eng_clear_color(user, surface, rgba); return; }
    VkRect2D rect;
    if (!vk_rect_scale(o, x, y, w, h, &rect)) return;
    if (rect.offset.x == 0 && rect.offset.y == 0 && rect.extent.width >= o->w && rect.extent.height >= o->h) {
        vk_eng_clear_color(user, surface, rgba);
        return;
    }
    VkRenderPass rp = vk_eng_render_pass(o->fmt, 1);
    VkImageView dview = rp ? vk_eng_scratch_depth(o->w, o->h) : VK_NULL_HANDLE;
    VkFramebuffer fb = dview ? vk_eng_framebuffer(rp, &surface, 1, dview, 0xFFFFFFFFu, o->w, o->h)
                             : VK_NULL_HANDLE;
    if (!fb) {   /* not a format the draws render to: the old whole clear */
        vk_eng_clear_color(user, surface, rgba);
        return;
    }
    s_vk.clear_argb = ((u32)(rgba[3] * 255.0f + 0.5f) << 24) |
                      ((u32)(rgba[0] * 255.0f + 0.5f) << 16) |
                      ((u32)(rgba[1] * 255.0f + 0.5f) <<  8) |
                       (u32)(rgba[2] * 255.0f + 0.5f);
    if (o->clr_pending) vk_clr_resolve(surface);
    const int batched = vk_eb_active();
    if (batched ? (!s_eb_pending && vk_begin()) : vk_begin()) return;
    VkClearAttachment ca = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .colorAttachment = 0 };
    memcpy(ca.clearValue.color.float32, rgba, sizeof ca.clearValue.color.float32);
    vk_rect_clear_record(rp, fb, o->w, o->h, &ca, &rect);
    if (batched) vk_eb_recorded();
    else vk_submit_and_wait();
}

static VkRenderPass vk_rect_depth_pass(void)
{
    if (s_rect_depth_rp) return s_rect_depth_rp;
    VkAttachmentDescription att = {
        .format = s_vk.depth_format, .samples = VK_SAMPLE_COUNT_1_BIT,
        .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_LOAD, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE,
        .initialLayout = VK_IMAGE_LAYOUT_GENERAL, .finalLayout = VK_IMAGE_LAYOUT_GENERAL };
    VkAttachmentReference dref = { 0, VK_IMAGE_LAYOUT_GENERAL };
    VkSubpassDescription sub = { .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
                                 .pDepthStencilAttachment = &dref };
    VkRenderPassCreateInfo rci = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
                                   .attachmentCount = 1, .pAttachments = &att,
                                   .subpassCount = 1, .pSubpasses = &sub };
    if (pvkCreateRenderPass(s_vk.device, &rci, NULL, &s_rect_depth_rp) != VK_SUCCESS)
        s_rect_depth_rp = VK_NULL_HANDLE;
    return s_rect_depth_rp;
}

static void vk_eng_clear_depth_stencil_rect(void* user, u32 depth, u32 flags, float depth_value,
                                            u8 stencil, u32 x, u32 y, u32 w, u32 h)
{
    vk_eng_obj* o = vk_eng_get(depth, VK_ENG_DEPTH);
    VkImageAspectFlags aspect = 0;
    if (flags & RSX_BE_CLEAR_DEPTH) aspect |= VK_IMAGE_ASPECT_DEPTH_BIT;
    if (flags & RSX_BE_CLEAR_STENCIL) aspect |= s_vk.depth_aspect & VK_IMAGE_ASPECT_STENCIL_BIT;
    if (!o || !aspect) return;
    if (!vk_rect_clear_on()) { vk_eng_clear_depth_stencil(user, depth, flags, depth_value, stencil); return; }
    VkRect2D rect;
    if (!vk_rect_scale(o, x, y, w, h, &rect)) return;
    VkRenderPass rp = (rect.offset.x == 0 && rect.offset.y == 0 && rect.extent.width >= o->w &&
                       rect.extent.height >= o->h) ? VK_NULL_HANDLE : vk_rect_depth_pass();
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (rp) {
        VkFramebufferCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
                                        .renderPass = rp, .attachmentCount = 1, .pAttachments = &o->im.view,
                                        .width = o->w, .height = o->h, .layers = 1 };
        if (pvkCreateFramebuffer(s_vk.device, &fci, NULL, &fb) != VK_SUCCESS) fb = VK_NULL_HANDLE;
    }
    if (!fb) {   /* whole target, or no pass: the old whole clear */
        vk_eng_clear_depth_stencil(user, depth, flags, depth_value, stencil);
        return;
    }
    if (o->clr_pending) vk_clr_resolve(depth);
    const int batched = vk_eb_active();
    if (batched ? (!s_eb_pending && vk_begin()) : vk_begin()) {
        pvkDestroyFramebuffer(s_vk.device, fb, NULL);
        return;
    }
    VkClearAttachment ca = { .aspectMask = aspect, .colorAttachment = 0 };
    ca.clearValue.depthStencil.depth = depth_value;
    ca.clearValue.depthStencil.stencil = stencil;
    vk_rect_clear_record(rp, fb, o->w, o->h, &ca, &rect);
    if (batched) {
        vk_eb_recorded();
        /* Recorded and not yet submitted: it goes once the GPU has passed it. */
        if (vk_dq_on()) vk_dq_push(fb, NULL);
        else { vk_eng_flush(); pvkDestroyFramebuffer(s_vk.device, fb, NULL); }
    } else {
        vk_submit_and_wait();
        pvkDestroyFramebuffer(s_vk.device, fb, NULL);
    }
}

static int vk_eng_ensure_indices(VkDeviceSize bytes)
{
    if (s_e2.indices.buf && s_e2.indices.size >= bytes) return 0;
    VkDeviceSize size = s_e2.indices.size ? s_e2.indices.size : 64 * 1024;
    while (size < bytes) size *= 2;
    vk_destroy_buffer(&s_e2.indices);
    if (vk_create_host_buffer(&s_e2.indices, size, VK_BUFFER_USAGE_INDEX_BUFFER_BIT)) return -1;
    return s_e2.indices.coherent ? 0 : -1;
}

/* rsx_be_sampler_desc is the registers decoded the D3D12 way; the wrap codes
 * stay the guest's 1..8, which vk_gcm_wrap already translates. */
/* PS3_ANISO=2..16 (as on Metal): anisotropic filtering on the samplers that
 * minify linearly through mipmaps -- the pitch, the stands, the players at a
 * distance. Point-sampled and unmipped textures (text, the UI, look-up tables)
 * keep the guest's filtering. Clamped to what the device reports; 0 or 1, or a
 * device without samplerAnisotropy, leaves it off. Read once. */
static float s_vk_max_aniso;
static float vk_eng_aniso(void)
{
    static float a = -1.0f;
    if (a < 0.0f) {
        const char* e = getenv("PS3_ANISO");
        int n = e && *e ? atoi(e) : 0;
        a = n <= 1 || s_vk_max_aniso < 2.0f ? 0.0f
          : (float)n > s_vk_max_aniso ? s_vk_max_aniso : (float)n;
        if (a > 0.0f) VK_LOG("anisotropic filtering %gx\n", (double)a);
    }
    return a;
}

/* VK_SAMPLER_BORDER=0: every border transparent black, as before. */
static int vk_border_on(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("VK_SAMPLER_BORDER"); on = !(e && e[0] == '0'); }
    return on;
}

static VkSampler vk_eng_sampler(const rsx_be_sampler_desc* d)
{
    u32 lo, hi;
    memcpy(&lo, &d->min_lod, 4); memcpy(&hi, &d->max_lod, 4);
    const u64 key = (u64)d->min_linear | ((u64)d->mag_linear << 1) | ((u64)d->mip_linear << 2)
                  | ((u64)d->mip_present << 3) | ((u64)(d->wrap_s & 0xF) << 4)
                  | ((u64)(d->wrap_t & 0xF) << 8) | ((u64)(d->wrap_r & 0xF) << 12)
                  | ((u64)(lo >> 16) << 16) | ((u64)(hi >> 16) << 32)
                  | ((u64)(d->border & 3u) << 56);
    for (u32 i = 0; i < s_esamp_count; i++) if (s_esamp[i].key == key) return s_esamp[i].s;
    if (s_esamp_count >= VK_ENG_SAMP_CACHE) {
        static int said;
        if (!said) { said = 1; VK_LOG("engine: sampler table full (%u); new states use linear clamp\n",
                                      (unsigned)VK_ENG_SAMP_CACHE); }
        return s_vk.sampler_linear_clamp ? s_vk.sampler_linear_clamp : s_vk.sampler;
    }
    if (s_esamp_count && (s_esamp_count & 63u) == 0u)
        VK_LOG("engine: %u sampler states\n", (unsigned)s_esamp_count);
    float min_lod = d->min_lod, max_lod = d->mip_present ? d->max_lod : d->min_lod;
    if (max_lod < min_lod) max_lod = min_lod;
    /* No mip filter: level 0, as Metal's NotMipmapped. maxLod 0 would also
     * pin the LOD at 0, where Vulkan always takes magFilter, so a minified
     * LINEAR-min / NEAREST-mag texture point-sampled. 0.25 keeps level 0
     * (NEAREST mip rounds) and lets the min filter apply. */
    if (!d->mip_present && vk_border_on()) { min_lod = 0.0f; max_lod = 0.25f; }
    VkSamplerCreateInfo sci = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = d->mag_linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
        .minFilter = d->min_linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
        .mipmapMode = d->mip_linear ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = vk_gcm_wrap(d->wrap_s), .addressModeV = vk_gcm_wrap(d->wrap_t),
        .addressModeW = vk_gcm_wrap(d->wrap_r),
        .minLod = min_lod, .maxLod = max_lod,
        .borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK };
    /* SET_TEXTURE_BORDER_COLOR as the Metal backend says it (see
     * rsx_be_sampler_desc.border). Always transparent black here made every
     * texel outside a shadow map (border 1.0, opaque white) read as fully in
     * shadow: hard-edged dark rectangles across the scene on Android. */
    if (vk_border_on()) {
        if (d->border == 3) {
            if (sci.addressModeU == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER) sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            if (sci.addressModeV == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER) sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            if (sci.addressModeW == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER) sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        }
        sci.borderColor = d->border == 2 ? VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE
                        : d->border == 1 ? VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK
                                         : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    }
    if (d->min_linear && d->mip_present && vk_eng_aniso() > 0.0f) {
        sci.anisotropyEnable = VK_TRUE;
        sci.maxAnisotropy = vk_eng_aniso();
    }
    VkSampler smp;
    if (pvkCreateSampler(s_vk.device, &sci, NULL, &smp) != VK_SUCCESS) return s_vk.sampler;
    s_esamp[s_esamp_count].key = key;
    s_esamp[s_esamp_count++].s = smp;
    return smp;
}

/* The view a bound engine handle samples through: an uploaded texture, a
 * colour target (bound directly when surface_view was not asked), or a view.
 * A unit gets a view of its own kind only -- a cube for a TextureCube unit, a
 * 2D one otherwise -- and NULL for anything else, which then samples the
 * dummy of the unit's kind. */
static VkImageView vk_eng_sample_view(u32 handle, int want_cube)
{
    if (!handle || handle >= VK_ENG_MAX_OBJ) return VK_NULL_HANDLE;
    const vk_eng_obj* o = &s_eobj[handle];
    if (o->kind != VK_ENG_TEXTURE && o->kind != VK_ENG_COLOR && o->kind != VK_ENG_VIEW)
        return VK_NULL_HANDLE;
    return ((int)o->cube == want_cube) ? o->im.view : VK_NULL_HANDLE;
}

/* What an engine draw samples on a unit with nothing bound: transparent
 * black (0,0,0,0), the Metal backend's placeholder, as a 1x1 2D texture and
 * a 1x1 cube, each made on first use. A material that reads a unit the title
 * never binds then adds nothing, as it does on Metal; the magenta "not bound"
 * colour it read before showed through as a pink cast. The fixed-function
 * path keeps its magenta s_vk.dummy. */
static const u8 s_eng_unbound_texel[4] = { 0x00, 0x00, 0x00, 0x00 };
static VkImageView vk_eng_dummy_cube_view(void)
{
    if (!vk_eng_get(s_e2.dummy_cube, VK_ENG_TEXTURE)) {
        s_e2.dummy_cube = vk_eng_texture_create(NULL, RSX_BE_FMT_R8G8B8A8, 1, 1, 1, 6,
                                                0xAAE4u, 0x85u);
        if (!s_e2.dummy_cube) return VK_NULL_HANDLE;
        for (u32 f = 0; f < 6; f++)
            vk_eng_texture_upload(NULL, s_e2.dummy_cube, f, 0, 1, 1, s_eng_unbound_texel, 4, 1);
    }
    return s_eobj[s_e2.dummy_cube].im.view;
}
static VkImageView vk_eng_dummy_3d_view(void)
{
    if (!vk_eng_get(s_e2.dummy_3d, VK_ENG_TEXTURE)) {
        s_e2.dummy_3d = vk_eng_texture_create_3d(NULL, RSX_BE_FMT_R8G8B8A8, 1, 1, 1, 1, 0xAAE4u, 0x85u);
        if (!s_e2.dummy_3d) return VK_NULL_HANDLE;
        vk_eng_texture_upload_3d(NULL, s_e2.dummy_3d, 0, 0, 1, 1, s_eng_unbound_texel, 4);
    }
    return s_eobj[s_e2.dummy_3d].im.view;
}
static VkImageView vk_eng_dummy_2d_view(void)
{
    if (!vk_eng_get(s_e2.dummy_2d, VK_ENG_TEXTURE)) {
        s_e2.dummy_2d = vk_eng_texture_create(NULL, RSX_BE_FMT_R8G8B8A8, 1, 1, 1, 1,
                                              0xAAE4u, 0x85u);
        if (!s_e2.dummy_2d) return VK_NULL_HANDLE;
        vk_eng_texture_upload(NULL, s_e2.dummy_2d, 0, 0, 1, 1, s_eng_unbound_texel, 4, 1);
    }
    return s_eobj[s_e2.dummy_2d].im.view;
}

/* ---------------------------------------------------------------------------
 * Draw batching (VK_DRAW_BATCH=1)
 *
 * Every vk_eng_draw used to submit its own command buffer and wait on a
 * fence, because the vertex, index and uniform buffers and the descriptor set
 * are single objects rewritten per draw. In God of War: Ascension's first level
 * that was 54,759 draws in 20 s at ~168 us each: the FIFO walker spent 46% of
 * its time blocked on the GPU, the RSX ring drained one draw at a time and the
 * SPU geometry jobs waited for ring space. Batched, a draw takes slices of
 * three ring buffers and a descriptor set from a pool, records into the open
 * command buffer, and only s_eb_pending grows. vk_eng_flush() submits, waits
 * once, and resets the rings and the pool; vk_begin, every object destroy, the
 * present and the engine's own submit point call it first, so all other work
 * keeps seeing everything before it complete. Between batched draws a full
 * memory barrier keeps render-to-texture ordering without tracking.
 * VK_DRAW_BATCH_MAX (default 512) caps the draws per submission.
 * Every batch ends in a fence wait on the walker thread (inFAMOUS 2 at the
 * pier on an Adreno 825: 16 a frame, 12 ms, 12 of them the 512 cap). With
 * sub-buffers the cap only bounds how many command buffers a batch may use,
 * so VK_SUB_CMDS=<n> (default 32, up to 1024) gives a batch more of them and
 * VK_DRAW_BATCH_MAX may then go up to 16384: a frame becomes a few batches,
 * and the rings (which end a batch when full) are the limit. Nothing is
 * reused before a wait, as before.
 * -------------------------------------------------------------------------*/
/* VK_EB_VB_MB / VK_EB_IB_MB / VK_EB_UB_MB (default 64 / 16 / 32): the batch
 * rings' sizes, read once. A full ring ends the batch with a submit-and-wait
 * in the middle of the frame (VK_PRESENT_PROF "batch full by"): walking in
 * inFAMOUS 2 that was ~2 a frame, ~12 ms of the RSX thread waiting. */
static u32 vk_eb_ring_mb(int which)
{
    static u32 mb[3];
    if (__builtin_expect(!mb[which], 0)) {
        static const char* const knob[3] = { "VK_EB_VB_MB", "VK_EB_IB_MB", "VK_EB_UB_MB" };
        static const u32 def[3] = { 64u, 16u, 32u };
        const char* e = getenv(knob[which]);
        long v = e && *e ? strtol(e, NULL, 10) : (long)def[which];
        if (v < (long)def[which]) v = (long)def[which];
        if (v > 512) v = 512;
        mb[which] = (u32)v;
    }
    return mb[which];
}
#define VK_EB_VB_BYTES   ((VkDeviceSize)vk_eb_ring_mb(0) << 20)
#define VK_EB_IB_BYTES   ((VkDeviceSize)vk_eb_ring_mb(1) << 20)
#define VK_EB_UB_BYTES   ((VkDeviceSize)vk_eb_ring_mb(2) << 20)
#define VK_EB_SB_BYTES   (64u << 20)   /* texture upload staging */
#define VK_EB_MAX_SETS   1024u
#define VK_EB_SUB_CMDS   32u
#define VK_EB_SUB_CMDS_MAX 1024u
#define VK_EB_MAX_DRAWS  16384u

static struct {
    int              on;            /* -1 undecided, 0 off, 1 on */
    u32              max_draws;
    u32              sub_max;       /* draws per non-blocking vkQueueSubmit (0 = off) */
    vk_buffer        vb, ib, ub, sb;
    VkDeviceSize     vb_head, ib_head, ub_head, sb_head, ub_align;
    VkDeviceSize     last_uvs, last_ups;
    int              have_uvs, have_ups;
    VkDescriptorPool pool;
    u32              sets;
    VkCommandBuffer  sub_cmds[VK_EB_SUB_CMDS_MAX];
    u32              sub_n, sub_idx, sub_draws;
    unsigned long long draws, flushes;
    /* The open frame slot's share of each ring (VK_FLUSH_NOWAIT; without it
     * the whole ring): heads run from base to end. */
    VkDeviceSize     vb_base, ib_base, ub_base, sb_base, vb_end, ib_end, sb_end;
} s_eb = { .on = -1 };

/* ---- inf2_work/rsxcpu: the walker and the GPU side by side -------------------
 * A full ring is a flush, and a flush waits for the GPU (the rings rewind).
 * Every draw took a whole vertex-constant block (8224 bytes) of the uniform
 * ring, so the 32 MB ring filled every ~4000 draws: at inFAMOUS 2's pier that
 * is two flushes a frame plus the one at present, and the walker sat out all
 * of the GPU time of its own batches (12.6 ms of fence waits a frame for
 * 11.4 ms of GPU work; tablet, VK_PRESENT_PROF). The remedy is the sub-buffer
 * submit that exists for another reason (VK_SUB_BATCH_MAX: end and submit the
 * command buffer every N draws WITHOUT a fence wait, rings not rewound), which
 * needs the rings to hold a whole frame.
 *
 * VK_EB_UB_PACK=1 (off unless set): a draw's slice of the uniform ring is
 *   placed so that only the bytes it WRITES are its own -- the constant rows
 *   the program reads and the viewport rows after the last constant -- and
 *   the never-read rest of its 8 KB block overlaps its neighbours. About
 *   four times as many draws fit (a frame, in the 32 MB ring). The program
 *   reads the same bytes as before: the ranged upload already leaves every
 *   other row of the slice as it finds it.
 * VK_SUB_AB=1 with PS3RECOMP_AB_PERIOD: the "off" half runs as the defaults
 *   do -- no sub-buffer submits, a 32 MB uniform ring, no packing -- so one
 *   run compares the two. The half is sampled when a batch starts empty. */
static int s_rcb_phase = 1;
static int vk_rcb_ab(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("VK_SUB_AB"); on = (e && *e == '1') ? 1 : 0; }
    return on;
}
static void vk_rcb_sample(void) { s_rcb_phase = vk_rcb_ab() ? rsx_ab_on() : 1; }
static int vk_ub_pack_on(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("VK_EB_UB_PACK"); on = (e && *e == '1') ? 1 : 0;
                  if (on) VK_LOG("draw batching: uniform ring slices packed (VK_EB_UB_PACK)\n"); }
    return on && s_rcb_phase;
}
/* The packed ring's state: everything below `c` may hold rows; `q` are the
 * tails written ahead of it (ascending); `prev` is the last block start. */
#define VK_UBP_Q 48u
typedef struct { VkDeviceSize c, prev; int have_prev; u32 qh, qn; VkDeviceSize q[VK_UBP_Q]; } vk_ubp;
static vk_ubp s_ubp;
/* Place a block of `span` bytes of which [a, b) and, when tb, [tail_at,
 * tail_at + tb) are written. Returns its start or (VkDeviceSize)-1 when the
 * ring (lim) is full; *st is advanced only on success. */
static VkDeviceSize vk_ubp_take(vk_ubp* st, VkDeviceSize lim, VkDeviceSize span, VkDeviceSize a, VkDeviceSize b,
                                VkDeviceSize tail_at, VkDeviceSize tb, VkDeviceSize align)
{
    const VkDeviceSize TB = 64u;                       /* a tail's footprint (tb <= 64) */
    if (align < TB) align = TB;
    VkDeviceSize u = st->c > a ? (st->c - a + align - 1u) / align * align : 0u;
    if (tb && st->have_prev && u < st->prev + align) u = st->prev + align;   /* tails strictly ascending */
    u32 qh = st->qh, qn = st->qn;
    if (tb && qn == VK_UBP_Q) {                        /* no room to remember another: start above them all */
        const VkDeviceSize top = st->q[(qh + qn - 1u) % VK_UBP_Q] + TB;
        if (u + a < top) u = (top - a + align - 1u) / align * align;
    }
    for (u32 i = 0; i < qn; i++) {
        const VkDeviceSize t = st->q[(qh + i) % VK_UBP_Q];
        if (t + TB <= u + a) continue;                 /* below the rows: dead for every later block too */
        if (t >= u + b) break;                         /* above them, and so are the rest */
        u = (t + TB - a + align - 1u) / align * align; /* in the way: the rows go above it */
    }
    if (u + span > lim) return (VkDeviceSize)-1;
    while (qn && st->q[qh] + TB <= u + a) { qh = (qh + 1u) % VK_UBP_Q; qn--; }
    if (tb) { st->q[(qh + qn) % VK_UBP_Q] = u + tail_at; qn++; st->prev = u; st->have_prev = 1; }
    st->qh = qh; st->qn = qn;
    st->c = u + b;
    return u;
}

/* Persistent descriptor-set cache (VK_DESC_CACHE, default on, !s_ebs_on):
 * UBO bindings use UNIFORM_BUFFER_DYNAMIC so sets depend only on the bound
 * texture image views and samplers. Pre-allocated pools for both non-cube
 * (s_g.set_layout) and cube-split (s_e2.split_layout) pipelines eliminate both
 * per-draw vkAllocateDescriptorSets and ~95%+ of vkUpdateDescriptorSets. */
#define VK_DC_SETS    2048u
#define VK_DC_HT_SIZE 8192u
#define VK_DC_HT_MASK (VK_DC_HT_SIZE - 1u)
typedef struct {
    u32         cube_mask;
    u32         _pad;
    VkImageView view[RSX_MAX_TEXTURES];
    VkSampler   smp[RSX_MAX_TEXTURES];
} vk_dc_key;
typedef struct {
    u64             hash;
    u32             gen;            /* == s_dc.gen when occupied */
    u32             _pad;
    VkDescriptorSet set;
    vk_dc_key       key;
} vk_dc_entry;
static struct {
    int              on;            /* -1 undecided, 0 off, 1 on */
    VkDescriptorPool norm_pool, split_pool;
    VkDescriptorSet  norm_sets[VK_DC_SETS], split_sets[VK_DC_SETS];
    u32              norm_cap, norm_used;
    u32              split_cap, split_used;
    vk_dc_entry      ht[VK_DC_HT_SIZE];
    u32              ht_count;
    u32              gen;
    int              need_reset;
    unsigned long long hits, misses, resets, evicted;
} s_dc = { .on = -1 };
/* VK_DC_BLOOM (on unless 0; 0 = the plain scan): the view bits of each live
 * entry's key, by slot (rsx_vk_dc_bloom.h). 0 for a slot that is free, stale
 * or evicted. Kept up to date whatever the knob says; only the eviction scan
 * reads it. */
static u64 s_dc_bloom[VK_DC_HT_SIZE];
static u64 vk_dc_bloom_of(const VkImageView* v, u32 n)
{
    u64 b = 0;
    for (u32 i = 0; i < n; i++) b |= vk_dc_view_bits((u64)(uintptr_t)v[i]);
    return b;
}

static void vk_dc_clear_ht(void)
{
    if (!s_dc.ht_count && s_dc.gen != 0) return;
    s_dc.ht_count = 0;
    memset(s_dc_bloom, 0, sizeof s_dc_bloom);
    if (++s_dc.gen == 0) {
        memset(s_dc.ht, 0, sizeof s_dc.ht);
        s_dc.gen = 1;
    }
}

static void vk_dc_reset_all(void)
{
    vk_dc_clear_ht();
    s_dc.norm_used = 0;
    s_dc.split_used = 0;
    s_dc.need_reset = 0;
    s_dc.resets++;
}

static void vk_dc_invalidate(int gpu_idle)
{
    if (s_dc.on != 1) return;
    vk_dc_clear_ht();
    if (gpu_idle) {
        s_dc.norm_used = 0;
        s_dc.split_used = 0;
        s_dc.need_reset = 0;
        s_dc.resets++;
    } else {
        /* Never overwrite descriptor sets already bound in the open batch;
         * only reset the bump cursors after vk_eng_flush() waits on the GPU. */
        s_dc.need_reset = 1;
    }
}

/* A destroyed view kills only the cached sets that name it (VK_DC_EVICT,
 * default 1; =0 empties the whole cache as before; the Resistance port's
 * fix). Wiping the cache on every release left about one draw in ten
 * writing a fresh set where a cached one would have served. A dead entry
 * keeps its slot with hash 0, which no lookup matches (the lookup never
 * makes 0), so probe chains through it stay intact; its set comes back at
 * the next full reset. The handles are compared after the destroy: a
 * reused handle value can at worst evict a live entry, a miss, never a
 * stale hit. */
static int vk_dc_cmp_view(const void* a, const void* b)
{
    const uintptr_t x = (uintptr_t)*(const VkImageView*)a, y = (uintptr_t)*(const VkImageView*)b;
    return x < y ? -1 : x > y;
}
static void vk_dc_evict_views(VkImageView* views, unsigned n, int gpu_idle)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("VK_DC_EVICT"); on = !(e && e[0] == '0'); }
    if (s_dc.on != 1 || !n) return;
    if (!on || n > 64u) { vk_dc_invalidate(gpu_idle); return; }
    if (!s_dc.ht_count) return;
    if (n > 1u) qsort(views, n, sizeof *views, vk_dc_cmp_view);
    u32 killed = 0;
    static int bloom = -1;
    if (bloom < 0) { const char* e = getenv("VK_DC_BLOOM"); bloom = !(e && e[0] == '0'); }
    /* An entry naming one of these views has that view's bits: skipping the
     * slots that share none skips only entries the scan would not evict. */
    const u64 dying = bloom ? vk_dc_bloom_of(views, n) : 0;
    for (u32 i = 0; i < VK_DC_HT_SIZE; i++) {
        if (bloom && !(s_dc_bloom[i] & dying)) continue;
        vk_dc_entry* e = &s_dc.ht[i];
        if (e->gen != s_dc.gen || !e->hash) continue;
        for (u32 u = 0; u < RSX_MAX_TEXTURES; u++) {
            if (bsearch(&e->key.view[u], views, n, sizeof *views, vk_dc_cmp_view)) {
                e->hash = 0; killed++;
                s_dc_bloom[i] = 0;
                break;
            }
        }
    }
    s_dc.evicted += killed;
}

static int s_ebs_on;

static int vk_dc_ensure_pool(int split)
{
    if (s_dc.on < 0) {
        const char* e = getenv("VK_DESC_CACHE");
        s_dc.on = !(e && e[0] == '0');
    }
    if (!s_dc.on || s_ebs_on) return 0;
    if (!split) {
        if (s_dc.norm_cap) return 1;
    } else {
        if (s_dc.split_cap) return 1;
    }
    if (!vk_eng_tex_layout(split)) return 0;
    VkDescriptorPoolSize ps[3] = {
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 2u * VK_DC_SETS },
        { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, RSX_MAX_TEXTURES * VK_DC_SETS },
        { VK_DESCRIPTOR_TYPE_SAMPLER, RSX_MAX_TEXTURES * VK_DC_SETS },
    };
    VkDescriptorPoolCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = VK_DC_SETS, .poolSizeCount = 3, .pPoolSizes = ps,
    };
    VkDescriptorPool pool = VK_NULL_HANDLE;
    if (pvkCreateDescriptorPool(s_vk.device, &pci, NULL, &pool) != VK_SUCCESS)
        return 0;
    VkDescriptorSetLayout lay = vk_eng_tex_layout(split);
    VkDescriptorSetLayout lays[VK_DC_SETS];
    for (u32 i = 0; i < VK_DC_SETS; i++) lays[i] = lay;
    VkDescriptorSetAllocateInfo dai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = pool, .descriptorSetCount = VK_DC_SETS, .pSetLayouts = lays,
    };
    VkDescriptorSet* dst = split ? s_dc.split_sets : s_dc.norm_sets;
    if (pvkAllocateDescriptorSets(s_vk.device, &dai, dst) != VK_SUCCESS) {
        pvkDestroyDescriptorPool(s_vk.device, pool, NULL);
        return 0;
    }
    if (split) { s_dc.split_pool = pool; s_dc.split_cap = VK_DC_SETS; s_dc.split_used = 0; }
    else       { s_dc.norm_pool  = pool; s_dc.norm_cap  = VK_DC_SETS; s_dc.norm_used  = 0; }
    return 1;
}

/* Two batch slots (VK_DRAW_BATCH_ASYNC=1, off by default: with it on, PES 2013
 * at 4K internal lost parts of players' kits in about half the matches --
 * another team's colours on the sleeves, black or see-through torsos -- and in
 * none of four with it and PES_SPLIT_PRESENT off. Nothing the guest reads
 * depends on GPU completion other than the synchronous read-backs, so this
 * likely exposes a timing race elsewhere rather than causing one.)
 * A flush used to submit and wait, because the rings, the descriptor pool and
 * the command buffer were reused right after it: the FIFO thread then sat out
 * every batch's GPU time, the whole frame's at a raised internal resolution.
 * Now each slot has its own rings, pool, command buffer and fence; a flush
 * submits the open slot and moves to the other, waiting only for that one's
 * previous batch. The GPU order is unchanged (one queue, a full barrier ahead
 * of every batched command and every one-off operation), and whatever destroys
 * an object first waits for both slots (vk_eb_wait_inflight). s_eb and
 * s_vk.cmd / s_vk.fence always hold the open slot's. */
static struct {
    VkCommandBuffer  cmd;
    VkFence          fence;
    vk_buffer        vb, ib, ub, sb;
    VkDescriptorPool pool;
    int              busy;          /* submitted, not yet waited for */
} s_ebs[2];
static int s_ebs_cur, s_ebs_on;

static int vk_dq_on(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("VK_DEFER_DESTROY"); on = !(e && e[0] == '0'); }
    return on && !s_ebs_on;
}

/* ---- VK_FLUSH_NOWAIT: frame slots ------------------------------------------
 * The flush at the end of every frame waited for the GPU (vk_submit_and_wait)
 * because the next batch rewinds the rings and the descriptor pool and reuses
 * the command buffers: inFAMOUS 2 walking on the tablet, 9.5 ms a frame of the
 * RSX thread waiting while the GPU had only 12-14 ms of work, most of it
 * started at that flush. VK_FLUSH_NOWAIT=1 gives each ring VK_FLUSH_SLOTS
 * (2..4, default 2) slots -- the same VkBuffers, slots x the size, slot k at
 * k x size -- and each slot its own descriptor pool, command buffers and
 * fence. A flush that only ends a batch (the frame's end, a full ring / pool /
 * draw count, the end of the sub-buffer chain: vk_eng_flush_cap) submits the
 * open slot with its fence and moves to the next slot, waiting only for that
 * slot's previous batch. Unlike VK_DRAW_BATCH_ASYNC the descriptor cache, the
 * sub-buffers and deferred destruction stay on: the buffers keep their
 * handles, so the cached sets (which name the uniform ring) stay valid.
 *
 * Every other flush (vk_eng_flush) still leaves the GPU idle, and so does any
 * vk_submit_and_wait (one queue: its fence covers all earlier submissions).
 * What destroys or reuses an object first waits for the slots
 * (vk_eb_wait_inflight); deferred destructions and freed vertex-pool ranges
 * are tagged with the next submission's number and go once it has completed.
 * GPU order is unchanged: one queue, and every batched command starts behind
 * a full barrier when its command buffer is new. Read-backs all submit and
 * wait. With PS3RECOMP_AB_PERIOD the off half (rsx_ab_new_on) flushes and
 * waits as before; VK_FLUSH_NOWAIT=2 stays on in both halves (to A/B
 * another switch on top of it). */
#define VK_EBF_MAX 4u
static struct {
    int on;                                /* 1: frame slots in use (vk_eb_on) */
    int fixed;                             /* VK_FLUSH_NOWAIT=2: on in both A/B halves */
    u32 n, cur, inflight;
    struct {
        VkFence          fence;
        VkDescriptorPool pool;
        u32              sets;             /* sets taken from `pool` by its batch */
        int              busy, ts;
        unsigned         seq;              /* its submission's number (s_sub_seq) */
        VkCommandBuffer  cmds[VK_EB_SUB_CMDS_MAX];
    } s[VK_EBF_MAX];
    unsigned nowait, waited, slot_waits;   /* VK_PRESENT_PROF, per period */
    double slot_wait_ms;
} s_ebf;
static int vk_ebf_on(void) { return s_ebf.on == 1; }
static int vk_ebf_busy(void) { return s_ebf.inflight != 0; }
static struct { int line; unsigned n; } s_pp_isites[16];
static void vk_pp_isite(int line)
{
    for (int i = 0; i < 16; i++) {
        if (s_pp_isites[i].line == line) { s_pp_isites[i].n++; return; }
        if (!s_pp_isites[i].line) { s_pp_isites[i].line = line; s_pp_isites[i].n = 1; return; }
    }
}
/* Slot k's batch has completed: its GPU time, and the slot is free. */
static void vk_ebf_retire(u32 k)
{
    if (!s_ebf.s[k].busy) return;
    if (s_ebf.s[k].ts && s_ts.ok == 1) {
        uint64_t q[2];
        if (pvkGetQueryPoolResults(s_vk.device, s_ts.pool, 2u * k, 2, sizeof q, q, sizeof q[0],
                                   VK_QUERY_RESULT_64_BIT) == VK_SUCCESS && q[1] >= q[0])
            s_ts.gpu_ms += (double)(q[1] - q[0]) * s_ts.ns_per_tick / 1e6;
    }
    s_ebf.s[k].busy = 0; s_ebf.s[k].ts = 0;
    s_ebf.inflight--;
}
/* Slot k's fence has signalled: it and every slot submitted before it are done. */
static void vk_ebf_done_through(u32 k)
{
    const unsigned q = s_ebf.s[k].seq;
    for (u32 j = 0; j < s_ebf.n; j++)
        if (s_ebf.s[j].busy && (int)(s_ebf.s[j].seq - q) <= 0) vk_ebf_retire(j);
    if ((int)(q - s_sync_serial) > 0) s_sync_serial = q;
}
static void vk_ebf_wait_slot(u32 k, int line)
{
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    vk_wait_fence_ft(&s_ebf.s[k].fence, 2, line);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double ms = (double)(t1.tv_sec - t0.tv_sec) * 1000.0 + (double)(t1.tv_nsec - t0.tv_nsec) / 1e6;
    s_pp_fence_ms += ms;
    s_ebf.slot_wait_ms += ms;
    s_ebf.slot_waits++;
    vk_ebf_done_through(k);
}
static void vk_ebf_all_done(void)
{
    for (u32 j = 0; s_ebf.inflight && j < s_ebf.n; j++) vk_ebf_retire(j);
}
static void vk_ebf_poll(void)
{
    for (u32 j = 0; s_ebf.inflight && j < s_ebf.n; j++)
        if (s_ebf.s[j].busy && pvkGetFenceStatus(s_vk.device, s_ebf.s[j].fence) == VK_SUCCESS)
            vk_ebf_done_through(j);
}
/* The newest slot in flight (its fence covers the others). */
static void vk_ebf_wait_all(int line)
{
    int best = -1;
    for (u32 j = 0; j < s_ebf.n; j++)
        if (s_ebf.s[j].busy && (best < 0 || (int)(s_ebf.s[j].seq - s_ebf.s[best].seq) > 0)) best = (int)j;
    if (best >= 0) vk_ebf_wait_slot((u32)best, line);
}

/* VK_PRESENT_PROF: the frame slots' line, per frame over `n` presents. */
static void vk_ebf_pp_note(u32 n)
{
    if (s_ebf.on != 1 || !n) return;
    char buf[256]; int o = 0;
    for (int i = 0; i < 16 && s_pp_isites[i].line && o < 200; i++)
        o += snprintf(buf + o, sizeof buf - (size_t)o, " %d:%.2f", s_pp_isites[i].line,
                      (double)s_pp_isites[i].n / n);
    buf[o < (int)sizeof buf ? o : (int)sizeof buf - 1] = 0;
    VK_LOG("present profile: frame slots (%u): %.2f no-wait flushes, %.2f waited flushes, %.2f slot waits "
           "(%.2f ms) a frame; deferred destroys queued %u, %.2f a frame kept for a present; in-flight waits by line:%s\n",
           s_ebf.n, (double)s_ebf.nowait / n, (double)s_ebf.waited / n, (double)s_ebf.slot_waits / n,
           s_ebf.slot_wait_ms / n, s_dq_n, (double)s_dq_kept_present / n, buf);
    s_dq_kept_present = 0;
    memset(s_pp_isites, 0, sizeof s_pp_isites);
    s_ebf.nowait = s_ebf.waited = s_ebf.slot_waits = 0; s_ebf.slot_wait_ms = 0.0;
}

static void vk_eb_wait_inflight_at(int line)
{
    if (s_ebf.inflight) {
        s_pp_inflight_waits++;
        if (vk_pp_on()) vk_pp_isite(line);
        vk_ebf_wait_all(line);
    }
    if (!s_ebs_on) return;
    for (int i = 0; i < 2; i++)
        if (s_ebs[i].busy) {
            s_pp_inflight_waits++;
            vk_wait_fence_ft(&s_ebs[i].fence, 2, __LINE__);
            s_ebs[i].busy = 0;
        }
}

/* The heads at the open slot's start (the whole ring without slots). */
static void vk_eb_heads_reset(void)
{
    const VkDeviceSize k = s_ebf.on == 1 ? (VkDeviceSize)s_ebf.cur : 0u;
    s_eb.vb_base = k * VK_EB_VB_BYTES; s_eb.vb_end = s_eb.vb_base + VK_EB_VB_BYTES;
    s_eb.ib_base = k * VK_EB_IB_BYTES; s_eb.ib_end = s_eb.ib_base + VK_EB_IB_BYTES;
    s_eb.ub_base = k * VK_EB_UB_BYTES;
    s_eb.sb_base = k * VK_EB_SB_BYTES; s_eb.sb_end = s_eb.sb_base + VK_EB_SB_BYTES;
    s_eb.vb_head = s_eb.vb_base; s_eb.ib_head = s_eb.ib_base;
    s_eb.ub_head = s_eb.ub_base; s_eb.sb_head = s_eb.sb_base;
    s_eb.have_uvs = s_eb.have_ups = 0;
    memset(&s_ubp, 0, sizeof s_ubp);
    s_ubp.c = s_eb.ub_base;
}

/* Make slot k the open one; its previous batch has completed. */
static void vk_ebf_enter(u32 k)
{
    s_ebf.cur = k;
    s_ebf_qbase = 2u * k;
    s_vk.fence = s_ebf.s[k].fence;
    if (s_eb.sub_n) {
        memcpy(s_eb.sub_cmds, s_ebf.s[k].cmds, s_eb.sub_n * sizeof s_eb.sub_cmds[0]);
        s_eb.sub_idx = 0; s_eb.sub_draws = 0;
    }
    s_vk.cmd = s_ebf.s[k].cmds[0];
    s_eb.pool = s_ebf.s[k].pool;
    if (s_ebf.s[k].sets) { pvkResetDescriptorPool(s_vk.device, s_ebf.s[k].pool, 0); s_ebf.s[k].sets = 0; }
    s_eb.sets = 0;
    vk_eb_heads_reset();
}

/* Slots 1..n-1 next to slot 0, which is s_vk's command buffer(s) and fence
 * and s_eb's pool; the rings were made n slots long. 0 on failure (no slots). */
static int vk_ebf_init(u32 n)
{
    const u32 m = s_eb.sub_n ? s_eb.sub_n : 1u;
    VkDescriptorPoolSize ps[3] = {
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 2 * VK_EB_MAX_SETS },
        { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, RSX_MAX_TEXTURES * VK_EB_MAX_SETS },
        { VK_DESCRIPTOR_TYPE_SAMPLER, RSX_MAX_TEXTURES * VK_EB_MAX_SETS },
    };
    VkDescriptorPoolCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                       .maxSets = VK_EB_MAX_SETS, .poolSizeCount = 3, .pPoolSizes = ps };
    VkCommandBufferAllocateInfo cai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                        .commandPool = s_vk.pool,
                                        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                        .commandBufferCount = m };
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    memset(&s_ebf, 0, sizeof s_ebf);
    s_ebf.s[0].fence = s_vk.fence;
    s_ebf.s[0].pool = s_eb.pool;
    if (s_eb.sub_n) memcpy(s_ebf.s[0].cmds, s_eb.sub_cmds, m * sizeof s_eb.sub_cmds[0]);
    else s_ebf.s[0].cmds[0] = s_vk.cmd;
    u32 k = 1;
    for (; k < n; k++) {
        if (pvkCreateDescriptorPool(s_vk.device, &pci, NULL, &s_ebf.s[k].pool) != VK_SUCCESS) break;
        if (pvkAllocateCommandBuffers(s_vk.device, &cai, s_ebf.s[k].cmds) != VK_SUCCESS) {
            pvkDestroyDescriptorPool(s_vk.device, s_ebf.s[k].pool, NULL); break;
        }
        if (pvkCreateFence(s_vk.device, &fci, NULL, &s_ebf.s[k].fence) != VK_SUCCESS) {
            pvkFreeCommandBuffers(s_vk.device, s_vk.pool, m, s_ebf.s[k].cmds);
            pvkDestroyDescriptorPool(s_vk.device, s_ebf.s[k].pool, NULL); break;
        }
    }
    if (k < n) {
        for (u32 j = 1; j < k; j++) {
            pvkFreeCommandBuffers(s_vk.device, s_vk.pool, m, s_ebf.s[j].cmds);
            pvkDestroyDescriptorPool(s_vk.device, s_ebf.s[j].pool, NULL);
            pvkDestroyFence(s_vk.device, s_ebf.s[j].fence, NULL);
        }
        memset(&s_ebf, 0, sizeof s_ebf);
        VK_LOG("draw batching: no frame slots (VK_FLUSH_NOWAIT), the frame-end flush waits for the GPU\n");
        return 0;
    }
    s_ebf.n = n; s_ebf.cur = 0; s_ebf.on = 1;
    s_ebf_qbase = 0;
    VK_LOG("draw batching: %u frame slots, a batch-end flush does not wait for the GPU (VK_FLUSH_NOWAIT)\n", n);
    return 1;
}

/* Shutdown: everything waited for, slot 0's handles back in s_vk / s_eb. */
static void vk_ebf_release(void)
{
    if (s_ebf.on != 1) return;
    vk_ebf_wait_all(__LINE__);
    if (s_eb.sub_n) memcpy(s_eb.sub_cmds, s_ebf.s[0].cmds, s_eb.sub_n * sizeof s_eb.sub_cmds[0]);
    s_vk.cmd = s_ebf.s[0].cmds[0];
    s_vk.fence = s_ebf.s[0].fence;
    s_eb.pool = s_ebf.s[0].pool;
    const u32 m = s_eb.sub_n ? s_eb.sub_n : 1u;
    for (u32 j = 1; j < s_ebf.n; j++) {
        if (s_ebf.s[j].cmds[0]) pvkFreeCommandBuffers(s_vk.device, s_vk.pool, m, s_ebf.s[j].cmds);
        if (s_ebf.s[j].pool) pvkDestroyDescriptorPool(s_vk.device, s_ebf.s[j].pool, NULL);
        if (s_ebf.s[j].fence) pvkDestroyFence(s_vk.device, s_ebf.s[j].fence, NULL);
    }
    memset(&s_ebf, 0, sizeof s_ebf);
    s_ebf_qbase = 0;
}

/* The second slot, after vk_eb_on made the first from s_eb and s_vk. */
static void vk_ebs_init(void)
{
    const char* e = getenv("VK_DRAW_BATCH_ASYNC");
    if (!(e && e[0] == '1')) return;
    s_ebs[0].cmd = s_vk.cmd; s_ebs[0].fence = s_vk.fence;
    s_ebs[0].vb = s_eb.vb; s_ebs[0].ib = s_eb.ib; s_ebs[0].ub = s_eb.ub; s_ebs[0].sb = s_eb.sb;
    s_ebs[0].pool = s_eb.pool;
    VkDescriptorPoolSize ps[3] = {
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 2 * VK_EB_MAX_SETS },
        { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, RSX_MAX_TEXTURES * VK_EB_MAX_SETS },
        { VK_DESCRIPTOR_TYPE_SAMPLER, RSX_MAX_TEXTURES * VK_EB_MAX_SETS },
    };
    VkDescriptorPoolCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                       .maxSets = VK_EB_MAX_SETS, .poolSizeCount = 3, .pPoolSizes = ps };
    VkCommandBufferAllocateInfo cai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                        .commandPool = s_vk.pool,
                                        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                        .commandBufferCount = 1 };
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vk_create_host_buffer(&s_ebs[1].vb, VK_EB_VB_BYTES, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT) || !s_ebs[1].vb.coherent ||
        vk_create_host_buffer(&s_ebs[1].ib, VK_EB_IB_BYTES, VK_BUFFER_USAGE_INDEX_BUFFER_BIT) || !s_ebs[1].ib.coherent ||
        vk_create_host_buffer(&s_ebs[1].ub, VK_EB_UB_BYTES, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) || !s_ebs[1].ub.coherent ||
        vk_create_host_buffer(&s_ebs[1].sb, VK_EB_SB_BYTES, VK_BUFFER_USAGE_TRANSFER_SRC_BIT) || !s_ebs[1].sb.coherent ||
        pvkCreateDescriptorPool(s_vk.device, &pci, NULL, &s_ebs[1].pool) != VK_SUCCESS ||
        pvkAllocateCommandBuffers(s_vk.device, &cai, &s_ebs[1].cmd) != VK_SUCCESS ||
        pvkCreateFence(s_vk.device, &fci, NULL, &s_ebs[1].fence) != VK_SUCCESS) {
        VK_LOG("draw batching: no second slot, flushes wait for the GPU\n");
        vk_destroy_buffer(&s_ebs[1].vb); vk_destroy_buffer(&s_ebs[1].ib);
        vk_destroy_buffer(&s_ebs[1].ub); vk_destroy_buffer(&s_ebs[1].sb);
        if (s_ebs[1].pool) pvkDestroyDescriptorPool(s_vk.device, s_ebs[1].pool, NULL);
        if (s_ebs[1].fence) pvkDestroyFence(s_vk.device, s_ebs[1].fence, NULL);
        memset(&s_ebs, 0, sizeof s_ebs);
        return;
    }
    s_ebs_cur = 0;
    s_ebs_on = 1;
    VK_LOG("draw batching: two slots, flushes do not wait for the GPU\n");
}

static int vk_eb_on(void)
{
    if (s_eb.on >= 0) return s_eb.on;
    const char* e = getenv("VK_DRAW_BATCH");
    s_eb.on = 0;
    if (!e || *e != '1' || !s_g.on) return 0;
    const char* m = getenv("VK_DRAW_BATCH_MAX");
    s_eb.max_draws = m && atoi(m) > 0 ? (u32)atoi(m) : 512u;
    /* Past VK_EB_MAX_SETS only with VK_SUB_CMDS asking for more command
     * buffers: the pool of that many sets then serves the draws the
     * descriptor cache misses, and running out of it ends the batch. */
    const char* sc = getenv("VK_SUB_CMDS");
    u32 sub_cmds = sc && atoi(sc) > 0 ? (u32)atoi(sc) : VK_EB_SUB_CMDS;
    if (sub_cmds < 2u) sub_cmds = 2u;
    if (sub_cmds > VK_EB_SUB_CMDS_MAX) sub_cmds = VK_EB_SUB_CMDS_MAX;
    const u32 max_cap = sub_cmds > VK_EB_SUB_CMDS ? VK_EB_MAX_DRAWS : VK_EB_MAX_SETS;
    if (s_eb.max_draws > max_cap) s_eb.max_draws = max_cap;
    VkPhysicalDeviceProperties p;
    pvkGetPhysicalDeviceProperties(s_vk.phys, &p);
    s_eb.ub_align = p.limits.minUniformBufferOffsetAlignment ? p.limits.minUniformBufferOffsetAlignment : 256;
    VkDescriptorPoolSize ps[3] = {
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 2 * VK_EB_MAX_SETS },
        { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, RSX_MAX_TEXTURES * VK_EB_MAX_SETS },
        { VK_DESCRIPTOR_TYPE_SAMPLER, RSX_MAX_TEXTURES * VK_EB_MAX_SETS },
    };
    VkDescriptorPoolCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                       .maxSets = VK_EB_MAX_SETS, .poolSizeCount = 3, .pPoolSizes = ps };
    /* VK_FLUSH_NOWAIT=1: VK_FLUSH_SLOTS frame slots per ring (not with
     * VK_DRAW_BATCH_ASYNC, which has slots of its own). */
    u32 nslots = 1;
    {
        const char* fe = getenv("VK_FLUSH_NOWAIT");
        const char* ae = getenv("VK_DRAW_BATCH_ASYNC");
        if (fe && (fe[0] == '1' || fe[0] == '2') && !(ae && ae[0] == '1')) {
            const char* ns = getenv("VK_FLUSH_SLOTS");
            const int v = ns && *ns ? atoi(ns) : 2;
            nslots = v < 2 ? 2u : v > (int)VK_EBF_MAX ? VK_EBF_MAX : (u32)v;
        }
    }
    /* Slots x the rings; without the memory for that, one slot (no
     * VK_FLUSH_NOWAIT). A ring counts only when it was made, mapped and is
     * coherent; anything short of that is undone before trying again or
     * staying off. */
    int ok = 0;
    for (;;) {
        ok = vk_create_host_buffer(&s_eb.vb, VK_EB_VB_BYTES * nslots, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT) == 0 &&
             s_eb.vb.coherent && s_eb.vb.ptr &&
             vk_create_host_buffer(&s_eb.ib, VK_EB_IB_BYTES * nslots, VK_BUFFER_USAGE_INDEX_BUFFER_BIT) == 0 &&
             s_eb.ib.coherent && s_eb.ib.ptr &&
             vk_create_host_buffer(&s_eb.ub, VK_EB_UB_BYTES * nslots, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) == 0 &&
             s_eb.ub.coherent && s_eb.ub.ptr &&
             vk_create_host_buffer(&s_eb.sb, VK_EB_SB_BYTES * nslots, VK_BUFFER_USAGE_TRANSFER_SRC_BIT) == 0 &&
             s_eb.sb.coherent && s_eb.sb.ptr;
        /* VK_FLUSH_FAILTEST=1: fault injection, the slot rings count as not
         * made, to check the fallback to one slot. */
        if (ok && nslots > 1) { const char* ft = getenv("VK_FLUSH_FAILTEST"); if (ft && ft[0] == '1') ok = 0; }
        if (ok || nslots == 1) break;
        vk_destroy_buffer(&s_eb.vb); vk_destroy_buffer(&s_eb.ib);
        vk_destroy_buffer(&s_eb.ub); vk_destroy_buffer(&s_eb.sb);
        VK_LOG("draw batching: no memory for %u frame slots, one (VK_FLUSH_NOWAIT off)\n", nslots);
        nslots = 1;
    }
    if (!ok || pvkCreateDescriptorPool(s_vk.device, &pci, NULL, &s_eb.pool) != VK_SUCCESS) {
        vk_destroy_buffer(&s_eb.vb); vk_destroy_buffer(&s_eb.ib);
        vk_destroy_buffer(&s_eb.ub); vk_destroy_buffer(&s_eb.sb);
        VK_LOG("draw batching: no host-coherent ring memory, staying off\n");
        return 0;
    }
    VK_LOG("draw batching: on (up to %u draws per submission)\n", s_eb.max_draws);
    s_eb.on = 1;
    vk_ebs_init();
    /* Sub-submit command-buffer chain (VK_SUB_BATCH_MAX, default 32 on Qualcomm
     * Adreno, 0 elsewhere): on Adreno 825, submitting >=128 draws in a single
     * command buffer on wide targets (Resistance's 2560x720 scene) triggers a
     * GMEM depth-bin duplication bug across x >= 1280 (white silhouettes +
     * cliff mosaic), even when split across multiple render passes inside the
     * same command buffer. Submitting a separate command buffer every 32 draws
     * WITHOUT waiting on a fence keeps each vkQueueSubmit <= 32 draws (100%
     * clean) while keeping only one fence wait per 512-draw batch and letting
     * the GPU start executing early chunks while the CPU records later ones. */
    if (!s_ebs_on) {
        const char* sm = getenv("VK_SUB_BATCH_MAX");
        u32 sub_max = 0;
        if (sm && *sm) {
            int v = atoi(sm);
            sub_max = v > 0 ? (u32)v : 0u;
        } else if (p.vendorID == 0x5143u) {
            sub_max = 32u;                              /* Qualcomm Adreno */
        }
        if (sub_max > 0 && sub_max < s_eb.max_draws) {
            s_eb.sub_cmds[0] = s_vk.cmd;
            VkCommandBufferAllocateInfo cai = {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                .commandPool = s_vk.pool,
                .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                .commandBufferCount = sub_cmds - 1u,
            };
            if (pvkAllocateCommandBuffers(s_vk.device, &cai, &s_eb.sub_cmds[1]) == VK_SUCCESS) {
                s_eb.sub_n = sub_cmds;
                s_eb.sub_idx = 0;
                s_eb.sub_draws = 0;
                s_eb.sub_max = sub_max;
                VK_LOG("draw batching: sub-submit every %u draws (%u command buffers, no mid-batch fence wait)\n",
                       s_eb.sub_max, s_eb.sub_n);
            }
        }
    }
    if (nslots > 1 && !s_ebs_on && vk_ebf_init(nslots)) {
        const char* fe = getenv("VK_FLUSH_NOWAIT");
        s_ebf.fixed = fe && fe[0] == '2';
    }
    vk_eb_heads_reset();
    return 1;
}

/* End and submit the active sub-buffer without waiting on a fence, then open
 * the next sub-buffer in the chain. All rings and descriptors stay live until
 * vk_eng_flush() waits on the final submission's fence. */
static void vk_eb_sub_submit(void)
{
    if (!s_eb.sub_n || s_ebs_on) return;
    if (s_eb.sub_idx + 1u >= s_eb.sub_n) {
        vk_eng_flush_cap();
        return;
    }
    if (pvkEndCommandBuffer(s_vk.cmd) != VK_SUCCESS) {
        vk_eng_flush();
        return;
    }
    if (vk_sq_enabled()) {
        vk_sq_push(s_vk.cmd);
    } else {
        VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                            .commandBufferCount = 1, .pCommandBuffers = &s_vk.cmd };
        if (vk_queue_submit(&si, VK_NULL_HANDLE) != VK_SUCCESS)
            VK_LOG("vkQueueSubmit (sub-batch) failed\n");
    }
    s_pp_sub_submits++;
    s_vk.cmd = s_eb.sub_cmds[++s_eb.sub_idx];
    s_eb.sub_draws = 0;
    pvkResetCommandBuffer(s_vk.cmd, 0);
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    pvkBeginCommandBuffer(s_vk.cmd, &bi);
}

/* The rings and the pool live until the engine shuts down; a later vk_eb_on
 * decides again. Also frees what a failed vk_eb_on had already created. */
static void vk_eb_release(void)
{
    if (s_eb_pending) vk_eng_flush();
    vk_ebf_release();
    if (s_ebs_on) {
        vk_eb_wait_inflight();
        s_ebs_on = 0;
        /* Back to the first slot's command buffer and fence, which s_vk owns;
         * the second slot's fence goes (its command buffer with s_vk.pool). */
        s_vk.cmd = s_ebs[0].cmd; s_vk.fence = s_ebs[0].fence;
        for (int i = 0; i < 2; i++) {
            vk_destroy_buffer(&s_ebs[i].vb); vk_destroy_buffer(&s_ebs[i].ib);
            vk_destroy_buffer(&s_ebs[i].ub); vk_destroy_buffer(&s_ebs[i].sb);
            if (s_ebs[i].pool) pvkDestroyDescriptorPool(s_vk.device, s_ebs[i].pool, NULL);
        }
        if (s_ebs[1].fence) pvkDestroyFence(s_vk.device, s_ebs[1].fence, NULL);
        memset(&s_ebs, 0, sizeof s_ebs);
        memset(&s_eb, 0, sizeof s_eb);
        s_eb.on = -1;
        return;
    }
    if (s_eb.sub_n) s_vk.cmd = s_eb.sub_cmds[0];
    vk_destroy_buffer(&s_eb.vb);
    vk_destroy_buffer(&s_eb.ib);
    vk_destroy_buffer(&s_eb.ub);
    vk_destroy_buffer(&s_eb.sb);
    if (s_ss.upool && s_ss.n_u) {            /* the set 0s name the buffers just destroyed */
        pvkResetDescriptorPool(s_vk.device, s_ss.upool, 0);
        s_ss.n_u = 0;
    }
    if (s_eb.pool) pvkDestroyDescriptorPool(s_vk.device, s_eb.pool, NULL);
    if (s_dc.norm_pool) pvkDestroyDescriptorPool(s_vk.device, s_dc.norm_pool, NULL);
    if (s_dc.split_pool) pvkDestroyDescriptorPool(s_vk.device, s_dc.split_pool, NULL);
    if (s_dc.hits || s_dc.misses)
        VK_LOG("desc cache: %llu hits, %llu misses, %llu resets, %llu evicted\n", s_dc.hits, s_dc.misses, s_dc.resets, s_dc.evicted);
    memset(&s_dc, 0, sizeof s_dc);
    memset(s_dc_bloom, 0, sizeof s_dc_bloom);
    s_dc.on = -1;
    memset(&s_eb, 0, sizeof s_eb);
    s_eb.on = -1;
}

static int vk_eb_active(void) { return s_eb.on == 1; }
static u32 vk_eb_max(void) { return s_eb.max_draws; }
static void vk_eb_recorded(void) { if (++s_eb_pending >= s_eb.max_draws) vk_eng_flush_cap(); }

static VkDeviceSize vk_eb_take(VkDeviceSize* head, VkDeviceSize cap, VkDeviceSize bytes, VkDeviceSize align);

/* A texture upload as one more batched operation: rows staged in the ring, the
 * copy recorded behind a full memory barrier (earlier draws of the batch may
 * still sample the old texels) and followed by one on the image (later draws
 * sample the new ones). Each used to allocate a host buffer and wait on its own
 * submission, ~3000 times in 20 s of God of War: Ascension's first level. */
static int vk_eb_upload(VkImage img, VkBufferImageCopy* region, const void* src, size_t tight,
                        u32 rows, u32 row_bytes)
{
    if (!vk_eb_active()) return -2;
    const VkDeviceSize bytes = (VkDeviceSize)tight * rows;
    if (!bytes || bytes > VK_EB_SB_BYTES) return -2;
    VkDeviceSize off = vk_eb_take(&s_eb.sb_head, s_eb.sb_end, bytes, 16u);
    if (off == (VkDeviceSize)-1) {
        vk_eng_flush_cap();
        off = vk_eb_take(&s_eb.sb_head, s_eb.sb_end, bytes, 16u);
        if (off == (VkDeviceSize)-1) return -2;
    }
    for (u32 y = 0; y < rows; y++)
        memcpy((u8*)s_eb.sb.ptr + off + (size_t)y * tight, (const u8*)src + (size_t)y * row_bytes, tight);
    if (!s_eb_pending && vk_begin()) return -1;
    vk_cmd_after_everything(s_vk.cmd);
    region->bufferOffset = off;
    pvkCmdCopyBufferToImage(s_vk.cmd, s_eb.sb.buf, img, VK_IMAGE_LAYOUT_GENERAL, 1, region);
    vk_barrier_image(img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
    if (++s_eb_pending >= s_eb.max_draws) vk_eng_flush_cap();
    return 0;
}

/* A new texture's one-time UNDEFINED -> GENERAL, recorded into the open batch
 * ahead of its uploads (vk_eb_upload) instead of flushing the batch and
 * waiting on a submission of its own: two GPU waits per texture, ~180 a frame
 * where inFAMOUS 2's texture cache churns (canal from a post, tablet). The
 * barrier breaks an open pass like any other. VK_TEX_INIT_BATCH=0: as before. */
static int vk_eb_image_init(VkImage img)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("VK_TEX_INIT_BATCH"); on = !(e && *e == '0'); }
    if (!on || !vk_eb_active()) return -2;
    if (!s_eb_pending && vk_begin()) return -1;
    vk_barrier_image(img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
    if (++s_eb_pending >= s_eb.max_draws) vk_eng_flush_cap();
    return 0;
}

static void vk_eng_flush_at(int line)
{
    if (!s_eb_pending) {
        if (s_ebf.inflight) vk_eb_wait_inflight_at(line);   /* the GPU idle after it, as always */
        return;
    }
    vk_pp_fsite(line);
    s_eb_pending = 0;               /* first: the submit below must not re-enter */
    if (s_ebs_on) {
        /* Submit the open slot without waiting, then open the other one. */
        if (pvkEndCommandBuffer(s_vk.cmd) == VK_SUCCESS) {
            VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                                .commandBufferCount = 1, .pCommandBuffers = &s_vk.cmd };
            pvkResetFences(s_vk.device, 1, &s_vk.fence);
            if (vk_queue_submit(&si, s_vk.fence) == VK_SUCCESS) s_ebs[s_ebs_cur].busy = 1;
            else VK_LOG("vkQueueSubmit (batch) failed\n");
        }
        s_ebs_cur ^= 1;
        if (s_ebs[s_ebs_cur].busy) {
            s_pp_slot_waits++;
            vk_wait_fence_ft(&s_ebs[s_ebs_cur].fence, 2, __LINE__);
            s_ebs[s_ebs_cur].busy = 0;
        }
        s_vk.cmd = s_ebs[s_ebs_cur].cmd; s_vk.fence = s_ebs[s_ebs_cur].fence;
        s_eb.vb = s_ebs[s_ebs_cur].vb; s_eb.ib = s_ebs[s_ebs_cur].ib;
        s_eb.ub = s_ebs[s_ebs_cur].ub; s_eb.sb = s_ebs[s_ebs_cur].sb;
        s_eb.pool = s_ebs[s_ebs_cur].pool;
        s_eb.vb_head = s_eb.ib_head = s_eb.ub_head = s_eb.sb_head = 0;
        s_eb.have_uvs = s_eb.have_ups = 0;
        memset(&s_ubp, 0, sizeof s_ubp);
        pvkResetDescriptorPool(s_vk.device, s_eb.pool, 0);
        s_eb.sets = 0;
    } else {
    if (s_ebf.on == 1) s_ebf.waited++;
    vk_submit_and_wait();
    if (s_eb.sub_n) { s_eb.sub_idx = 0; s_eb.sub_draws = 0; s_vk.cmd = s_eb.sub_cmds[0]; }
    vk_eb_heads_reset();
    vk_rcb_sample();                /* VK_SUB_AB: the batch is empty, the half may change */
    if (s_dc.need_reset) vk_dc_reset_all();
    if (s_eb.sets) { pvkResetDescriptorPool(s_vk.device, s_eb.pool, 0); s_eb.sets = 0; }
    }
    if ((++s_eb.flushes & 0x3FFFu) == 0)
        VK_LOG("draw batching: %llu draws in %llu submissions (dc %llu/%llu hits/misses, "
               "state calls skipped %llu of %llu)\n",
               s_eb.draws, s_eb.flushes, s_dc.hits, s_dc.misses, s_ds_skipped, s_ds_calls);
}

/* VK_FLUSH_NOWAIT: a batch-end flush submits the open slot with its fence and
 * opens the next slot, waiting only for that slot's last batch. Otherwise
 * (no slots, the A/B's off half, a descriptor-cache reset due) the flush
 * that waits. */
static void vk_eng_flush_cap_at(int line)
{
    if (!s_eb_pending) return;
    if (s_ebf.on != 1 || s_dc.need_reset || (!s_ebf.fixed && !rsx_ab_new_on())) { vk_eng_flush_at(line); return; }
    vk_pp_fsite(line);
    s_eb_pending = 0;               /* first: nothing below may re-enter */
    const u32 c = s_ebf.cur;
    const int ts = s_ts.armed > 0;
    if (ts) pvkCmdWriteTimestamp(s_vk.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s_ts.pool, 2u * c + 1u);
    s_ts.armed = 0;
    VkResult r = pvkEndCommandBuffer(s_vk.cmd);
    if (r == VK_SUCCESS) {
        VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                            .commandBufferCount = 1, .pCommandBuffers = &s_vk.cmd };
        pvkResetFences(s_vk.device, 1, &s_ebf.s[c].fence);
        r = vk_queue_submit(&si, s_ebf.s[c].fence);
    }
    s_ebf.s[c].sets = s_eb.sets;
    if (r == VK_SUCCESS) {
        s_ebf.s[c].busy = 1; s_ebf.s[c].ts = ts;
        s_ebf.s[c].seq = ++s_sub_seq;
        s_ebf.inflight++;
    } else {
        VK_LOG("vkQueueSubmit (frame slot) failed: %d\n", (int)r);
        vk_device_idle();
        s_sync_serial = ++s_sub_seq;
        vk_ebf_all_done();
    }
    s_ebf.nowait++;
    const u32 nx = (c + 1u) % s_ebf.n;
    if (s_ebf.s[nx].busy) vk_ebf_wait_slot(nx, line);
    vk_ebf_enter(nx);
    vk_rcb_sample();
    if ((++s_eb.flushes & 0x3FFFu) == 0)
        VK_LOG("draw batching: %llu draws in %llu submissions (dc %llu/%llu hits/misses, "
               "state calls skipped %llu of %llu)\n",
               s_eb.draws, s_eb.flushes, s_dc.hits, s_dc.misses, s_ds_skipped, s_ds_calls);
}

static VkDeviceSize vk_eb_take(VkDeviceSize* head, VkDeviceSize cap, VkDeviceSize bytes, VkDeviceSize align)
{
    const VkDeviceSize at = (*head + align - 1u) / align * align;
    if (at + bytes > cap) return (VkDeviceSize)-1;
    *head = at + bytes;
    return at;
}

static VkDescriptorSet vk_eng_write_descriptors_views(const vk_eng_pipe* P, VkDescriptorSet set,
                                                      VkBuffer ubo,
                                                      const VkImageView views[RSX_MAX_TEXTURES],
                                                      const VkSampler smps[RSX_MAX_TEXTURES])
{
    const int split = P->cube_mask != 0;
    if (!set) return VK_NULL_HANDLE;
    VkDeviceSize vs_cap = s_g.ps_off;
    VkDeviceSize ps_cap = s_g.ubo.size > s_g.ps_off ? (s_g.ubo.size - s_g.ps_off) : 16u;
    if (s_g.max_ubo_range) {
        if (vs_cap > s_g.max_ubo_range) vs_cap = s_g.max_ubo_range;
        if (ps_cap > s_g.max_ubo_range) ps_cap = s_g.max_ubo_range;
    }
    VkDescriptorBufferInfo bi[2] = {
        { ubo, 0, vs_cap },
        { ubo, 0, ps_cap },
    };
    VkDescriptorImageInfo ii[RSX_MAX_TEXTURES], si[RSX_MAX_TEXTURES];
    for (u32 u = 0; u < RSX_MAX_TEXTURES; u++) {
        ii[u] = (VkDescriptorImageInfo){ VK_NULL_HANDLE, views[u], VK_IMAGE_LAYOUT_GENERAL };
        si[u] = (VkDescriptorImageInfo){ smps[u], VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED };
    }
    VkWriteDescriptorSet w[3 + RSX_MAX_TEXTURES];
    u32 n = 0;
    if (!vk_ss_on()) {          /* VK_SET_SPLIT: the constants live in set 0 (vk_ss_uset) */
        w[n++] = (VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
              .dstBinding = RSX_SPIRV_VPCONST_BINDING, .descriptorCount = 1,
              .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .pBufferInfo = &bi[0] };
        w[n++] = (VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
              .dstBinding = RSX_SPIRV_PSCONST_BINDING, .descriptorCount = 1,
              .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .pBufferInfo = &bi[1] };
    }
    w[n++] = (VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
          .dstBinding = RSX_SPIRV_SAMPLER_BINDING, .descriptorCount = RSX_MAX_TEXTURES,
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER, .pImageInfo = si };
    if (split) {
        for (u32 u = 0; u < RSX_MAX_TEXTURES; u++)
            w[n++] = (VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                  .dstSet = set, .dstBinding = RSX_SPIRV_TEXTURE_BINDING + u, .descriptorCount = 1,
                  .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &ii[u] };
    } else {
        w[n++] = (VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
              .dstBinding = RSX_SPIRV_TEXTURE_BINDING, .descriptorCount = RSX_MAX_TEXTURES,
              .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = ii };
    }
    pvkUpdateDescriptorSets(s_vk.device, n, w, 0, NULL);
    return set;
}

static VkDescriptorSet vk_eng_write_descriptors_to(const vk_eng_pipe* P, VkDescriptorSet set,
                                                   VkBuffer ubo, VkDeviceSize vs_off, VkDeviceSize ps_off)
{
    (void)vs_off; (void)ps_off;
    const int split = P->cube_mask != 0;
    if (!set) return VK_NULL_HANDLE;
    const VkImageView dummy_cube = split ? vk_eng_dummy_cube_view() : VK_NULL_HANDLE;
    if (split && !dummy_cube) return VK_NULL_HANDLE;
    const VkImageView dummy_3d = P->vol_mask ? vk_eng_dummy_3d_view() : VK_NULL_HANDLE;
    if (P->vol_mask && !dummy_3d) return VK_NULL_HANDLE;
    const VkImageView dummy_2d = vk_eng_dummy_2d_view();
    if (!dummy_2d) return VK_NULL_HANDLE;
    VkImageView views[RSX_MAX_TEXTURES];
    VkSampler smps[RSX_MAX_TEXTURES];
    for (u32 u = 0; u < RSX_MAX_TEXTURES; u++) {
        const int cube = vk_eng_unit_kind(P, u);
        VkImageView v = ((s_e2.tex_mask >> u) & 1u) ? vk_eng_sample_view(s_e2.tex[u], cube)
                                                     : VK_NULL_HANDLE;
        smps[u] = v ? vk_eng_sampler(&s_e2.samp[u]) : s_vk.sampler;
        views[u] = v ? v : (cube == 2 ? dummy_3d : cube ? dummy_cube : dummy_2d);
    }
    return vk_eng_write_descriptors_views(P, set, ubo, views, smps);
}

/* Fill the set the bound pipeline uses: the shared one (sixteen textures in
 * one binding), or for a pipeline with cube units the split one (one binding
 * per unit). Returns the set, or VK_NULL_HANDLE. */
static VkDescriptorSet vk_eng_write_descriptors(const vk_eng_pipe* P)
{
    const VkDescriptorSet set = vk_ss_on() ? (P->cube_mask ? s_ss.tset_split : s_ss.tset)
                                           : (P->cube_mask ? s_e2.split_set : s_g.set);
    return vk_eng_write_descriptors_to(P, set, s_g.ubo.buf, 0, s_g.ps_off);
}

static VkDescriptorSet vk_dc_get(const vk_eng_pipe* P, VkBuffer ubo)
{
    const int split = P->cube_mask != 0;
    if (!vk_dc_ensure_pool(split)) return VK_NULL_HANDLE;
    const VkImageView dummy_cube = split ? vk_eng_dummy_cube_view() : VK_NULL_HANDLE;
    const VkImageView dummy_3d = P->vol_mask ? vk_eng_dummy_3d_view() : VK_NULL_HANDLE;
    const VkImageView dummy_2d = vk_eng_dummy_2d_view();
    if (!dummy_2d || (split && !dummy_cube) || (P->vol_mask && !dummy_3d)) return VK_NULL_HANDLE;
    vk_dc_key k;
    k.cube_mask = P->cube_mask;
    k._pad = P->vol_mask;
    u64 h = 14695981039346656037ull ^ (u64)P->cube_mask ^ ((u64)P->vol_mask << 32);
    h *= 1099511628211ull;
    const u32 tmask = s_e2.tex_mask;
    for (u32 u = 0; u < RSX_MAX_TEXTURES; u++) {
        const int cube = vk_eng_unit_kind(P, u);
        VkImageView v = ((tmask >> u) & 1u) ? vk_eng_sample_view(s_e2.tex[u], cube)
                                            : VK_NULL_HANDLE;
        VkSampler smp = v ? vk_eng_sampler(&s_e2.samp[u]) : s_vk.sampler;
        VkImageView rv = v ? v : (cube == 2 ? dummy_3d : cube ? dummy_cube : dummy_2d);
        k.view[u] = rv;
        k.smp[u] = smp;
        h ^= (u64)(uintptr_t)rv;  h *= 1099511628211ull;
        h ^= (u64)(uintptr_t)smp; h *= 1099511628211ull;
    }
    if (!h) h = 1;
    if (!s_dc.gen) s_dc.gen = 1;
    u32 idx = (u32)h & VK_DC_HT_MASK;
    for (;;) {
        vk_dc_entry* e = &s_dc.ht[idx];
        if (e->gen != s_dc.gen) {
            /* Cache miss: ensure room, or trigger a flush+reset. */
            const int full = (s_dc.ht_count >= VK_DC_HT_SIZE / 2u) ||
                             (split ? s_dc.split_used >= s_dc.split_cap
                                    : s_dc.norm_used >= s_dc.norm_cap);
            if (full) {
                if (!s_eb_pending && vk_ebf_busy()) vk_ebf_poll();   /* VK_FLUSH_NOWAIT: retire what is done */
                if (!s_eb_pending && !vk_ebf_busy()) {
                    vk_dc_reset_all();
                    idx = (u32)h & VK_DC_HT_MASK;
                    e = &s_dc.ht[idx];
                } else {
                    s_dc.need_reset = 1;
                    return VK_NULL_HANDLE;
                }
            }
            VkDescriptorSet set = split ? s_dc.split_sets[s_dc.split_used++]
                                        : s_dc.norm_sets[s_dc.norm_used++];
            if (!vk_eng_write_descriptors_views(P, set, ubo, k.view, k.smp))
                return VK_NULL_HANDLE;
            e->hash = h;
            e->gen = s_dc.gen;
            e->set = set;
            e->key = k;
            s_dc_bloom[idx] = vk_dc_bloom_of(k.view, RSX_MAX_TEXTURES);
            s_dc.ht_count++;
            s_dc.misses++;
            return set;
        }
        if (e->hash == h && memcmp(&e->key, &k, sizeof k) == 0) {
            s_dc.hits++;
            return e->set;
        }
        idx = (idx + 1u) & VK_DC_HT_MASK;
    }
}

/* ---------------------------------------------------------------------------
 * Persistent vertex buffers (vbuf_create / vbuf_release / draw_vbuf): the
 * engine's vertex cache (PS3RECOMP_ENG_VCACHE, on by default, on Metal since
 * long). Without them every draw on Vulkan fetched, decoded and staged its
 * vertices again (rsx_vertex_fetch_many and memcpy were a third of the RSX
 * thread on the tablet), and a full staging ring sent the batch early.
 *
 * One host-visible pool (VK_VBUF_POOL_MB, default 256), sub-allocated first
 * fit with neighbours merged on free: Android drivers cap the number of
 * memory allocations (Adreno: 4096), so a buffer per mesh is not an option.
 * A released range waits, like the deferred destruction above, until a
 * GPU-idle point has passed, so draws already recorded still read it. When
 * the pool is full vbuf_create returns 0 and the engine draws as before.
 * -------------------------------------------------------------------------*/
enum { VK_VB_MAXH = 65536, VK_VB_MAXFREE = 16384 };
static vk_buffer s_vbp;
static int s_vbp_state;              /* 0 not tried, 1 ready, -1 failed */
static struct { VkDeviceSize off, size; } s_vbfree[VK_VB_MAXFREE];
static u32 s_vbfree_n;
static struct { VkDeviceSize off, size; u8 used; } s_vbh[VK_VB_MAXH];
static u32 s_vbh_hint = 1;
static struct { VkDeviceSize off, size; unsigned serial; } s_vbdq[VK_VB_MAXH];
static u32 s_vbdq_n;
static VkBuffer s_xvb;               /* draw_vbuf: vk_eng_draw reads this instead */
static VkDeviceSize s_xvb_off;
/* Resident index lists (VK_INDEX_CACHE=1, off by default): the backend then
 * offers draw_vbuf_ib, which is what switches the engine's index cache on
 * (PS3RECOMP_ENG_ICACHE, as on Metal). A draw whose rebuilt index list is
 * unchanged since the last frame binds a pool range instead of having the
 * engine read, de-duplicate and re-emit its indices and this backend copy
 * them into the batch ring: at inFAMOUS 2's pier that was ~9 ms of the RSX
 * thread a frame on the tablet (refs 2.4, remap 4.8, plan 2.0). The index
 * lists live in the vertex pool, which then also carries the index usage. */
static VkBuffer s_xib;               /* draw_vbuf_ib: the index buffer instead of `indices` */
static VkDeviceSize s_xib_off;
/* VK_SUB_PASS_ALIGN=N (default 0 = off): on a tiler every sub-buffer boundary
 * inside a merged pass costs a store and a load of the whole target (248 of the
 * 351 passes a frame at the pier, tablet count run). With N > 1 a due sub-buffer
 * is held back until the pass ends by itself, or N sub-buffer sizes of draws. */
static u64 s_pp_sub_deferred;
static u32 vk_sub_pass_align(void)
{
    static int n = -1;
    if (n < 0) { const char* e = getenv("VK_SUB_PASS_ALIGN"); n = e ? atoi(e) : 0; if (n < 0) n = 0; if (n > 64) n = 64; }
    return (u32)n;
}
static int vk_ib_first_on(void)   /* VK_IB_FIRSTINDEX, see vk_eng_draw */
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("VK_IB_FIRSTINDEX"); on = e && e[0] == '1';
                  if (on) VK_LOG("index buffers: bound once, draws use firstIndex\n"); }
    return on;
}
static int vk_ic_on(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("VK_INDEX_CACHE"); on = e && e[0] == '1'; }
    return on;
}

static void vk_vb_free_range(VkDeviceSize off, VkDeviceSize size)
{
    u32 lo = 0, hi = s_vbfree_n;                 /* first range after off */
    while (lo < hi) { const u32 m = (lo + hi) / 2; if (s_vbfree[m].off < off) lo = m + 1; else hi = m; }
    const int prev = lo > 0 && s_vbfree[lo - 1].off + s_vbfree[lo - 1].size == off;
    const int next = lo < s_vbfree_n && off + size == s_vbfree[lo].off;
    if (prev && next) {
        s_vbfree[lo - 1].size += size + s_vbfree[lo].size;
        memmove(&s_vbfree[lo], &s_vbfree[lo + 1], (s_vbfree_n - lo - 1) * sizeof s_vbfree[0]);
        s_vbfree_n--;
    } else if (prev) {
        s_vbfree[lo - 1].size += size;
    } else if (next) {
        s_vbfree[lo].off = off; s_vbfree[lo].size += size;
    } else if (s_vbfree_n < VK_VB_MAXFREE) {
        memmove(&s_vbfree[lo + 1], &s_vbfree[lo], (s_vbfree_n - lo) * sizeof s_vbfree[0]);
        s_vbfree[lo].off = off; s_vbfree[lo].size = size;
        s_vbfree_n++;
    }   /* else: too fragmented to track; the range is lost until shutdown */
}

static void vk_vb_drain(int all)
{
    u32 keep = 0;
    for (u32 i = 0; i < s_vbdq_n; i++) {
        if (!all && !vk_seq_done(s_vbdq[i].serial)) { s_vbdq[keep++] = s_vbdq[i]; continue; }
        vk_vb_free_range(s_vbdq[i].off, s_vbdq[i].size);
    }
    s_vbdq_n = keep;
}

static u32 vk_eng_vbuf_create(void* user, const void* data, u32 bytes)
{
    (void)user;
    if (!data || !bytes || !s_vk.device) return 0;
    if (s_vbp_state == 0) {
        const char* e = getenv("VK_VBUF_POOL_MB");
        const long mb = e && *e ? atol(e) : 256;
        s_vbp_state = -1;
        if (mb > 0 && vk_create_host_buffer(&s_vbp, (VkDeviceSize)mb << 20,
                                            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                                            (vk_ic_on() ? VK_BUFFER_USAGE_INDEX_BUFFER_BIT : 0)) == 0 && s_vbp.coherent) {
            s_vbfree[0].off = 0; s_vbfree[0].size = s_vbp.size; s_vbfree_n = 1;
            s_vbp_state = 1;
            VK_LOG("vertex cache: %ld MB pool\n", mb);
        } else {
            if (s_vbp.buf || s_vbp.mem) vk_destroy_buffer(&s_vbp);
            VK_LOG("vertex cache: no pool, every draw stages its vertices\n");
        }
    }
    if (s_vbp_state != 1) return 0;
    if (s_vbdq_n) vk_vb_drain(0);
    const VkDeviceSize size = ((VkDeviceSize)bytes + 15u) & ~(VkDeviceSize)15u;
    u32 f = 0;
    while (f < s_vbfree_n && s_vbfree[f].size < size) f++;
    if (f == s_vbfree_n) return 0;
    u32 h = s_vbh_hint, tries = 0;
    while (tries < VK_VB_MAXH - 1 && (h == 0 || s_vbh[h].used)) { h = (h + 1) % VK_VB_MAXH; tries++; }
    if (h == 0 || s_vbh[h].used) return 0;
    const VkDeviceSize off = s_vbfree[f].off;
    s_vbfree[f].off += size; s_vbfree[f].size -= size;
    if (!s_vbfree[f].size) {
        memmove(&s_vbfree[f], &s_vbfree[f + 1], (s_vbfree_n - f - 1) * sizeof s_vbfree[0]);
        s_vbfree_n--;
    }
    memcpy((u8*)s_vbp.ptr + off, data, bytes);
    s_vbh[h].off = off; s_vbh[h].size = size; s_vbh[h].used = 1;
    s_vbh_hint = (h + 1) % VK_VB_MAXH;
    return h;
}

static void vk_eng_vbuf_release(void* user, u32 vbuf)
{
    (void)user;
    if (!vbuf || vbuf >= VK_VB_MAXH || !s_vbh[vbuf].used) return;
    s_vbh[vbuf].used = 0;
    if (vk_dq_on() && !vk_dq_idle()) {
        if (s_vbdq_n == VK_VB_MAXH) { vk_eng_flush(); vk_vb_drain(1); }
        s_vbdq[s_vbdq_n].off = s_vbh[vbuf].off; s_vbdq[s_vbdq_n].size = s_vbh[vbuf].size;
        s_vbdq[s_vbdq_n].serial = vk_seq_next();
        s_vbdq_n++;
    } else {
        if (vk_ebf_busy()) vk_eb_wait_inflight();   /* VK_FLUSH_NOWAIT without VK_DEFER_DESTROY */
        vk_vb_free_range(s_vbh[vbuf].off, s_vbh[vbuf].size);
    }
}

static void vk_vb_present_drain(void) { if (s_vbdq_n) vk_vb_drain(0); }

static void vk_vb_shutdown(void)
{
    if (s_vbp.buf || s_vbp.mem) vk_destroy_buffer(&s_vbp);
    s_vbp_state = 0; s_vbfree_n = 0; s_vbdq_n = 0; s_vbh_hint = 1;
    memset(s_vbh, 0, sizeof s_vbh);
}

/* The line of vk_eng_draw's last early return (the GPU light/SSAO passes'
 * PS3RECOMP_VK_FPS report says why one was not drawn). */
static int s_eng_draw_fail;

static void vk_eng_draw(void* user, rsx_topology topology, const void* vertices, u32 vertex_count,
                        u32 stride, const u32* indices, u32 index_count)
{
    (void)user;
    if (!s_e2.pipeline || (!vertices && !s_xvb) || !vertex_count || !stride) { s_eng_draw_fail = __LINE__; return; }
    if (topology < RSX_TOPOLOGY_POINTS || topology > RSX_TOPOLOGY_TRIANGLE_STRIP) { s_eng_draw_fail = __LINE__; return; }
    vk_eng_pipe* P = &s_epipe[s_e2.pipeline - 1];
    if (!P->used || stride != P->stride) { s_eng_draw_fail = __LINE__; return; }

    /* Targets: every member of a set is target A's size (engine contract). */
    const u32 n = s_eng_bound.nrt;
    if (n < 1 || n != P->rt_count) {
        if (!(s_e2.warned & 16u)) { VK_LOG("engine: draw with %u colour targets for a %u-target pipeline skipped\n", n, P->rt_count); s_e2.warned |= 16u; }
        { s_eng_draw_fail = __LINE__; return; }
    }
    vk_eng_obj* rt0 = vk_eng_get(s_eng_bound.rt[0], VK_ENG_COLOR);
    if (!rt0) { s_eng_draw_fail = __LINE__; return; }
    for (u32 i = 1; i < n; i++)
        if (!vk_eng_get(s_eng_bound.rt[i], VK_ENG_COLOR)) { s_eng_draw_fail = __LINE__; return; }
    if (rt0->fmt != P->rt_fmt) {
        if (!(s_e2.warned & 32u)) { VK_LOG("engine: draw into colour format %d with a pipeline built for %d skipped\n", (int)rt0->fmt, (int)P->rt_fmt); s_e2.warned |= 32u; }
        { s_eng_draw_fail = __LINE__; return; }
    }
    const u32 w = rt0->w, h = rt0->h;
    vk_eng_obj* zo = vk_eng_get(s_eng_bound.depth, VK_ENG_DEPTH);
    /* A zeta smaller than target A: Metal attaches it anyway and draws in the
     * smaller area. The shared scratch depth used here instead is cleared
     * only when it grows, so those draws tested against another pass's depth.
     * VK_ZETA_SHRINK=0 goes back to the scratch. */
    u32 fw = w, fh = h;
    const int shrink = zo && (zo->w < w || zo->h < h) && vk_zeta_shrink_on();
    if (shrink) { fw = zo->w < w ? zo->w : w; fh = zo->h < h ? zo->h : h; }
    VkImageView dview = (zo && ((zo->w >= w && zo->h >= h) || shrink)) ? zo->im.view : vk_eng_scratch_depth(w, h);
    if (!dview) { s_eng_draw_fail = __LINE__; return; }
    const u32 dkey = (zo && dview == zo->im.view) ? s_eng_bound.depth : 0xFFFFFFFFu;

#ifdef RSX_BE_INFAMOUS_ENGINE
    const int zclamp = s_eng_depth_clamp && s_vk.depth_clamp_ok && (!s_eng_depth_clamp_ab || rsx_ab_on());
#else
    const int zclamp = 0;
#endif
    if (zclamp) s_pp_zclamp_draws++;
    VkPipeline pipe = vk_eng_variant(P, (u32)topology - 1u, zclamp);
    if (!pipe) { s_eng_draw_fail = __LINE__; return; }
    /* Framebuffer fetch: the pass kind this pipeline was built against, the
     * framebuffer of that kind, and for a fetching pipeline the set that
     * names the framebuffer's colour views as input attachments (taken here:
     * it can flush the batch, like the clears below). */
    const int rp_kind = vk_fbf_kind(P);
    int fb_slot = -1;
    VkRenderPass rp = vk_eng_render_pass_ex(P->rt_fmt, n, 0u, rp_kind);
    VkFramebuffer fb = vk_eng_framebuffer_k(rp, rp_kind, s_eng_bound.rt, n, dview, dkey, fw, fh, &fb_slot);
    if (!rp || !fb) { s_eng_draw_fail = __LINE__; return; }
    VkDescriptorSet fset = VK_NULL_HANDLE;
    if (P->fbf_mask) {
        fset = vk_fbf_set(fb_slot, s_eng_bound.rt, n);
        if (!fset) {
            if (!(s_e2.warned & 512u)) { VK_LOG("engine: no input attachment set for a framebuffer fetch draw; skipped\n"); s_e2.warned |= 512u; }
            { s_eng_draw_fail = __LINE__; return; }
        }
    }

    /* Deferred clears, first half, before anything takes slices of the batch
     * (recording a clear can flush it): an attachment of this framebuffer at
     * its exact size is kept for vkCmdClearAttachments inside the pass; every
     * other pending clear (a texture this draw samples, a depth too small to
     * attach, any other target) is recorded now, outside the pass, so nothing
     * reads stale texels. */
    u32 clr_keep[RSX_BE_MAX_COLOR_TARGETS + 1], clr_nkeep = 0;
    if (s_clr_n) {
        for (u32 i = 0; i < n; i++) {
            const u32 h_ = s_eng_bound.rt[i];
            if (s_eobj[h_].clr_pending && s_eobj[h_].w == fw && s_eobj[h_].h == fh) clr_keep[clr_nkeep++] = h_;
        }
        if (zo && dkey == s_eng_bound.depth && zo->clr_pending && zo->w == fw && zo->h == fh && fw == w && fh == h)
            clr_keep[clr_nkeep++] = s_eng_bound.depth;
        for (u32 i = s_clr_n; i-- > 0;) {
            if (i >= s_clr_n) continue;
            const u32 h_ = s_clr_list[i];
            int kept = 0;
            for (u32 k = 0; k < clr_nkeep; k++) if (clr_keep[k] == h_) kept = 1;
            if (!kept) vk_clr_resolve(h_);
        }
    }

    /* draw_vbuf: the vertices are already in the pool; nothing to stage. */
    const VkDeviceSize vbytes = s_xvb ? 0 : (VkDeviceSize)vertex_count * stride;
    const VkDeviceSize ibytes = (!s_xib && indices && index_count) ? (VkDeviceSize)index_count * 4u : 0;
    const int indexed = ibytes || (s_xib && index_count);
    VkBuffer vbuf = s_vk.vertices.buf, ibuf = s_e2.indices.buf;
    VkDeviceSize voff = 0, ioff = 0;
    VkDescriptorSet set = VK_NULL_HANDLE;
    u32 dyn_offs[2] = { 0u, (u32)s_g.ps_off };
    VkBuffer ubuf = s_g.ubo.buf;          /* the buffer dyn_offs index (VK_SET_SPLIT's set 0) */
    const u32 vsb = s_e2.vs_bytes ? s_e2.vs_bytes : 16u, psb = s_e2.ps_bytes ? s_e2.ps_bytes : 16u;
    int batched = vk_eb_on() && vbytes <= VK_EB_VB_BYTES && ibytes <= VK_EB_IB_BYTES;
    /* The unbound-unit dummies are made on first use, which submits and may
     * flush a batch: before any slice, and before either path records. */
    if (P->cube_mask && !vk_eng_dummy_cube_view()) { s_eng_draw_fail = __LINE__; return; }
    if (P->vol_mask && !vk_eng_dummy_3d_view()) { s_eng_draw_fail = __LINE__; return; }
    if (!vk_eng_dummy_2d_view()) { s_eng_draw_fail = __LINE__; return; }
    /* VK_SUB_PASS_ALIGN: the sub-buffer was due and something recorded since the
     * last draw (a barrier, a copy, a clear) has closed the pass: split here,
     * before this draw takes anything, instead of in the middle of a pass. The
     * commands and their order are the same; only the buffer boundary moves. */
    if (batched && s_eb_pending && s_eb.sub_max && s_rcb_phase && s_eb.sub_draws >= s_eb.sub_max &&
        vk_sub_pass_align() > 1u && !(s_rp.open && s_rp.cb == s_vk.cmd))
        vk_eb_sub_submit();
    if (batched) {
        /* Keep headroom at the end of s_eb.ub so dynamicOffset + fixed UBO
         * descriptor range never exceeds VK_EB_UB_BYTES. (VK_SUB_AB's off
         * half: the default ring's size.) */
        const VkDeviceSize ub_all = (!s_rcb_phase && VK_EB_UB_BYTES > ((VkDeviceSize)32u << 20))
                                  ? ((VkDeviceSize)32u << 20) : VK_EB_UB_BYTES;
        const VkDeviceSize ub_lim = s_eb.ub_base + ub_all - 65536u;
        const int ub_pack = vk_ub_pack_on();
        /* Slices of the rings and a set from the cache/pool; a full one flushes
         * the batch (which empties them all) and the draw takes its slices again. */
        for (int tries = 0; tries < 2; tries++) {
            VkDeviceSize vh = s_eb.vb_head, ih = s_eb.ib_head, uh = s_eb.ub_head;
            voff = vk_eb_take(&vh, s_eb.vb_end, vbytes, 16u);
            ioff = ibytes ? vk_eb_take(&ih, s_eb.ib_end, ibytes, 16u) : 0;
            const int reuse_vs = !s_e2.vs_dirty && s_eb.have_uvs;
            const int reuse_ps = !s_e2.ps_dirty && s_eb.have_ups;
            VkDeviceSize uvs, ups;
            vk_ubp ubp;
            if (ub_pack) {
                /* What the upload below writes of each block, and nothing else. */
                ubp = s_ubp;
                const VkDeviceSize tail_at = RSX_MAX_VERTEX_CONSTANTS * 16u;
                const int ranged = s_e2.vs_ranged && (VkDeviceSize)vsb >= tail_at + s_e2.vs_tail && s_e2.vs_tail <= 64u &&
                                   (VkDeviceSize)(s_e2.vs_first + s_e2.vs_count) * 16u <= tail_at;
                const VkDeviceSize ra = ranged ? (VkDeviceSize)s_e2.vs_first * 16u : 0u;
                const VkDeviceSize rb = ranged ? (VkDeviceSize)(s_e2.vs_first + s_e2.vs_count) * 16u : vsb;
                uvs = reuse_vs ? s_eb.last_uvs
                               : vk_ubp_take(&ubp, ub_lim, vsb, ra, rb, tail_at, ranged ? s_e2.vs_tail : 0u, s_eb.ub_align);
                ups = (uvs == (VkDeviceSize)-1) ? uvs :
                      (reuse_ps ? s_eb.last_ups : vk_ubp_take(&ubp, ub_lim, psb, 0u, psb, 0u, 0u, s_eb.ub_align));
            } else {
                uvs = reuse_vs ? s_eb.last_uvs : vk_eb_take(&uh, ub_lim, vsb, s_eb.ub_align);
                ups = (uvs == (VkDeviceSize)-1) ? uvs :
                      (reuse_ps ? s_eb.last_ups : vk_eb_take(&uh, ub_lim, psb, s_eb.ub_align));
            }
            if (voff != (VkDeviceSize)-1 && ioff != (VkDeviceSize)-1 && ups != (VkDeviceSize)-1) {
                int cached = 0;
                set = vk_dc_get(P, s_eb.ub.buf);
                if (set) {
                    cached = 1;
                } else if (!s_dc.need_reset && s_eb.sets < VK_EB_MAX_SETS) {
                    VkDescriptorSetLayout lay = vk_eng_tex_layout(P->cube_mask != 0);
                    VkDescriptorSetAllocateInfo dai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                                        .descriptorPool = s_eb.pool, .descriptorSetCount = 1,
                                                        .pSetLayouts = &lay };
                    if (pvkAllocateDescriptorSets(s_vk.device, &dai, &set) == VK_SUCCESS)
                        s_eb.sets++;
                    else
                        set = VK_NULL_HANDLE;
                }
                if (set) {
                    s_eb.vb_head = vh; s_eb.ib_head = ih; s_eb.ub_head = uh;
                    if (ub_pack) { s_ubp_bytes += ubp.c - s_ubp.c; s_ubp_blocks += (!reuse_vs) + (!reuse_ps); s_ubp = ubp; }
                    if (!reuse_vs) {
                        if (s_e2.vs_ranged) {
                            u8* const dst = (u8*)s_eb.ub.ptr + uvs;
                            const u8* const src = vk_eng_ucpu();
                            if (s_e2.vs_count)
                                memcpy(dst + s_e2.vs_first * 16u, src + s_e2.vs_first * 16u, s_e2.vs_count * 16u);
                            if (s_e2.vs_tail)
                                memcpy(dst + RSX_MAX_VERTEX_CONSTANTS * 16u, src + RSX_MAX_VERTEX_CONSTANTS * 16u, s_e2.vs_tail);
                        } else
                            memcpy((u8*)s_eb.ub.ptr + uvs, vk_eng_ucpu(), vsb);
                        s_eb.last_uvs = uvs; s_eb.have_uvs = 1; s_e2.vs_dirty = 0;
                    }
                    if (!reuse_ps) {
                        memcpy((u8*)s_eb.ub.ptr + ups, vk_eng_ucpu() + s_g.ps_off, psb);
                        s_eb.last_ups = ups; s_eb.have_ups = 1; s_e2.ps_dirty = 0;
                    }
                    dyn_offs[0] = (u32)uvs;
                    dyn_offs[1] = (u32)ups;
                    ubuf = s_eb.ub.buf;
                    if (!cached && !vk_eng_write_descriptors_to(P, set, s_eb.ub.buf, uvs, ups)) { s_eng_draw_fail = __LINE__; return; }
                    break;
                }
            }
            if (vk_pp_on())
                s_pp_full[voff == (VkDeviceSize)-1 ? 0 : ioff == (VkDeviceSize)-1 ? 1 :
                          ups == (VkDeviceSize)-1 ? 2 : 3]++;
            if (tries || !s_eb_pending) { batched = 0; break; }
            vk_eng_flush_cap();
        }
        if (batched && !set) batched = 0;
    }
    if (batched) {
        if (vbytes) memcpy((u8*)s_eb.vb.ptr + voff, vertices, (size_t)vbytes);
        if (ibytes) memcpy((u8*)s_eb.ib.ptr + ioff, indices, (size_t)ibytes);
        vbuf = s_eb.vb.buf; ibuf = s_eb.ib.buf;
        if (!s_eb_pending && vk_begin()) { s_eng_draw_fail = __LINE__; return; }
    } else {
        if (s_eb_pending) vk_eng_flush();
        if (vbytes) {
            if (vk_ensure_vertex_buffer(vbytes)) { s_eng_draw_fail = __LINE__; return; }
            memcpy(s_vk.vertices.ptr, vertices, (size_t)vbytes);
        }
        if (ibytes) {
            if (vk_eng_ensure_indices(ibytes)) { s_eng_draw_fail = __LINE__; return; }
            memcpy(s_e2.indices.ptr, indices, (size_t)ibytes);
        }
        vbuf = s_vk.vertices.buf; ibuf = s_e2.indices.buf; voff = ioff = 0;
        if (!vk_eng_ucpu()) { s_eng_draw_fail = __LINE__; return; }
        memcpy(s_g.ubo.ptr, s_e2.ucpu, vsb);
        memcpy((u8*)s_g.ubo.ptr + s_g.ps_off, s_e2.ucpu + s_g.ps_off, psb);
        dyn_offs[0] = 0u;
        dyn_offs[1] = (u32)s_g.ps_off;
        ubuf = s_g.ubo.buf;
        set = vk_eng_write_descriptors(P);
        if (!set) { s_eng_draw_fail = __LINE__; return; }
        if (vk_begin()) { s_eng_draw_fail = __LINE__; return; }
    }
    /* This draw can sample textures uploaded by a transfer or images rendered
     * by an earlier pass. The fence protects host staging reuse; this memory
     * dependency makes those writes visible to the shaders and attachments.
     * A batched draw into the pass still open for the same framebuffer needs
     * neither: nothing was recorded since the draw before it (VK_RP_MERGE). */
    /* Deferred clears, second half: the attachments kept above, cleared inside
     * the pass below. */
    VkClearAttachment ca[RSX_BE_MAX_COLOR_TARGETS + 1];
    VkClearValue clear_vals[RSX_BE_MAX_COLOR_TARGETS + 1];
    memset(clear_vals, 0, sizeof clear_vals);
    u32 clear_mask = 0;
    u32 nca = 0;
    for (u32 k = 0; k < clr_nkeep; k++) {
        vk_eng_obj* o = &s_eobj[clr_keep[k]];
        if (!o->clr_pending) continue;
        if (o->kind == VK_ENG_COLOR) {
            u32 slot = 0;
            for (u32 i = 0; i < n; i++) if (s_eng_bound.rt[i] == clr_keep[k]) slot = i;
            ca[nca].aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            ca[nca].colorAttachment = slot;
            clear_mask |= (1u << slot);
            clear_vals[slot] = o->clr_value;
        } else {
            ca[nca].aspectMask = o->clr_aspect;
            ca[nca].colorAttachment = 0;
            if (o->clr_aspect & VK_IMAGE_ASPECT_DEPTH_BIT) clear_mask |= 16u;
            if (o->clr_aspect & VK_IMAGE_ASPECT_STENCIL_BIT) clear_mask |= 32u;
            clear_vals[n] = o->clr_value;
        }
        ca[nca].clearValue = o->clr_value;
        nca++;
        vk_clr_forget(clr_keep[k]);
    }
    const int use_rp_clear = (nca > 0 && clear_mask != 0 && vk_rp_clear_op_on());
    const int wide_lim = (fw > 1280u) ? vk_rp_merge_wide_max() : 0;
    const int merge = batched && vk_rp_merge_on() && (wide_lim != 1);
    const int wide_cap_hit = (wide_lim > 1 && s_rp.open && s_rp.draws >= (u32)wide_lim);
    if (use_rp_clear || wide_cap_hit ||
        !(merge && s_rp.open && s_rp.cb == s_vk.cmd && s_rp.rp == rp && s_rp.fb == fb &&
          s_rp.w == fw && s_rp.h == fh)) {
        const int same_fb_chain = (!use_rp_clear && s_rp.cb == s_vk.cmd && s_rp.last_fb == fb &&
                                   vk_opt_layout_on());
        vk_rp_close_on(s_vk.cmd);
        if (!same_fb_chain) vk_cmd_after_everything(s_vk.cmd);
        VkRenderPass rp_begin = use_rp_clear ? vk_eng_render_pass_ex(P->rt_fmt, n, clear_mask, rp_kind) : rp;
        if (!rp_begin) rp_begin = rp;
        VkRenderPassBeginInfo rbi = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                                      .renderPass = rp_begin, .framebuffer = fb,
                                      .renderArea = { { 0, 0 }, { fw, fh } },
                                      .clearValueCount = (rp_begin != rp) ? (n + 1u) : 0u,
                                      .pClearValues = (rp_begin != rp) ? clear_vals : NULL };
        pvkCmdBeginRenderPass(s_vk.cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        if (use_rp_clear) s_pp_rp_clear_begun++;
        const int sm = vk_force_sysmem_mode();
        if (sm == 1 || (sm == 2 && fw > 1280u)) {
            VkMemoryBarrier mb = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                                 VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
            };
            (pvkCmdPipelineBarrier)(s_vk.cmd,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
                0, 1, &mb, 0, NULL, 0, NULL);
        }
        if (rp_begin != rp) nca = 0;
        s_rp.draws = 0;
        s_rp.cb = s_vk.cmd;
        s_rp.last_fb = fb;
        if (merge) {
            s_rp.rp = rp; s_rp.fb = fb; s_rp.w = fw; s_rp.h = fh;
            s_rp.open = 1;
        }
    } else if (vk_force_sysmem_mode() == 3 && fw > 1280u && s_rp.draws == 1u) {
        /* Emit a non-BY_REGION global barrier AFTER draw 0 has written color/depth,
         * so Qualcomm QGL cannot optimize it away as a pre-draw no-op and must
         * execute the wide render pass in Direct (SYSMEM) mode. */
        VkMemoryBarrier mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                             VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
        };
        (pvkCmdPipelineBarrier)(s_vk.cmd,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
            0, 1, &mb, 0, NULL, 0, NULL);
    }
    s_rp.draws++;
    if (nca) {
        /* The whole image: a pending clear is kept for the in-pass path only
         * when the attachment is exactly the render area's size. */
        VkClearRect cr = { .rect = { { 0, 0 }, { fw, fh } }, .baseArrayLayer = 0, .layerCount = 1 };
        pvkCmdClearAttachments(s_vk.cmd, nca, ca, 1, &cr);
    }
    if (P->fbf_mask) {
        s_pp_fbf++;
        /* The barrier route: what this pass wrote so far (its earlier draws,
         * the clear just above) made visible to this draw's attachment reads
         * -- the render pass's BY_REGION self-dependency. The first draw of a
         * pass reads what was there when it began and needs none; with
         * rasterization-order access no draw does. */
        if (!s_vk.roaa_ok && (s_rp.draws > 1u || nca)) {
            VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                   .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                   .dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT };
            (pvkCmdPipelineBarrier)(s_vk.cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                    VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_DEPENDENCY_BY_REGION_BIT,
                                    1, &mb, 0, NULL, 0, NULL);
            s_pp_fbf_barriers++;
        }
    }
    if (s_ds_on < 0) {
        const char* e = getenv("VK_STATE_FILTER");
        s_ds_on = !(e && *e == '0');
        VK_LOG("redundant draw-state filter: %s\n", s_ds_on ? "on" : "off");
    }
    /* Valid only if the last state recorded into this command buffer was ours. */
    const int known = s_ds_on && s_ds.cb == s_vk.cmd;
    if (!known) { memset(&s_ds, 0, sizeof s_ds); }
    s_ds_calls += 9;
    if (!known || s_ds.pipe != pipe) {
        (pvkCmdBindPipeline)(s_vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        s_ds.pipe = pipe;
    } else s_ds_skipped++;
    VkViewport vp = { 0.0f, 0.0f, (float)w, (float)h, 0.0f, 1.0f };
    if (s_e2.have_vp && s_e2.vp[2] > 0.0f && s_e2.vp[3] > 0.0f) {
        vp.x = s_e2.vp[0]; vp.y = s_e2.vp[1]; vp.width = s_e2.vp[2]; vp.height = s_e2.vp[3];
    }
    VkRect2D sc = { { 0, 0 }, { fw, fh } };
    if (s_e2.have_sc) {                       /* clamped: Vulkan rejects negative or over-size */
        u32 x0 = s_e2.sc[0] < fw ? s_e2.sc[0] : fw, y0 = s_e2.sc[1] < fh ? s_e2.sc[1] : fh;
        u32 x1 = s_e2.sc[0] + s_e2.sc[2], y1 = s_e2.sc[1] + s_e2.sc[3];
        if (x1 > fw) x1 = fw;
        if (y1 > fh) y1 = fh;
        sc.offset.x = (int32_t)x0; sc.offset.y = (int32_t)y0;
        sc.extent.width = x1 > x0 ? x1 - x0 : 0; sc.extent.height = y1 > y0 ? y1 - y0 : 0;
    }
    /* Compared field by field (memcmp would see padding and -0.0 == +0.0 is
     * the same state anyway). */
    if (!known || memcmp(&s_ds.vp, &vp, sizeof vp)) {
        (pvkCmdSetViewport)(s_vk.cmd, 0, 1, &vp); s_ds.vp = vp;
    } else s_ds_skipped++;
    if (!known || memcmp(&s_ds.sc, &sc, sizeof sc)) {
        (pvkCmdSetScissor)(s_vk.cmd, 0, 1, &sc); s_ds.sc = sc;
    } else s_ds_skipped++;
    const u32 sref = s_e2.stencil_ref & 0xFFu;
    if (!known || s_ds.sref != sref) {
        (pvkCmdSetStencilReference)(s_vk.cmd, VK_STENCIL_FACE_FRONT_AND_BACK, sref); s_ds.sref = sref;
    } else s_ds_skipped++;
    if (!known || memcmp(s_ds.blend, s_e2.blend_color, sizeof s_ds.blend)) {
        (pvkCmdSetBlendConstants)(s_vk.cmd, s_e2.blend_color);
        memcpy(s_ds.blend, s_e2.blend_color, sizeof s_ds.blend);
    } else s_ds_skipped++;
    if (s_vk.depth_bounds_ok) {
        if (!known || s_ds.db[0] != s_e2.depth_bounds[0] || s_ds.db[1] != s_e2.depth_bounds[1]) {
            (pvkCmdSetDepthBounds)(s_vk.cmd, s_e2.depth_bounds[0], s_e2.depth_bounds[1]);
            s_ds.db[0] = s_e2.depth_bounds[0]; s_ds.db[1] = s_e2.depth_bounds[1];
        } else s_ds_skipped++;
    }
    if (!known || memcmp(s_ds.bias, s_e2.depth_bias, sizeof s_ds.bias)) {
        (pvkCmdSetDepthBias)(s_vk.cmd, s_e2.depth_bias[0], 0.0f, s_e2.depth_bias[1]);
        memcpy(s_ds.bias, s_e2.depth_bias, sizeof s_ds.bias);
    } else s_ds_skipped++;
    const VkPipelineLayout lay = P->fbf_mask ? vk_fbf_pipe_layout(P->cube_mask != 0)
                                             : vk_eng_pipe_layout(P->cube_mask != 0);
    /* The input attachments' set is known bound only under the layout it was
     * bound through. */
    const int lay_changed = !known || s_ds.lay != lay;
    if (s_ss.on == 1) {
        /* Set 0 (the constants, two descriptors) follows the dynamic offsets;
         * set 1 (the textures) only the material. Rebinding set 0 through the
         * same layout leaves set 1 bound. */
        const VkDescriptorSet us = vk_ss_uset(ubuf);
        if (!us) { s_eng_draw_fail = __LINE__; return; }
        if (!known || s_ds.lay != lay || s_ds.uset != us ||
            s_ds.dyn[0] != dyn_offs[0] || s_ds.dyn[1] != dyn_offs[1]) {
            (pvkCmdBindDescriptorSets)(s_vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, lay, 0, 1, &us, 2, dyn_offs);
            s_ds.uset = us; s_ds.dyn[0] = dyn_offs[0]; s_ds.dyn[1] = dyn_offs[1];
        } else s_ds_skipped++;
        if (!known || s_ds.lay != lay || s_ds.set != set) {
            (pvkCmdBindDescriptorSets)(s_vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, lay, 1, 1, &set, 0, NULL);
            s_ds.set = set;
        } else s_ds_skipped++;
        s_ds.lay = lay;
    } else if (!known || s_ds.lay != lay || s_ds.set != set ||
        s_ds.dyn[0] != dyn_offs[0] || s_ds.dyn[1] != dyn_offs[1]) {
        (pvkCmdBindDescriptorSets)(s_vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, lay, 0, 1, &set, 2, dyn_offs);
        s_ds.lay = lay; s_ds.set = set; s_ds.dyn[0] = dyn_offs[0]; s_ds.dyn[1] = dyn_offs[1];
    } else s_ds_skipped++;
    if (lay_changed) s_ds.fset = VK_NULL_HANDLE;
    if (fset && s_ds.fset != fset) {
        (pvkCmdBindDescriptorSets)(s_vk.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, lay,
                                   s_ss.on == 1 ? 2u : 1u, 1, &fset, 0, NULL);
        s_ds.fset = fset;
    }
    if (s_xvb) { vbuf = s_xvb; voff = s_xvb_off; }
    if (s_xib) { ibuf = s_xib; ioff = s_xib_off; }
    /* VK_IB_FIRSTINDEX=1 (off by default): a batched draw's index list is a
     * 4-byte-aligned range of a buffer many draws share (the batch's index
     * ring, or the vertex pool with VK_INDEX_CACHE), so the buffer is bound
     * once at offset 0 and each draw names its range with firstIndex. The
     * state filter then drops vkCmdBindIndexBuffer for every draw but the
     * first of a command buffer (~7900 driver calls a frame at inFAMOUS 2's
     * pier). The same index words are read; firstIndex is not visible to a
     * shader (unlike vertexOffset, which is why the vertex buffer keeps its
     * per-draw bind). */
    u32 first_index = 0;
    if (indexed && batched && vk_ib_first_on() && !(ioff & 3u) && (ioff >> 2) <= 0x7FFFFFFFu) {
        first_index = (u32)(ioff >> 2); ioff = 0;
    }
    if (!known || !s_ds.have_vb || s_ds.vb != vbuf || s_ds.voff != voff) {
        (pvkCmdBindVertexBuffers)(s_vk.cmd, 0, 1, &vbuf, &voff);
        s_ds.vb = vbuf; s_ds.voff = voff; s_ds.have_vb = 1;
    } else s_ds_skipped++;
    s_ds.cb = s_ds_on ? s_vk.cmd : VK_NULL_HANDLE;
    if (indexed) {
        if (!known || !s_ds.have_ib || s_ds.ib != ibuf || s_ds.ioff != ioff) {
            (pvkCmdBindIndexBuffer)(s_vk.cmd, ibuf, ioff, VK_INDEX_TYPE_UINT32);
            s_ds.ib = ibuf; s_ds.ioff = ioff; s_ds.have_ib = 1;
        } else s_ds_skipped++;
        pvkCmdDrawIndexed(s_vk.cmd, index_count, 1, first_index, 0, 0);
    } else {
        pvkCmdDraw(s_vk.cmd, vertex_count, 1, 0, 0);
    }
    if (!merge) pvkCmdEndRenderPass(s_vk.cmd);   /* merged: left open for the next draw */
    if (!batched) {
        if (vk_submit_and_wait() == 0) s_g.draws++;
        return;
    }
    s_g.draws++;
    s_eb.draws++;
    s_pp_rp_draws++;
    if (++s_eb_pending >= s_eb.max_draws) vk_eng_flush_cap();
    else if (s_eb.sub_max && s_rcb_phase && ++s_eb.sub_draws >= s_eb.sub_max) {
        /* VK_SUB_PASS_ALIGN=N: a sub-buffer that is due while a merged pass is
         * still open waits for the pass to end by itself (see the top of the
         * batched path), for at most N times the sub-buffer size. */
        const u32 al = vk_sub_pass_align();
        if (al > 1u && s_rp.open && s_rp.cb == s_vk.cmd && s_eb.sub_draws < s_eb.sub_max * al)
            s_pp_sub_deferred++;
        else
            vk_eb_sub_submit();
    }
}

/* Z24S8 stored and read as A8R8G8B8 becomes R=Z[15:8], G=Z[7:0],
 * B=0, A=Z[23:16]. Multiplication by 2^24 is exact in float, so do
 * the final rounding without the extra rounding of d * (2^24 - 1). */
static void vk_eng_draw_vbuf(void* user, rsx_topology topology, u32 vbuf, u32 vertex_count,
                             u32 stride, const u32* indices, u32 index_count)
{
    if (!vbuf || vbuf >= VK_VB_MAXH || !s_vbh[vbuf].used || s_vbp_state != 1) return;
    if ((VkDeviceSize)vertex_count * stride > s_vbh[vbuf].size) return;
    s_xvb = s_vbp.buf; s_xvb_off = s_vbh[vbuf].off;
    vk_eng_draw(user, topology, NULL, vertex_count, stride, indices, index_count);
    s_xvb = VK_NULL_HANDLE; s_xvb_off = 0;
}

/* draw_vbuf with the indices in the pool as well (index_count u32s). */
static void vk_eng_draw_vbuf_ib(void* user, rsx_topology topology, u32 vbuf, u32 vertex_count,
                                u32 stride, u32 ibuf, u32 index_count)
{
    if (!vbuf || vbuf >= VK_VB_MAXH || !s_vbh[vbuf].used || s_vbp_state != 1) return;
    if ((VkDeviceSize)vertex_count * stride > s_vbh[vbuf].size) return;
    if (!ibuf || ibuf >= VK_VB_MAXH || !s_vbh[ibuf].used || !index_count) return;
    if ((VkDeviceSize)index_count * 4u > s_vbh[ibuf].size) return;
    s_xvb = s_vbp.buf; s_xvb_off = s_vbh[vbuf].off;
    s_xib = s_vbp.buf; s_xib_off = s_vbh[ibuf].off;
    vk_eng_draw(user, topology, NULL, vertex_count, stride, NULL, index_count);
    s_xvb = VK_NULL_HANDLE; s_xvb_off = 0;
    s_xib = VK_NULL_HANDLE; s_xib_off = 0;
}

static const char s_vk_depth_argb[] =
    "Texture2D    rsx_tex[16] : register(t0);\n"
    "uint quantize(float d) {\n"
    "    if (!(d > 0.0)) return 0;\n"
    "    if (d >= 1.0) return 16777215u;\n"
    "    precise float shifted = d * 16777216.0;\n"
    "    uint whole = (uint)shifted;\n"
    "    if (d >= 0.5) return whole - (d > 0.5 ? 1u : 0u);\n"
    "    precise float rest = shifted - (float)whole - 0.5;\n"
    "    return whole + (rest >= d ? 1u : 0u);\n"
    "}\n"
    "float4 main(float4 p : SV_Position) : SV_Target0 {\n"
    "    uint v = quantize(rsx_tex[0].Load(int3(int2(p.xy), 0)).r);\n"
    "    return float4((v >> 8) & 255u, v & 255u, 0u, v >> 16) / 255.0;\n"
    "}\n";

static u32 vk_eng_depth_as_color(void* user, u32 depth, u32 w, u32 h, u32 rsx_fmt)
{
    vk_clr_resolve(depth);
    vk_eng_obj* z = vk_eng_get(depth, VK_ENG_DEPTH);
    if (rsx_fmt != RSX_TEX_FMT_A8R8G8B8 || !z || !z->depth_sample ||
        !w || !h || w > z->lw || h > z->lh)
        return 0;
    const rsx_be_format format = RSX_BE_FMT_R8G8B8A8;
    if (!s_e2.depth_color_pipeline) {
        static const char vs[] =
            "float4 main(float4 p : ATTR0) : SV_Position { return p; }\n";
        const rsx_be_render_state state = { .color_mask = 0x01010101u };
        const rsx_vertex_layout_plan layout = { .mask = 1, .stride = 16, .count = 1 };
        s_e2.depth_color_pipeline = vk_eng_pipeline_create(user, vs, s_vk_depth_argb,
                                                          &state, &layout, 16, format, 1);
        if (!s_e2.depth_color_pipeline) s_e2.depth_color_pipeline = UINT32_MAX;
        else vk_eng_pipeline_set_sync(s_e2.depth_color_pipeline);
    }
    if (s_e2.depth_color_pipeline == UINT32_MAX) return 0;

    const vk_eng_obj* old = vk_eng_get(z->depth_color, VK_ENG_COLOR);
    const int reuse = old && old->lw == w && old->lh == h;
    const u32 target = reuse ? z->depth_color
                             : vk_eng_color_target_create(user, format, w, h, NULL, 0);
    if (!target) return 0;

    /* The caller resolves textures before binding the guest draw, which
     * replaces these bindings. Sampling uses a depth-only view while the
     * conversion itself binds a separate scratch depth attachment. */
    static const float vertices[][4] = { {-1,-1,0,1}, {3,-1,0,1}, {-1,3,0,1} };
    const u32 textures[RSX_BE_MAX_TEXTURES] = { z->depth_sample };
    const rsx_be_sampler_desc samplers[RSX_BE_MAX_TEXTURES] = {0};
    vk_eng_bind_targets(user, &target, 1, 0);
    vk_eng_bind_pipeline(user, s_e2.depth_color_pipeline);
    vk_eng_bind_textures(user, textures, samplers, 1);
    vk_eng_set_viewport(user, 0, 0, (float)w, (float)h);
    vk_eng_set_scissor(user, 0, 0, w, h);

    const u32 draws_before = s_g.draws;
    vk_eng_draw(user, RSX_TOPOLOGY_TRIANGLES, vertices, 3, 16, NULL, 0);
    if (s_g.draws == draws_before) {
        if (!reuse) vk_eng_release(user, target);
        return 0;
    }
    /* The depth owns its colour copy (depth_snapshot_rgba8's contract): an
     * older one of another size goes now, the last one with the depth. */
    if (!reuse && z->depth_color && vk_eng_get(z->depth_color, VK_ENG_COLOR))
        vk_eng_release(user, z->depth_color);
    z->depth_color = target;
    return target;
}

/* The engine's bindings, kept across a draw the backend makes for itself:
 * Resistance's engine asks for these copies between binding a draw's state
 * and drawing it (the PES engine resolved them first). */
typedef struct {
    u32 rt[RSX_BE_MAX_COLOR_TARGETS], nrt, depth;
    u32 pipeline, tex[RSX_BE_MAX_TEXTURES], tex_mask;
    rsx_be_sampler_desc samp[RSX_BE_MAX_TEXTURES];
    float vp[4];
    u32 sc[4];
    int have_vp, have_sc;
} vk_eng_saved_state;

static void vk_eng_state_save(vk_eng_saved_state* s)
{
    memcpy(s->rt, s_eng_bound.rt, sizeof s->rt);
    s->nrt = s_eng_bound.nrt; s->depth = s_eng_bound.depth;
    s->pipeline = s_e2.pipeline; s->tex_mask = s_e2.tex_mask;
    memcpy(s->tex, s_e2.tex, sizeof s->tex);
    memcpy(s->samp, s_e2.samp, sizeof s->samp);
    memcpy(s->vp, s_e2.vp, sizeof s->vp);
    memcpy(s->sc, s_e2.sc, sizeof s->sc);
    s->have_vp = s_e2.have_vp; s->have_sc = s_e2.have_sc;
}

static void vk_eng_state_restore(const vk_eng_saved_state* s)
{
    memcpy(s_eng_bound.rt, s->rt, sizeof s->rt);
    s_eng_bound.nrt = s->nrt; s_eng_bound.depth = s->depth;
    s_e2.pipeline = s->pipeline; s_e2.tex_mask = s->tex_mask;
    memcpy(s_e2.tex, s->tex, sizeof s->tex);
    memcpy(s_e2.samp, s->samp, sizeof s->samp);
    memcpy(s_e2.vp, s->vp, sizeof s->vp);
    memcpy(s_e2.sc, s->sc, sizeof s->sc);
    s_e2.have_vp = s->have_vp; s_e2.have_sc = s->have_sc;
}

/* rsx_draw_backend.depth_snapshot_rgba8: the Z24S8 bytes as R,G,B,A8 (R =
 * D[15:8], G = D[7:0], B = 0, A = D[23:16]), which is depth_as_color's
 * A8R8G8B8 case. Without it the engine stored the depth through guest memory
 * and read it back, and Resistance's half-resolution depth copy (its fog and
 * soft particles read it) came out black or a frame stale on Vulkan. */
static u32 vk_eng_depth_snapshot_rgba8(void* user, u32 depth, u32 w, u32 h)
{
    vk_eng_saved_state st;
    vk_eng_state_save(&st);
    const u32 t = vk_eng_depth_as_color(user, depth, w, h, RSX_TEX_FMT_A8R8G8B8);
    vk_eng_state_restore(&st);
    return t;
}

/* rsx_draw_backend.copy_rect: destination pixel (dx + i, dy + j) takes texel
 * (floor(sx + i xs), floor(sy + j ys)) of `src` -- an NV3089 scaled blit,
 * point sampled. A quad over the rectangle whose second attribute carries
 * the source position, interpolated linearly, so its value at a pixel
 * centre is exactly sx + i xs; a target bigger than the guest's size
 * (PS3_RES_SCALE) is read at its own scale. One pipeline per destination
 * format; any other format returns 0 and the engine copies through guest
 * memory, as before. */
static const char s_vk_copy_vs[] =
    "struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };\n"
    "O main(float4 p : ATTR0, float4 t : ATTR1) { O o; o.p = p; o.uv = t.xy; return o; }\n";
static const char s_vk_copy_ps[] =
    "Texture2D rsx_tex[16] : register(t0);\n"
    "float4 main(float4 p : SV_Position, float2 uv : TEXCOORD0) : SV_Target0 {\n"
    "    return rsx_tex[0].Load(int3(int2(floor(uv + 0.001)), 0));\n"
    "}\n";
static u32 s_vk_copy_pipe[16];

static int vk_eng_copy_rect(void* user, u32 dst, u32 dx, u32 dy, u32 dw, u32 dh,
                            u32 src, float sx, float sy, float xs, float ys)
{
    vk_eng_obj* d = vk_eng_get(dst, VK_ENG_COLOR);
    const vk_eng_obj* s = (src && src < VK_ENG_MAX_OBJ) ? &s_eobj[src] : NULL;
    if (!d || d->snapshot || !s || !dw || !dh ||
        (s->kind != VK_ENG_TEXTURE && s->kind != VK_ENG_COLOR && s->kind != VK_ENG_VIEW) || s->cube)
        return 0;
    rsx_be_format f;
    switch (d->fmt) {
    case VK_FORMAT_R8G8B8A8_UNORM:      f = RSX_BE_FMT_R8G8B8A8; break;
    case VK_FORMAT_R16G16B16A16_SFLOAT: f = RSX_BE_FMT_R16G16B16A16F; break;
    case VK_FORMAT_R32_SFLOAT:          f = RSX_BE_FMT_R32F; break;
    default: return 0;
    }
    if ((u32)f >= 16) return 0;
    if (!s_vk_copy_pipe[f]) {
        const rsx_be_render_state state = { .color_mask = 0x01010101u };
        const rsx_vertex_layout_plan layout = { .mask = 3, .stride = 32, .count = 2 };
        s_vk_copy_pipe[f] = vk_eng_pipeline_create(user, s_vk_copy_vs, s_vk_copy_ps,
                                                   &state, &layout, 32, f, 1);
        if (!s_vk_copy_pipe[f]) s_vk_copy_pipe[f] = UINT32_MAX;
        else vk_eng_pipeline_set_sync(s_vk_copy_pipe[f]);
    }
    if (s_vk_copy_pipe[f] == UINT32_MAX) return 0;
    const float lw = (float)(d->lw ? d->lw : d->w), lh = (float)(d->lh ? d->lh : d->h);
    /* Source texels at the source image's own scale. */
    const float ssx = s->lw ? (float)s->w / (float)s->lw : 1.0f;
    const float ssy = s->lh ? (float)s->h / (float)s->lh : 1.0f;
    const float x0 = (float)dx, x1 = (float)(dx + dw), y0 = (float)dy, y1 = (float)(dy + dh);
    const float u0 = (sx - 0.5f * xs) * ssx, u1 = (sx + ((float)dw - 0.5f) * xs) * ssx;
    const float v0 = (sy - 0.5f * ys) * ssy, v1 = (sy + ((float)dh - 0.5f) * ys) * ssy;
#define NX(x) (2.0f * (x) / lw - 1.0f)
#define NY(y) (2.0f * (y) / lh - 1.0f)
    const float vtx[6][8] = {
        { NX(x0), NY(y0), 0, 1, u0, v0, 0, 0 }, { NX(x1), NY(y0), 0, 1, u1, v0, 0, 0 },
        { NX(x0), NY(y1), 0, 1, u0, v1, 0, 0 }, { NX(x1), NY(y0), 0, 1, u1, v0, 0, 0 },
        { NX(x1), NY(y1), 0, 1, u1, v1, 0, 0 }, { NX(x0), NY(y1), 0, 1, u0, v1, 0, 0 },
    };
#undef NX
#undef NY
    vk_eng_saved_state st;
    vk_eng_state_save(&st);
    if (s->kind != VK_ENG_TEXTURE) vk_clr_resolve(s->kind == VK_ENG_VIEW ? s->surface : src);
    const u32 textures[RSX_BE_MAX_TEXTURES] = { src };
    const rsx_be_sampler_desc samplers[RSX_BE_MAX_TEXTURES] = {0};
    vk_eng_bind_targets(user, &dst, 1, 0);
    vk_eng_bind_pipeline(user, s_vk_copy_pipe[f]);
    vk_eng_bind_textures(user, textures, samplers, 1);
    vk_eng_set_viewport(user, 0, 0, lw, lh);
    vk_eng_set_scissor(user, dx, dy, dw, dh);
    const u32 draws_before = s_g.draws;
    vk_eng_draw(user, RSX_TOPOLOGY_TRIANGLES, vtx, 6, 32, NULL, 0);
    const int ok = s_g.draws != draws_before;
    vk_eng_state_restore(&st);
    return ok;
}


/* ---- The present's post-processing (PS3_AA, PS3_SHARPEN, PS3_VIBRANCE, PS3_CONTRAST)
 * The Metal presenter's picture options, on Vulkan: passes drawn with the
 * engine backend's own pipelines, targets and draws (as vk_eng_depth_as_color
 * is) on the flipped surface, at the internal resolution, before the frame is
 * reduced to the window.
 *
 *   PS3_AA=smaa        SMAA 1x (Jimenez et al., high preset): luma edges,
 *                      blending weights, neighbourhood blending
 *   PS3_SHARPEN=0..1   AMD FidelityFX CAS (contrast-adaptive sharpening)
 *   PS3_VIBRANCE=-1..1 saturation of the less saturated colours
 *   PS3_CONTRAST=0.5..1.5
 *
 * Sharpening, vibrance and contrast are one pass. Every option off records
 * nothing. Read once. The engine's bindings (targets, pipeline, textures,
 * viewport, scissor, PS constants) are put back afterwards: the engine does
 * not bind again what it believes is bound. A pass that cannot be built logs
 * once and is skipped. Only R8G8B8A8 frames are processed. */
static struct {
    int   read, aa;                  /* aa: 0 off, 1 SMAA */
    float sharpen, vib, con;
    u32   pipe_edge, pipe_weight, pipe_blend, pipe_final;
    int   failed;
    u32   w, h;                      /* the targets' size */
    u32   edges, weights, aa_out, fin, area, search;
} s_post;

static const char s_pp_vs[] = "float4 main(float4 p : ATTR0) : SV_Position { return p; }\n";

#define VK_PP_HEAD \
    "Texture2D    rsx_tex[16]  : register(t0);\n" \
    "SamplerState rsx_samp[16] : register(s0);\n" \
    "cbuffer PSConstants : register(b1) { float4 pc[4]; };\n"

#define VK_PP_SMAA_HEAD VK_PP_HEAD \
    "#define SMAA_RT_METRICS pc[0]\n" \
    "#define SMAA_PRESET_HIGH 1\n" \
    "#define SMAA_CUSTOM_SL 1\n" \
    "#define SMAATexture2D(tex) Texture2D tex\n" \
    "#define SMAATexturePass2D(tex) tex\n" \
    "#define SMAASampleLevelZero(tex, coord) tex.SampleLevel(rsx_samp[0], coord, 0)\n" \
    "#define SMAASampleLevelZeroPoint(tex, coord) tex.SampleLevel(rsx_samp[1], coord, 0)\n" \
    "#define SMAASampleLevelZeroOffset(tex, coord, offset) tex.SampleLevel(rsx_samp[0], coord, 0, offset)\n" \
    "#define SMAASample(tex, coord) tex.Sample(rsx_samp[0], coord)\n" \
    "#define SMAASamplePoint(tex, coord) tex.Sample(rsx_samp[1], coord)\n" \
    "#define SMAASampleOffset(tex, coord, offset) tex.Sample(rsx_samp[0], coord, offset)\n" \
    "#define SMAA_FLATTEN [flatten]\n" \
    "#define SMAA_BRANCH [branch]\n" \
    "#define SMAATexture2DMS2(tex) Texture2DMS<float4, 2> tex\n" \
    "#define SMAALoad(tex, pos, sample) tex.Load(pos, sample)\n" \
    "#define SMAAGather(tex, coord) tex.Gather(rsx_samp[0], coord, 0)\n"

static const char s_pp_edge_tail[] =
    "float4 main(float4 pos : SV_Position) : SV_Target0 {\n"
    "    float2 uv = pos.xy * pc[0].xy;\n"
    "    float4 off[3]; SMAAEdgeDetectionVS(uv, off);\n"
    "    return float4(SMAALumaEdgeDetectionPS(uv, off, rsx_tex[0]), 0.0, 0.0);\n"
    "}\n";
static const char s_pp_weight_tail[] =
    "float4 main(float4 pos : SV_Position) : SV_Target0 {\n"
    "    float2 uv = pos.xy * pc[0].xy;\n"
    "    float2 pix; float4 off[3]; SMAABlendingWeightCalculationVS(uv, pix, off);\n"
    "    return SMAABlendingWeightCalculationPS(uv, pix, off, rsx_tex[1], rsx_tex[2], rsx_tex[3], float4(0, 0, 0, 0));\n"
    "}\n";
static const char s_pp_blend_tail[] =
    "float4 main(float4 pos : SV_Position) : SV_Target0 {\n"
    "    float2 uv = pos.xy * pc[0].xy;\n"
    "    float4 off; SMAANeighborhoodBlendingVS(uv, off);\n"
    "    return SMAANeighborhoodBlendingPS(uv, off, rsx_tex[0], rsx_tex[4]);\n"
    "}\n";
/* CAS (AMD FidelityFX, MIT), the no-scaling form; then vibrance and contrast.
 * pc[1] = (sharpness 0..1, vibrance, contrast, 0). */
static const char s_pp_final[] = VK_PP_HEAD
    "float3 T(int2 p, int2 o) { return rsx_tex[0].Load(int3(p + o, 0)).rgb; }\n"
    "float4 main(float4 pos : SV_Position) : SV_Target0 {\n"
    "    int2 p = int2(pos.xy);\n"
    "    float4 ce = rsx_tex[0].Load(int3(p, 0));\n"
    "    float3 c = ce.rgb;\n"
    "    if (pc[1].x > 0.0) {\n"
    "        float3 a = T(p, int2(-1,-1)), b = T(p, int2(0,-1)), cc = T(p, int2(1,-1));\n"
    "        float3 d = T(p, int2(-1, 0)), e = c,              f = T(p, int2(1, 0));\n"
    "        float3 g = T(p, int2(-1, 1)), h = T(p, int2(0, 1)), i = T(p, int2(1, 1));\n"
    "        float3 mn = min(min(min(d, e), min(f, b)), h);\n"
    "        float3 mn2 = min(mn, min(min(a, cc), min(g, i)));\n"
    "        mn += mn2;\n"
    "        float3 mx = max(max(max(d, e), max(f, b)), h);\n"
    "        float3 mx2 = max(mx, max(max(a, cc), max(g, i)));\n"
    "        mx += mx2;\n"
    "        float3 amp = sqrt(saturate(min(mn, 2.0 - mx) / max(mx, 1e-5)));\n"
    "        float peak = -1.0 / lerp(8.0, 5.0, pc[1].x);\n"
    "        float3 w = amp * peak;\n"
    "        c = saturate(((b + d + f + h) * w + e) / (1.0 + 4.0 * w));\n"
    "    }\n"
    "    if (pc[1].y != 0.0) {\n"
    "        float l = dot(c, float3(0.2126, 0.7152, 0.0722));\n"
    "        float sat = max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));\n"
    "        c = saturate(lerp(l.xxx, c, 1.0 + pc[1].y * (1.0 - sat)));\n"
    "    }\n"
    "    c = saturate((c - 0.5) * pc[1].z + 0.5);\n"
    "    return float4(c, ce.a);\n"
    "}\n";

static int vk_pp_ieq(const char* a, const char* b)
{
    for (; *a && *b; a++, b++) {
        char x = *a, y = *b;
        if (x >= 'A' && x <= 'Z') x = (char)(x - 'A' + 'a');
        if (y >= 'A' && y <= 'Z') y = (char)(y - 'A' + 'a');
        if (x != y) return 0;
    }
    return *a == *b;
}

static void vk_pp_read(void)
{
    if (s_post.read) return;
    s_post.read = 1;
    const char* e = getenv("PS3_AA");
    s_post.aa = e && vk_pp_ieq(e, "smaa") ? 1 : 0;
    if (e && *e && !s_post.aa && !vk_pp_ieq(e, "off") && strcmp(e, "0"))
        VK_LOG("PS3_AA=%s: only smaa on Vulkan; off\n", e);
    e = getenv("PS3_SHARPEN");
    { const double v = e && *e ? atof(e) : 0.0; s_post.sharpen = !(v > 0.0) ? 0.0f : v > 1.0 ? 1.0f : (float)v; }
    e = getenv("PS3_VIBRANCE");
    { const double v = e && *e ? atof(e) : 0.0; s_post.vib = !(v == v) ? 0.0f : v < -1.0 ? -1.0f : v > 1.0 ? 1.0f : (float)v; }
    e = getenv("PS3_CONTRAST");
    { const double v = e && *e ? atof(e) : 1.0; s_post.con = !(v > 0.0) ? 1.0f : v < 0.5 ? 0.5f : v > 1.5 ? 1.5f : (float)v; }
    if (s_post.aa || s_post.sharpen > 0.0f || s_post.vib != 0.0f || s_post.con != 1.0f)
        VK_LOG("picture: AA %s, sharpen %.2f, vibrance %.2f, contrast %.2f\n",
               s_post.aa ? "SMAA" : "off", (double)s_post.sharpen, (double)s_post.vib, (double)s_post.con);
}

/* A colour target of exactly w x h (not scaled by PS3_RES_SCALE). */
static u32 vk_pp_target(void* user, u32 w, u32 h, const void* seed, u32 seed_row_bytes)
{
    const int rs = s_rs_on;
    s_rs_on = 0;
    const u32 t = vk_eng_color_target_create(user, RSX_BE_FMT_R8G8B8A8, w, h, seed, seed_row_bytes);
    if (t) { s_eobj[t].lw = w; s_eobj[t].lh = h; }
    s_rs_on = rs;
    return t;
}

static u32 vk_pp_pipeline(void* user, const char* ps)
{
    const rsx_be_render_state state = { .color_mask = 0x01010101u };
    const rsx_vertex_layout_plan layout = { .mask = 1, .stride = 16, .count = 1 };
    const u32 h = vk_eng_pipeline_create(user, s_pp_vs, ps, &state, &layout, 16, RSX_BE_FMT_R8G8B8A8, 1);
    vk_eng_pipeline_set_sync(h);
    return h;
}

static char* vk_pp_smaa_text(const char* tail)
{
    const size_t n = sizeof VK_PP_SMAA_HEAD + sizeof kSmaaSrc + strlen(tail) + 4;
    char* t = (char*)malloc(n);
    if (t) snprintf(t, n, "%s%s\n%s", VK_PP_SMAA_HEAD, kSmaaSrc, tail);
    return t;
}

static int vk_pp_build(void* user)
{
    if (s_post.failed) return -1;
    if (s_post.aa && !s_post.pipe_edge) {
        char* a = vk_pp_smaa_text(s_pp_edge_tail);
        char* b = vk_pp_smaa_text(s_pp_weight_tail);
        char* c = vk_pp_smaa_text(s_pp_blend_tail);
        if (a && b && c) {
            s_post.pipe_edge = vk_pp_pipeline(user, a);
            s_post.pipe_weight = vk_pp_pipeline(user, b);
            s_post.pipe_blend = vk_pp_pipeline(user, c);
        }
        free(a); free(b); free(c);
        if (!s_post.pipe_edge || !s_post.pipe_weight || !s_post.pipe_blend) {
            VK_LOG("picture: the SMAA passes could not be built; SMAA off\n");
            s_post.aa = 0;
        } else {
            /* SMAA's look-up tables, as colour targets (sampled without a crossbar). */
            u8* rgba = (u8*)calloc((size_t)AREATEX_WIDTH * AREATEX_HEIGHT, 4);
            if (rgba) {
                for (u32 i = 0; i < AREATEX_WIDTH * AREATEX_HEIGHT; i++) {
                    rgba[i * 4 + 0] = areaTexBytes[i * 2 + 0];
                    rgba[i * 4 + 1] = areaTexBytes[i * 2 + 1];
                }
                s_post.area = vk_pp_target(user, AREATEX_WIDTH, AREATEX_HEIGHT, rgba, AREATEX_WIDTH * 4);
                free(rgba);
            }
            rgba = (u8*)calloc((size_t)SEARCHTEX_WIDTH * SEARCHTEX_HEIGHT, 4);
            if (rgba) {
                for (u32 i = 0; i < SEARCHTEX_WIDTH * SEARCHTEX_HEIGHT; i++)
                    rgba[i * 4 + 0] = rgba[i * 4 + 1] = rgba[i * 4 + 2] = rgba[i * 4 + 3] = searchTexBytes[i];
                s_post.search = vk_pp_target(user, SEARCHTEX_WIDTH, SEARCHTEX_HEIGHT, rgba, SEARCHTEX_WIDTH * 4);
                free(rgba);
            }
            if (!s_post.area || !s_post.search) { VK_LOG("picture: no SMAA tables; SMAA off\n"); s_post.aa = 0; }
        }
    }
    const int want_final = s_post.sharpen > 0.0f || s_post.vib != 0.0f || s_post.con != 1.0f;
    if (want_final && !s_post.pipe_final) {
        s_post.pipe_final = vk_pp_pipeline(user, s_pp_final);
        if (!s_post.pipe_final) VK_LOG("picture: the sharpen/colour pass could not be built; off\n");
    }
    if (!s_post.aa && !s_post.pipe_final) { s_post.failed = 1; return -1; }
    return 0;
}

static int vk_pp_targets(void* user, u32 w, u32 h)
{
    if (s_post.w == w && s_post.h == h) return 0;
    u32* const all[] = { &s_post.edges, &s_post.weights, &s_post.aa_out, &s_post.fin };
    for (u32 i = 0; i < 4; i++) if (*all[i]) { vk_eng_release(user, *all[i]); *all[i] = 0; }
    s_post.w = s_post.h = 0;
    if (s_post.aa && (!(s_post.edges = vk_pp_target(user, w, h, NULL, 0)) ||
                    !(s_post.weights = vk_pp_target(user, w, h, NULL, 0)) ||
                    !(s_post.aa_out = vk_pp_target(user, w, h, NULL, 0)))) return -1;
    if (s_post.pipe_final && !(s_post.fin = vk_pp_target(user, w, h, NULL, 0))) return -1;
    s_post.w = w; s_post.h = h;
    return 0;
}

/* One full-screen pass into `out` at its own size. */
static void vk_pp_pass(void* user, u32 pipe, u32 out, const u32 tex[RSX_BE_MAX_TEXTURES], const float pc[16])
{
    static const float tri[][4] = { {-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1} };
    rsx_be_sampler_desc smp[RSX_BE_MAX_TEXTURES];
    memset(smp, 0, sizeof smp);
    u32 mask = 0;
    for (u32 u = 0; u < RSX_BE_MAX_TEXTURES; u++) {
        smp[u].wrap_s = smp[u].wrap_t = smp[u].wrap_r = 3;   /* clamp to edge */
        smp[u].min_linear = smp[u].mag_linear = (u != 1);    /* unit 1: SMAA's point sampler */
        smp[u].max_lod = 0.0f;
        if (tex[u]) mask |= 1u << u;
    }
    /* SMAA samples its edges and weights through unit 0's linear sampler as
     * well as point-sampled; unit 1 is bound to the same image as 0 when free. */
    u32 t[RSX_BE_MAX_TEXTURES];
    memcpy(t, tex, sizeof t);
    vk_eng_bind_targets(user, &out, 1, 0);
    vk_eng_bind_pipeline(user, pipe);
    vk_eng_bind_textures(user, t, smp, mask);
    vk_eng_bind_ps_constants(user, pc, 64);
    const vk_eng_obj* o = vk_eng_get(out, VK_ENG_COLOR);
    s_e2.vp[0] = 0.0f; s_e2.vp[1] = 0.0f; s_e2.vp[2] = (float)o->w; s_e2.vp[3] = (float)o->h; s_e2.have_vp = 1;
    s_e2.sc[0] = 0; s_e2.sc[1] = 0; s_e2.sc[2] = o->w; s_e2.sc[3] = o->h; s_e2.have_sc = 1;
    vk_eng_draw(user, RSX_TOPOLOGY_TRIANGLES, tri, 3, 16, NULL, 0);
}

static u32 vk_post_frame(void* user, u32 surface)
{
    vk_pp_read();
    if (!s_post.aa && !(s_post.sharpen > 0.0f) && s_post.vib == 0.0f && s_post.con == 1.0f) return surface;
    if (s_post.failed || !s_g.on) return surface;
    const vk_eng_obj* o = vk_eng_get(surface, VK_ENG_COLOR);
    if (!o || o->fmt != VK_FORMAT_R8G8B8A8_UNORM) return surface;
    const u32 w = o->w, h = o->h;
    if (vk_pp_build(user) || vk_pp_targets(user, w, h)) return surface;

    /* What the engine has bound, put back after. */
    const struct vk_eng_bound_save { u8 b[sizeof s_eng_bound]; } bound_save = *(const struct vk_eng_bound_save*)&s_eng_bound;
    const u32 pipe = s_e2.pipeline, vsb = s_e2.vs_bytes, psb = s_e2.ps_bytes, tmask = s_e2.tex_mask;
    u32 tex[RSX_BE_MAX_TEXTURES];
    rsx_be_sampler_desc samp[RSX_BE_MAX_TEXTURES];
    memcpy(tex, s_e2.tex, sizeof tex);
    memcpy(samp, s_e2.samp, sizeof samp);
    float vp[4]; u32 sc[4];
    memcpy(vp, s_e2.vp, sizeof vp); memcpy(sc, s_e2.sc, sizeof sc);
    const int hvp = s_e2.have_vp, hsc = s_e2.have_sc;
    u8 pcs[64];
    u8* const pcu = vk_eng_ucpu() ? vk_eng_ucpu() + s_g.ps_off : NULL;
    if (pcu) memcpy(pcs, pcu, sizeof pcs);

    float pc[16] = { 1.0f / (float)w, 1.0f / (float)h, (float)w, (float)h,
                     s_post.sharpen, s_post.vib, s_post.con, 0.0f };
    u32 cur = surface;
    if (s_post.aa) {
        static const float zero[4] = { 0, 0, 0, 0 };
        u32 t[RSX_BE_MAX_TEXTURES] = { 0 };
        vk_eng_clear_color(user, s_post.edges, zero);
        t[0] = cur;
        vk_pp_pass(user, s_post.pipe_edge, s_post.edges, t, pc);
        memset(t, 0, sizeof t);
        t[1] = s_post.edges; t[2] = s_post.area; t[3] = s_post.search;
        vk_eng_clear_color(user, s_post.weights, zero);
        vk_pp_pass(user, s_post.pipe_weight, s_post.weights, t, pc);
        memset(t, 0, sizeof t);
        t[0] = cur; t[4] = s_post.weights;
        vk_pp_pass(user, s_post.pipe_blend, s_post.aa_out, t, pc);
        cur = s_post.aa_out;
    }
    if (s_post.pipe_final) {
        u32 t[RSX_BE_MAX_TEXTURES] = { 0 };
        t[0] = cur;
        vk_pp_pass(user, s_post.pipe_final, s_post.fin, t, pc);
        cur = s_post.fin;
    }

    *(struct vk_eng_bound_save*)&s_eng_bound = bound_save;
    s_e2.pipeline = pipe; s_e2.vs_bytes = vsb; s_e2.ps_bytes = psb; s_e2.tex_mask = tmask;
    memcpy(s_e2.tex, tex, sizeof tex);
    memcpy(s_e2.samp, samp, sizeof samp);
    memcpy(s_e2.vp, vp, sizeof vp); memcpy(s_e2.sc, sc, sizeof sc);
    s_e2.have_vp = hvp; s_e2.have_sc = hsc;
    if (pcu) memcpy(pcu, pcs, sizeof pcs);
    return cur;
}

#ifdef RSX_BE_INFAMOUS_ENGINE
/* ---- inFAMOUS 2's light and SSAO passes on the GPU --------------------------
 * rsx_draw_backend.light_pass / ssao_pass: the Metal backend's eng_light_fs and
 * ssao_*_fs, as HLSL through the same glslang path the guest programs take, so
 * the title's SPU light job and SSAO job (the port's gpu_light.c, gpu_ssao.c)
 * run as a few full-screen passes instead of on the SPU threads. On the tablet
 * that is the difference between a CPU-bound frame and a GPU one.
 *
 * Each pass is drawn with the engine backend's own pipelines, targets and
 * draws (as the post passes are), in stream order, and the engine's bindings
 * and PS constants are put back afterwards. The targets persist across frames.
 * The SPU's reciprocal estimate is reproduced bit for bit in 32-bit integer
 * arithmetic (Metal uses 64-bit; Adreno need not have it); fused multiply-adds
 * are `mad`, which glslang emits as Fma.
 *
 * A pass that cannot be built logs once and reports 0: the engine then keeps
 * the job's own result path (the port's hooks see no texture). */
static const char s_vk_gl_ps[] =
    "Texture2D    rsx_tex[16]  : register(t0);\n"
    "SamplerState rsx_samp[16] : register(s0);\n"
    "cbuffer PSConstants : register(b1) { float4 m[4]; float4 misc; float4 L[512]; };\n"
    "struct O { float4 d : SV_Target0; float4 s : SV_Target1; };\n"
    "O main(float4 pos : SV_Position) {\n"
    "    int2 px = int2(pos.xy);\n"
    "    O o; o.d = float4(0, 0, 0, 0); o.s = float4(0, 0, 0, 0);\n"
    "    uint z24 = uint(clamp(rsx_tex[1].Load(int3(px, 0)).x, 0.0, 1.0) * 16777215.0);\n"
    "    if (z24 >= 0xFFFFFFu) return o;\n"
    "    float zf = float(z24) / 16777216.0;\n"
    "    float u = float(px.x) / misc.z, v = float(px.y) / misc.w;\n"
    "    float4 h = u * m[0] + v * m[1] + zf * m[2] + m[3];\n"
    "    float3 P = h.xyz / h.w;\n"
    "    float4 nr = round(rsx_tex[0].Load(int3(px, 0)) * 255.0);\n"
    "    float3 N = normalize(nr.rgb * (2.0 / 255.0) - 1.0);\n"
    "    float s = exp2(nr.a * (8.0 / 255.0) - 0.88896);\n"
    "    float spec_scale = 1.0 + (25.0 / 27.0) * s;\n"
    "    float3 V = -normalize(P);\n"
    "    float3 acc = float3(0, 0, 0); float sp = 0.0;\n"
    "    int n = int(misc.y);\n"
    "    for (int k = 0; k < n; k++) {\n"
    "        float4 pt = L[k * 4 + 0], oc = L[k * 4 + 2];\n"
    "        float3 Lv = pt.xyz - P;\n"
    "        float d2 = dot(Lv, Lv);\n"
    "        float maxr = max(oc.x, 0.0);\n"
    "        if (d2 >= maxr * maxr) continue;\n"
    "        float ndlv = dot(N, Lv);\n"
    "        if (ndlv <= 0.0) continue;\n"
    "        float rcp_d = rsqrt(d2);\n"
    "        float d = d2 * rcp_d;\n"
    "        float3 l = Lv * rcp_d;\n"
    "        float ndl = ndlv * rcp_d;\n"
    "        float4 ci = L[k * 4 + 1];\n"
    "        float att = saturate((oc.x - d) / (oc.x - ci.w)); att *= att;\n"
    "        if (pt.w > 1.5) {\n"
    "            float4 dr = L[k * 4 + 3];\n"
    "            float c = saturate((dot(-l, dr.xyz) - oc.z) * -oc.y);\n"
    "            att *= c * c * (d > oc.w ? 1.0 : 0.0);\n"
    "        }\n"
    "        float w = att * ndl;\n"
    "        if (w <= 0.0) continue;\n"
    "        float3 C = ci.xyz * misc.x;\n"
    "        float ndh = max(dot(N, normalize(l + V)), 0.0);\n"
    "        float t = 1.0 / (1.0 + s * (1.0 - ndh));\n"
    "        t *= t; t *= t; t *= t;\n"
    "        acc += w * C;\n"
    "        sp += w * length(C) * spec_scale * t;\n"
    "    }\n"
    "    const float K = 0.35355339 * 255.0;\n"
    "    float3 q = sqrt(acc);\n"
    "    float a = min(255.0, floor(max(1.0, max(q.r, max(q.g, q.b))) * K));\n"
    "    o.d = float4(min(float3(255, 255, 255), floor(q * K * 255.0 / a)), a) / 255.0;\n"
    "    o.s = float4(0, 0, 0, min(255.0, floor(sqrt(sp) * K)) / 255.0);\n"
    "    return o;\n"
    "}\n";

/* The SSAO job's five passes (Metal: ssao_hd_fs ... ssao_up4s_fs). The
 * constants are SsaoGpuConsts (320 bytes, float4 rows) and then rs, the
 * internal-resolution scale of the depth and normals the passes read. */
#define VK_SSAO_HEAD \
    "Texture2D    rsx_tex[16]  : register(t0);\n" \
    "SamplerState rsx_samp[16] : register(s0);\n" \
    "cbuffer PSConstants : register(b1) {\n" \
    "    float4 depth_ab; float4 SX[3]; float4 SY[3]; float4 SZ[3]; float4 M[3];\n" \
    "    float4 C0; float4 D0; float4 E0; float4 F0; float4 blur; float4 up; float4 dimsf; float4 rsv;\n" \
    "};\n" \
    "static const uint frest[32] = {\n" \
    "    0x7FFBE0u, 0x7F87A6u, 0x70EF72u, 0x708B40u, 0x638B12u, 0x633AEAu, 0x5792C4u, 0x574AA0u,\n" \
    "    0x4CCA7Eu, 0x4C9262u, 0x430A44u, 0x42D62Au, 0x3A2E12u, 0x39FDFAu, 0x3215E4u, 0x31F1D2u,\n" \
    "    0x2AA9BEu, 0x2A85ACu, 0x23D59Au, 0x23BD8Eu, 0x1D8576u, 0x1D8576u, 0x17AD5Au, 0x17AD5Au,\n" \
    "    0x124543u, 0x124543u, 0x0D392Du, 0x0D392Du, 0x08851Au, 0x08851Au, 0x041D07u, 0x041D07u };\n" \
    /* The SPU's frest + fi refinement. m = ((8192|base) << 19) - step*y needs 33 \
     * bits: kept as hi:lo. */ \
    "float ssao_recip(float x) {\n" \
    "    uint b = asuint(x);\n" \
    "    uint sgn = b & 0x80000000u, e = (b >> 23) & 0xFFu;\n" \
    "    uint re = (e == 0u) ? 255u : (e >= 253u ? 0u : 253u - e);\n" \
    "    uint est = sgn | (re << 23) | (frest[(b >> 18) & 31u] & 0x7FFFFFu);\n" \
    "    int ee = int((est >> 23) & 0xFFu);\n" \
    "    if (ee == 0) return 0.0;\n" \
    "    uint base = (est >> 10) & 0x1FFFu, stp = est & 0x3FFu, y = b & 0x7FFFFu;\n" \
    "    uint a = 8192u | base;\n" \
    "    uint alo = a << 19, ahi = a >> 13, p = stp * y;\n" \
    "    uint mlo = alo - p, mhi = ahi - (alo < p ? 1u : 0u);\n" \
    "    if (mhi == 0u) { mhi = mlo >> 31; mlo = mlo << 1; ee -= 1; if (ee == 0) return 0.0; }\n" \
    "    uint mant = ((mlo >> 9) | (mhi << 23)) & 0x7FFFFFu;\n" \
    "    return asfloat(sgn | (uint(ee) << 23) | mant);\n" \
    "}\n" \
    "float ssao_mul_rz(float a, float b) {\n" \
    "    float p = a * b;\n" \
    "    return (mad(a, b, -p) < 0.0 && p > 0.0) ? asfloat(asuint(p) - 1u) : p;\n" \
    "}\n" \
    "float ssao_sat(float x) { return x >= 1.0 ? asfloat(0x3F7FFFFFu) : max(x, 0.0); }\n" \
    "float ssao_z24(float d01) { return float(uint(clamp(d01, 0.0, 1.0) * 16777215.0)); }\n" \
    "float ssao_lin(float z24, float A, float B) {\n" \
    "    float k = A * asfloat(0x33800001u);\n" \
    "    float pe = mad(A, asfloat(0x33800001u), -k);\n" \
    "    if ((pe > 0.0 && k < 0.0) || (pe < 0.0 && k > 0.0)) k = asfloat(asuint(k) - 1u);\n" \
    "    float v = mad(z24, k, B);\n" \
    "    float r = ssao_recip(v);\n" \
    "    return mad(mad(-v, r, 1.0), r, r);\n" \
    "}\n" \
    "int2 ssao_sc(int2 p) { return int2((float2(p) + 0.5) * rsv.xy); }\n" \
    "int2 ssao_hm() { return int2(asuint(dimsf.zw)) - 1; }\n" \
    "float sx_(int k) { return SX[k >> 2][k & 3]; }\n" \
    "float sy_(int k) { return SY[k >> 2][k & 3]; }\n" \
    "float sz_(int k) { return SZ[k >> 2][k & 3]; }\n"

/* hd <- depth (t0) */
static const char s_vk_ssao_hd_ps[] = VK_SSAO_HEAD
    "float4 main(float4 pos : SV_Position) : SV_Target0 {\n"
    "    int2 p = ssao_sc(int2(pos.xy) * 2);\n"
    "    return float4(ssao_lin(ssao_z24(rsx_tex[0].Load(int3(p, 0)).r), depth_ab.x, depth_ab.y), 0, 0, 0);\n"
    "}\n";
/* ao <- hd (t0), normals (t1) */
static const char s_vk_ssao_ao_ps[] = VK_SSAO_HEAD
    "float4 main(float4 pos : SV_Position) : SV_Target0 {\n"
    "    int2 p = int2(pos.xy);\n"
    "    int2 hm = ssao_hm();\n"
    "    float d   = rsx_tex[0].Load(int3(p, 0)).r;\n"
    "    float dc  = clamp(d, E0.z, E0.w);\n"
    "    float rcp = ssao_recip(dc);\n"
    "    float q   = d * rcp;\n"
    "    float3 nb = round(rsx_tex[1].Load(int3(ssao_sc(p * 2), 0)).rgb * 255.0);\n"
    "    float3 n  = mad(nb * (1.0 / 256.0), float3(2.0078430175781, 2.0078430175781, 2.0078430175781), float3(-1, -1, -1));\n"
    "    float3 n2 = mad(float3(n.z, n.z, n.z), M[2].xyz, mad(float3(n.y, n.y, n.y), M[1].xyz, n.x * M[0].xyz));\n"
    "    float dref = mad(n2.z, q, d);\n"
    "    float bx = mad(n2.x, rcp, 0.5), by = mad(n2.y, rcp, 0.5);\n"
    "    float sx = D0.y * rcp, sy = D0.z * rcp;\n"
    "    float hz = D0.w * q;\n"
    "    float e0 = E0.x * ssao_recip(q), e1 = E0.y * q;\n"
    "    float acc = 0.0;\n"
    "    [unroll] for (int k = 0; k < 12; k++) {\n"
    "        int tx = p.x + int(floor(mad(sx_(k), sx, bx)));\n"
    "        int ty = p.y + int(floor(mad(sy_(k), sy, by)));\n"
    "        float ds = rsx_tex[0].Load(int3(clamp(int2(tx, ty), int2(0, 0), hm), 0)).r;\n"
    "        float h  = sz_(k) * hz;\n"
    "        float t  = (ds - (dref - h)) * 0.5;\n"
    "        acc += mad(ssao_sat(mad(t, e0, e1)), h, clamp(t, 0.0, h));\n"
    "    }\n"
    "    acc *= ssao_recip(D0.x * q);\n"
    "    float v = ssao_sat(mad(acc, F0.x, F0.y));\n"
    "    float r = floor(ssao_mul_rz(v, 255.0 / 256.0) * 256.0) / 255.0;\n"
    "    return float4(r, r, r, r);\n"
    "}\n";
/* blur: ao (t0), hd (t1); dir in rsv.zw */
static const char s_vk_ssao_blur_ps[] = VK_SSAO_HEAD
    "float4 main(float4 pos : SV_Position) : SV_Target0 {\n"
    "    int2 p = int2(pos.xy), dir = int2(rsv.zw);\n"
    "    int2 hm = ssao_hm();\n"
    "    float d0 = rsx_tex[1].Load(int3(p, 0)).r;\n"
    "    float kk = blur.x * ssao_recip(d0);\n"
    "    float w[5], a[5];\n"
    "    [unroll] for (int o = -2; o <= 2; o++) {\n"
    "        int2 s = clamp(p + o * dir, int2(0, 0), hm);\n"
    "        a[o + 2] = round(rsx_tex[0].Load(int3(s, 0)).r * 255.0);\n"
    "        w[o + 2] = max(0.0, mad(-abs(rsx_tex[1].Load(int3(s, 0)).r - d0), kk, 1.0)) * ((o == -2 || o == 2) ? blur.y : blur.z);\n"
    "    }\n"
    "    float num = mad(w[4], a[4], mad(w[3], a[3], mad(w[1], a[1], mad(w[0], a[0], a[2]))));\n"
    "    float den = w[4] + (w[3] + (1.0 + (w[0] + w[1])));\n"
    "    float r = floor(ssao_mul_rz(num, ssao_recip(den))) / 255.0;\n"
    "    return float4(r, r, r, r);\n"
    "}\n";
/* out <- ao (t0), hd (t1), depth (t2). rsv.z = 1: the output is the scaled
 * targets' size (Metal's ssao_up4s_fs), else the job's (ssao_up4_fs). */
static const char s_vk_ssao_up_ps[] = VK_SSAO_HEAD
    "float4 main(float4 pos : SV_Position) : SV_Target0 {\n"
    "    int2 P  = int2(pos.xy);\n"
    "    int2 hm = ssao_hm();\n"
    "    int2 b, s;\n"
    "    float Z;\n"
    "    if (rsv.z > 0.5) {\n"
    "        Z = ssao_lin(ssao_z24(rsx_tex[2].Load(int3(P, 0)).r), up.x, up.y);\n"
    "        float2 h = (float2(P) + 0.5) / (2.0 * rsv.xy) - 0.5;\n"
    "        b = int2(floor(h + 0.5));\n"
    "        s = int2(h.x >= float(b.x) ? 1 : -1, h.y >= float(b.y) ? 1 : -1);\n"
    "    } else {\n"
    "        Z = ssao_lin(ssao_z24(rsx_tex[2].Load(int3(ssao_sc(P), 0)).r), up.x, up.y);\n"
    "        b = P >> 1;\n"
    "        s = int2((P.x & 1) ? 1 : -1, (P.y & 1) ? 1 : -1);\n"
    "    }\n"
    "    float kz = up.z * ssao_recip(Z);\n"
    "    int2  off[4] = { int2(0, 0), int2(0, s.y), int2(s.x, 0), s };\n"
    "    float bw[4]  = { 9.0, 3.0, 3.0, 1.0 };\n"
    "    float eps[4] = { asfloat(0x3A6BEDFAu), asfloat(0x399D4952u), asfloat(0x399D4952u), asfloat(0x38D1B717u) };\n"
    "    float num = 0.0, den = 0.0;\n"
    "    [unroll] for (int k = 0; k < 4; k++) {\n"
    "        int2 t = clamp(b + off[k], int2(0, 0), hm);\n"
    "        float w = mad(max(0.0, mad(-abs(rsx_tex[1].Load(int3(t, 0)).r - Z), kz, 1.0)), bw[k], eps[k]);\n"
    "        num = mad(w, round(rsx_tex[0].Load(int3(t, 0)).r * 255.0), num);\n"
    "        den += w;\n"
    "    }\n"
    "    float r = floor(ssao_mul_rz(num, ssao_recip(den))) / 255.0;\n"
    "    return float4(r, r, r, r);\n"
    "}\n";

static struct {
    u32 light_pipe, ssao_pipe[4];        /* hd (R32F), ao, blur, up (RGBA8) */
    int light_failed, ssao_failed;
    u32 light_out[2], light_w, light_h;  /* diffuse, specular; the guest size asked */
    u32 hd, ao_a, ao_b, out, dims[5];
} s_ipass;

/* A colour target of exactly w x h in `fmt` (not scaled by PS3_RES_SCALE). */
static u32 vk_ip_target(void* user, rsx_be_format fmt, u32 w, u32 h)
{
    const int rs = s_rs_on;
    s_rs_on = 0;
    const u32 t = vk_eng_color_target_create(user, fmt, w, h, NULL, 0);
    if (t) { s_eobj[t].lw = w; s_eobj[t].lh = h; }
    s_rs_on = rs;
    return t;
}

static u32 vk_ip_pipeline(void* user, const char* ps, rsx_be_format fmt, u32 rts)
{
    const rsx_be_render_state state = { .color_mask = 0x01010101u };
    const rsx_vertex_layout_plan layout = { .mask = 1, .stride = 16, .count = 1 };
    const u32 h = vk_eng_pipeline_create(user, s_pp_vs, ps, &state, &layout, 16, fmt, rts);
    vk_eng_pipeline_set_sync(h);
    return h;
}

/* What a pass overwrites of the engine's state: put back by vk_ip_end. */
typedef struct {
    vk_eng_saved_state st;
    u32 vsb, psb;
    u32 pc_bytes;
    u8  pc[sizeof(rsx_gpu_light_params) + 16];
} vk_ip_save;

static void vk_ip_begin(vk_ip_save* s, u32 pc_bytes)
{
    vk_eng_state_save(&s->st);
    s->vsb = s_e2.vs_bytes; s->psb = s_e2.ps_bytes;
    s->pc_bytes = pc_bytes > sizeof s->pc ? (u32)sizeof s->pc : pc_bytes;
    u8* const pcu = vk_eng_ucpu() ? vk_eng_ucpu() + s_g.ps_off : NULL;
    if (pcu) memcpy(s->pc, pcu, s->pc_bytes);
}

static void vk_ip_end(const vk_ip_save* s)
{
    vk_eng_state_restore(&s->st);
    s_e2.vs_bytes = s->vsb; s_e2.ps_bytes = s->psb;
    u8* const pcu = vk_eng_ucpu() ? vk_eng_ucpu() + s_g.ps_off : NULL;
    if (pcu) memcpy(pcu, s->pc, s->pc_bytes);
    s_e2.ps_dirty = 1;
}

/* PS3RECOMP_VK_FPS: once a second, how many light/SSAO passes ran and why
 * the ones not drawn were skipped (vk_eng_draw's return line). */
static struct { u32 ok, fail, line[4]; u32 nline[4]; double t; } s_ipn;
static void vk_ip_note(u32 pipe, int drawn)
{
    if (!s_vk.fps_on) return;
    if (drawn) s_ipn.ok++;
    else {
        s_ipn.fail++;
        const u32 l = (u32)s_eng_draw_fail;
        u32 k = 0;
        while (k < 4 && s_ipn.nline[k] && s_ipn.line[k] != l) k++;
        if (k < 4) { s_ipn.line[k] = l; s_ipn.nline[k]++; }
    }
    const double now = vk_now_seconds();
    if (now - s_ipn.t < 1.0) return;
    if (s_ipn.t > 0.0)
        fprintf(stderr, "[VK ipass] drawn=%u skipped=%u lines %u:%u %u:%u %u:%u (pipe %u)\n", s_ipn.ok, s_ipn.fail,
                s_ipn.line[0], s_ipn.nline[0], s_ipn.line[1], s_ipn.nline[1], s_ipn.line[2], s_ipn.nline[2], pipe);
    memset(&s_ipn, 0, sizeof s_ipn);
    s_ipn.t = now;
}

/* One full-screen pass into `nrt` targets at the first one's own size; the
 * textures are read with Load (point, clamp). Returns whether it was drawn. */
static int vk_ip_pass(void* user, u32 pipe, const u32* rts, u32 nrt, const u32 tex[RSX_BE_MAX_TEXTURES],
                      const void* pc, u32 pc_bytes)
{
    static const float tri[][4] = { {-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1} };
    rsx_be_sampler_desc smp[RSX_BE_MAX_TEXTURES];
    memset(smp, 0, sizeof smp);
    u32 mask = 0;
    for (u32 u = 0; u < RSX_BE_MAX_TEXTURES; u++) {
        smp[u].wrap_s = smp[u].wrap_t = smp[u].wrap_r = 3;
        smp[u].max_lod = 0.0f;
        if (tex[u]) mask |= 1u << u;
    }
    const vk_eng_obj* o = vk_eng_get(rts[0], VK_ENG_COLOR);
    if (!o) return 0;
    vk_eng_bind_targets(user, rts, nrt, 0);
    vk_eng_bind_pipeline(user, pipe);
    vk_eng_bind_textures(user, tex, smp, mask);
    vk_eng_bind_ps_constants(user, pc, pc_bytes);
    s_e2.vp[0] = 0.0f; s_e2.vp[1] = 0.0f; s_e2.vp[2] = (float)o->w; s_e2.vp[3] = (float)o->h; s_e2.have_vp = 1;
    s_e2.sc[0] = 0; s_e2.sc[1] = 0; s_e2.sc[2] = o->w; s_e2.sc[3] = o->h; s_e2.have_sc = 1;
    const u32 before = s_g.draws;
    s_eng_draw_fail = 0;
    vk_eng_draw(user, RSX_TOPOLOGY_TRIANGLES, tri, 3, 16, NULL, 0);
    const int drawn = s_g.draws != before;
    vk_ip_note(pipe, drawn);
    return drawn;
}

static u32 vk_eng_light_pass(void* user, u32 normals, u32 depth, u32 w, u32 h,
                             const void* params, u32 param_bytes, u32* spec_out)
{
    if (s_ipass.light_failed || !s_g.on || !normals || !depth || !w || !h || !params ||
        param_bytes < 80 || param_bytes > sizeof(rsx_gpu_light_params))
        return 0;
    if (!s_ipass.light_pipe) {
        s_ipass.light_pipe = vk_ip_pipeline(user, s_vk_gl_ps, RSX_BE_FMT_R8G8B8A8, 2);
        if (!s_ipass.light_pipe) {
            VK_LOG("engine: GPU light pass could not be built; the light job's result stays unset\n");
            s_ipass.light_failed = 1;
            return 0;
        }
        VK_LOG("engine: GPU light pass on (inFAMOUS 2's light job as a Vulkan pass)\n");
    }
    if (!s_ipass.light_out[0] || s_ipass.light_w != w || s_ipass.light_h != h) {
        for (int k = 0; k < 2; k++) {
            if (s_ipass.light_out[k]) vk_eng_release(user, s_ipass.light_out[k]);
            /* At the internal resolution, like the targets the composite reads. */
            s_ipass.light_out[k] = vk_eng_color_target_create(user, RSX_BE_FMT_R8G8B8A8, w, h, NULL, 0);
            if (!s_ipass.light_out[k]) { s_ipass.light_out[0] = s_ipass.light_out[1] = 0; return 0; }
        }
        s_ipass.light_w = w; s_ipass.light_h = h;
    }
    rsx_gpu_light_params gp;
    memcpy(&gp, params, param_bytes);
    const vk_eng_obj* o = vk_eng_get(s_ipass.light_out[0], VK_ENG_COLOR);
    gp.width = (float)o->w; gp.height = (float)o->h;   /* u, v = px / size, per scaled pixel */
    vk_ip_save sv;
    vk_ip_begin(&sv, param_bytes);
    u32 tex[RSX_BE_MAX_TEXTURES] = { 0 };
    tex[0] = normals; tex[1] = depth;
    const int ok = vk_ip_pass(user, s_ipass.light_pipe, s_ipass.light_out, 2, tex, &gp, param_bytes);
    vk_ip_end(&sv);
    if (!ok) return 0;
    *spec_out = s_ipass.light_out[1];
    return s_ipass.light_out[0];
}

static u32 vk_eng_ssao_pass(void* user, u32 depth, u32 normals, const void* consts, u32 const_bytes,
                            u32 fw, u32 fh, u32 hw, u32 hh)
{
    enum { SSAO_C = 320 };
    if (s_ipass.ssao_failed || !s_g.on || !depth || !normals || !consts || const_bytes < SSAO_C ||
        !fw || !fh || !hw || !hh)
        return 0;
    if (!s_ipass.ssao_pipe[0]) {
        static const char* const ps[4] = { s_vk_ssao_hd_ps, s_vk_ssao_ao_ps, s_vk_ssao_blur_ps, s_vk_ssao_up_ps };
        for (int k = 0; k < 4; k++) {
            s_ipass.ssao_pipe[k] = vk_ip_pipeline(user, ps[k], k == 0 ? RSX_BE_FMT_R32F : RSX_BE_FMT_R8G8B8A8, 1);
            if (!s_ipass.ssao_pipe[k]) {
                VK_LOG("engine: GPU SSAO pass %d could not be built; SSAO stays unset\n", k);
                s_ipass.ssao_failed = 1;
                return 0;
            }
        }
        VK_LOG("engine: GPU SSAO on (inFAMOUS 2's SSAO job as Vulkan passes)\n");
    }
    const u32 scaled = s_rs_on ? 1u : 0u;
    if (!s_ipass.hd || s_ipass.dims[0] != fw || s_ipass.dims[1] != fh || s_ipass.dims[2] != hw ||
        s_ipass.dims[3] != hh || s_ipass.dims[4] != scaled) {
        u32* const all[4] = { &s_ipass.hd, &s_ipass.ao_a, &s_ipass.ao_b, &s_ipass.out };
        for (int k = 0; k < 4; k++) if (*all[k]) { vk_eng_release(user, *all[k]); *all[k] = 0; }
        s_ipass.dims[0] = 0;
        if (!(s_ipass.hd = vk_ip_target(user, RSX_BE_FMT_R32F, hw, hh)) ||
            !(s_ipass.ao_a = vk_ip_target(user, RSX_BE_FMT_R8G8B8A8, hw, hh)) ||
            !(s_ipass.ao_b = vk_ip_target(user, RSX_BE_FMT_R8G8B8A8, hw, hh)))
            return 0;
        /* The output at the scaled targets' size when there is a scale. */
        s_ipass.out = scaled ? vk_eng_color_target_create(user, RSX_BE_FMT_R8G8B8A8, fw, fh, NULL, 0)
                             : vk_ip_target(user, RSX_BE_FMT_R8G8B8A8, fw, fh);
        if (!s_ipass.out) return 0;
        s_ipass.dims[0] = fw; s_ipass.dims[1] = fh; s_ipass.dims[2] = hw; s_ipass.dims[3] = hh;
        s_ipass.dims[4] = scaled;
    }
    float c[SSAO_C / 4 + 4];
    memcpy(c, consts, SSAO_C);
    const float rs = scaled ? s_rs : 1.0f;
    float* const rsv = &c[SSAO_C / 4];
    vk_ip_save sv;
    vk_ip_begin(&sv, sizeof c);
    int ok = 1;
    u32 t[RSX_BE_MAX_TEXTURES];
    /* hd <- depth; a <- (hd, normals); b <- blur_h(a); a <- blur_v(b); out <- up(a, hd, depth) */
    rsv[0] = rs; rsv[1] = rs; rsv[2] = 0.0f; rsv[3] = 0.0f;
    memset(t, 0, sizeof t); t[0] = depth;
    ok = ok && vk_ip_pass(user, s_ipass.ssao_pipe[0], &s_ipass.hd, 1, t, c, sizeof c);
    memset(t, 0, sizeof t); t[0] = s_ipass.hd; t[1] = normals;
    ok = ok && vk_ip_pass(user, s_ipass.ssao_pipe[1], &s_ipass.ao_a, 1, t, c, sizeof c);
    rsv[2] = 1.0f; rsv[3] = 0.0f;
    memset(t, 0, sizeof t); t[0] = s_ipass.ao_a; t[1] = s_ipass.hd;
    ok = ok && vk_ip_pass(user, s_ipass.ssao_pipe[2], &s_ipass.ao_b, 1, t, c, sizeof c);
    rsv[2] = 0.0f; rsv[3] = 1.0f;
    memset(t, 0, sizeof t); t[0] = s_ipass.ao_b; t[1] = s_ipass.hd;
    ok = ok && vk_ip_pass(user, s_ipass.ssao_pipe[2], &s_ipass.ao_a, 1, t, c, sizeof c);
    rsv[2] = (float)scaled; rsv[3] = 0.0f;
    memset(t, 0, sizeof t); t[0] = s_ipass.ao_a; t[1] = s_ipass.hd; t[2] = depth;
    ok = ok && vk_ip_pass(user, s_ipass.ssao_pipe[3], &s_ipass.out, 1, t, c, sizeof c);
    vk_ip_end(&sv);
    return ok ? s_ipass.out : 0;
}
#endif /* RSX_BE_INFAMOUS_ENGINE */

#if defined(__ANDROID__)
#include <android/imagedecoder.h>
#include <fcntl.h>
#include <unistd.h>
/* Texture packs (PS3_MODS): PNG through the platform decoder (libjnigraphics,
 * API 30), as straight-alpha RGBA rows in the file's own colour space. */
static int vk_eng_image_load(void* user, const char* path, u8** out, u32* ow, u32* oh)
{
    (void)user;
    *out = NULL; *ow = *oh = 0;
    const int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    AImageDecoder* dec = NULL;
    int ok = 0;
    if (AImageDecoder_createFromFd(fd, &dec) == ANDROID_IMAGE_DECODER_SUCCESS && dec) {
        const AImageDecoderHeaderInfo* hi = AImageDecoder_getHeaderInfo(dec);
        const int32_t w = AImageDecoderHeaderInfo_getWidth(hi), h = AImageDecoderHeaderInfo_getHeight(hi);
        if (w > 0 && h > 0 && w <= 16384 && h <= 16384 &&
            AImageDecoder_setAndroidBitmapFormat(dec, ANDROID_BITMAP_FORMAT_RGBA_8888) == ANDROID_IMAGE_DECODER_SUCCESS &&
            AImageDecoder_setUnpremultipliedRequired(dec, true) == ANDROID_IMAGE_DECODER_SUCCESS) {
            const size_t stride = (size_t)w * 4u;
            u8* px = (u8*)malloc(stride * (size_t)h);
            if (px && AImageDecoder_decodeImage(dec, px, stride, stride * (size_t)h) == ANDROID_IMAGE_DECODER_SUCCESS) {
                *out = px; *ow = (u32)w; *oh = (u32)h; ok = 1;
            } else {
                free(px);
            }
        }
        AImageDecoder_delete(dec);
    }
    close(fd);
    return ok;
}
#endif

static const rsx_draw_backend s_vk_engine_backend = {
    .user                 = NULL,
    .init                 = vk_eng_init,
    .shutdown             = vk_eng_shutdown,
    .submit_and_wait      = vk_eng_submit_and_wait,
    .texture_create       = vk_eng_texture_create,
    .texture_upload       = vk_eng_texture_upload,
    .texture_release      = vk_eng_texture_release,
    .color_target_create  = vk_eng_color_target_create,
    .color_target_release = vk_eng_color_target_release,
    .surface_view         = vk_eng_surface_view,
    .depth_target_create  = vk_eng_depth_target_create,
    .depth_target_release = vk_eng_depth_target_release,
    .depth_snapshot       = vk_eng_depth_snapshot,
#ifdef RSX_BE_HAS_DEPTH_AS_COLOR  /* PES draw engine only; the Resistance engine has no such op */
    .depth_as_color       = vk_eng_depth_as_color,
#endif
    .color_snapshot       = vk_eng_color_snapshot,
#ifdef RSX_BE_INFAMOUS_ENGINE
    .fbfetch              = vk_eng_fbfetch,
#endif
    .pipeline_create      = vk_eng_pipeline_create,
    .pipeline_release     = vk_eng_pipeline_release,
    .bind_targets         = vk_eng_bind_targets,
    .bind_pipeline        = vk_eng_bind_pipeline,
    .bind_vs_constants    = vk_eng_bind_vs_constants,
    .bind_vs_constants_range = vk_eng_bind_vs_constants_range,
#ifndef RSX_BE_INFAMOUS_ENGINE
    .rebind_vs_constants  = vk_eng_rebind_vs_constants,
#endif
    .bind_ps_constants    = vk_eng_bind_ps_constants,
    .bind_textures        = vk_eng_bind_textures,
    .bind_vertex_textures = vk_eng_bind_vertex_textures,
    .set_viewport         = vk_eng_set_viewport,
    .set_scissor          = vk_eng_set_scissor,
    .set_stencil_ref      = vk_eng_set_stencil_ref,
#ifndef RSX_BE_INFAMOUS_ENGINE
    .set_depth_bounds     = vk_eng_set_depth_bounds,
#endif
    .set_depth_bias       = vk_eng_set_depth_bias,
#ifdef RSX_BE_INFAMOUS_ENGINE
    .set_depth_clamp      = vk_eng_set_depth_clamp,
#endif
#ifdef RSX_BE_HAS_BLEND_COLOR  /* PES draw engine only; the Resistance engine has no such op */
    .set_blend_color      = vk_eng_set_blend_color,
#endif
    .draw                 = vk_eng_draw,
    .clear_color          = vk_eng_clear_color,
    .clear_depth_stencil  = vk_eng_clear_depth_stencil,
#ifndef RSX_BE_INFAMOUS_ENGINE
    .clear_color_rect     = vk_eng_clear_color_rect,
#endif
#ifndef RSX_BE_INFAMOUS_ENGINE
    .clear_depth_stencil_rect = vk_eng_clear_depth_stencil_rect,
#endif
    .depth_snapshot_rgba8 = vk_eng_depth_snapshot_rgba8,
#ifndef RSX_BE_INFAMOUS_ENGINE
    .copy_rect            = vk_eng_copy_rect,
#endif
#ifndef RSX_BE_INFAMOUS_ENGINE
    .color_snapshot_rect  = vk_eng_color_snapshot_rect,
#endif
    .vbuf_create          = vk_eng_vbuf_create,
    .vbuf_release         = vk_eng_vbuf_release,
    .draw_vbuf            = vk_eng_draw_vbuf,
    .present              = vk_eng_present,
    .readback             = vk_eng_readback,
#ifdef RSX_BE_INFAMOUS_ENGINE
    .texture_create_3d    = vk_eng_texture_create_3d,
    .texture_upload_3d    = vk_eng_texture_upload_3d,
    .light_pass           = vk_eng_light_pass,
    .ssao_pass            = vk_eng_ssao_pass,
#endif
#ifndef RSX_BE_INFAMOUS_ENGINE
    .depth_readback       = vk_eng_depth_readback,
#endif
#ifndef RSX_BE_INFAMOUS_ENGINE
    .color_target_write   = vk_eng_color_target_write,
#endif
#if defined(__ANDROID__)
    .image_load           = vk_eng_image_load,
#endif
#ifdef RSX_BE_HAS_UPLOAD_ORDERED  /* PES draw engine only; the Resistance engine has no such op */
    /* Every draw and every upload submits and waits, so an upload runs after
     * each earlier draw that sampled the old bytes has completed. */
    .texture_upload_ordered = 1,
#endif
};

static rsx_backend s_vulkan_backend = {
    .userdata           = &s_vk,
    .set_render_target  = vk_cb_track_state,
    .set_vertex_attribs = vk_cb_track_state,
    .set_depth_stencil  = vk_cb_track_state,
    .clear              = vk_cb_clear,
    .draw_arrays        = vk_cb_draw_arrays,
    .draw_indexed       = vk_cb_draw_indexed,
    .bind_texture       = vk_cb_bind_texture,
    .present            = vk_cb_present,
};

/* ---------------------------------------------------------------------------
 * Public entry points
 * -------------------------------------------------------------------------*/
/* PS3_RES_SCALE, read once; makes the display image at the scaled size. */
static void vk_rs_init(void)
{
    const char* e = getenv("PS3_RES_SCALE");
    float k = 1.0f;
    if (e && *e) {
        if (!strcmp(e, "720p")) k = 1.0f;
        else if (!strcmp(e, "1080p")) k = 1.5f;
        else if (!strcmp(e, "1440p") || !strcmp(e, "2k") || !strcmp(e, "2.5k")) k = 2.0f;
        else if (!strcmp(e, "4k") || !strcmp(e, "4K") || !strcmp(e, "2160p")) k = 3.0f;
        else k = (float)atof(e);
    }
    if (!(k >= 1.0f)) k = 1.0f;
    if (k > 4.0f) k = 4.0f;
    k = (float)(int)(k * 4.0f + 0.5f) / 4.0f;          /* quarter steps */
    if (k <= 1.0f) return;
    s_rs = k;
    s_rs_hw = (u32)((float)s_vk.width * k + 0.5f);
    s_rs_hh = (u32)((float)s_vk.height * k + 0.5f);
    if (vk_create_image(&s_rs_hi, VK_FORMAT_R8G8B8A8_UNORM, s_rs_hw, s_rs_hh,
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                        VK_IMAGE_ASPECT_COLOR_BIT)) {
        vk_destroy_image(&s_rs_hi);
        VK_LOG("PS3_RES_SCALE=%s: no %ux%u display image; 1x\n", e, s_rs_hw, s_rs_hh);
        s_rs = 1.0f;
        return;
    }
    if (!vk_begin()) {
        vk_barrier_image(s_rs_hi.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
        VkClearColorValue black = { .float32 = { 0.0f, 0.0f, 0.0f, 1.0f } };
        VkImageSubresourceRange r = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        pvkCmdClearColorImage(s_vk.cmd, s_rs_hi.img, VK_IMAGE_LAYOUT_GENERAL, &black, 1, &r);
        vk_submit_and_wait();
    }
    s_rs_on = 1;
    rsx_fp_set_wpos_scale(k);
    VK_LOG("internal resolution %gx: %ux%u\n", (double)k, s_rs_hw, s_rs_hh);
}

static int vk_init_all(u32 width, u32 height, const char* title)
{
    pthread_mutex_init(&s_vk.queue_mu, NULL);
    pthread_mutex_init(&s_vk.present_mu, NULL);
    s_vk.width  = width  ? width  : 1280;
    s_vk.height = height ? height : 720;
    s_vk.dump_path = getenv("PS3RECOMP_VK_DUMP");
    /* Writing a full frame to disk on every present costs more than the
     * present itself and slows a title enough to change what it does; a
     * live title wants one now and then, not all of them. */
    { const char* e = getenv("PS3RECOMP_VK_DUMP_EVERY");
      s_vk.dump_every = (e && atoi(e) > 0) ? (u32)atoi(e) : 1; }
    { const char* e = getenv("PS3RECOMP_VK_FPS");
      s_vk.fps_on = e && !strcmp(e, "1");
      metal_frame_rate_reset(&s_vk.fps, vk_now_seconds()); }

    vk_window_open(title);           /* no-op unless PS3RECOMP_VK_WINDOW is set */
    if (vk_load_library()) return -1;

    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                              .pApplicationName = "ps3recomp", .pEngineName = "ps3recomp RSX",
                              .apiVersion = vk_fg_instance_api() };   /* 1.0; 1.3 for PS3_FRAMEGEN */
    VkInstanceCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                                .pApplicationInfo = &app };
    if (s_vk.windowed) {
        ci.enabledExtensionCount   = s_vk.inst_ext_count;
        ci.ppEnabledExtensionNames = s_vk.inst_exts;
    }
    VkResult ir = pvkCreateInstance(&ci, NULL, &s_vk.instance);
    if (ir != VK_SUCCESS && app.apiVersion != VK_API_VERSION_1_0 && s_fg.inst_api) {
        /* PS3_FRAMEGEN's 1.3 refused: 1.0 as normal */
        vk_fg_instance_refused(ir);
        app.apiVersion = VK_API_VERSION_1_0;
        ir = pvkCreateInstance(&ci, NULL, &s_vk.instance);
    }
    if (ir != VK_SUCCESS && s_vk.windowed) {
        vk_window_drop("vkCreateInstance with the surface extensions failed");
        ci.enabledExtensionCount = 0;
        ci.ppEnabledExtensionNames = NULL;
        ir = pvkCreateInstance(&ci, NULL, &s_vk.instance);
    }
    if (ir != VK_SUCCESS) { VK_LOG("vkCreateInstance failed (VkResult %d)\n", (int)ir); return -1; }
    if (vk_load_instance_functions()) return -1;
    if (s_vk.windowed) {
        if (vk_load_wsi_instance_functions()) {
            vk_window_drop("the driver has no surface functions");
        } else if (vk_create_window_surface()) {
            char why[256];
            snprintf(why, sizeof why, "window surface creation failed: %s", vk_window_error());
            vk_window_drop(why);
        }
    }
    if (vk_pick_device()) {
        if (!s_vk.windowed) return -1;
        vk_window_drop("no device can present to the window");
        if (vk_pick_device()) return -1;
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                    .queueFamilyIndex = s_vk.queue_family,
                                    .queueCount = 1, .pQueuePriorities = &prio };
    static const char* dev_exts[] = { VK_KHR_SWAPCHAIN_EXTENSION_NAME };
    /* DXT (BC1-3) is how PS3 titles ship most textures; Vulkan gates it
     * behind a feature, enabled only when the device reports it. */
    VkPhysicalDeviceFeatures have, want;
    memset(&want, 0, sizeof want);
    pvkGetPhysicalDeviceFeatures(s_vk.phys, &have);
    want.textureCompressionBC = have.textureCompressionBC;
    /* User clip planes (rsx_vp_apply_user_clip) write ClipDistance. */
    want.shaderClipDistance = have.shaderClipDistance;
    s_vk.bc_ok = have.textureCompressionBC ? 1 : 0;
    /* The depth bounds test: a deferred renderer bounds its light pass to
     * the geometry and its sky to the far plane with it. Optional in
     * Vulkan; without it the test stays off, as before. */
    want.depthBounds = have.depthBounds;
    s_vk.depth_bounds_ok = have.depthBounds ? 1 : 0;
    /* SET_ZMIN_MAX_CONTROL's depth clamp (rs->depth_clamp). Optional too;
     * without it such draws are clipped, as before. */
    want.depthClamp = have.depthClamp;
    s_vk.depth_clamp_ok = have.depthClamp ? 1 : 0;
    /* Per-target colour mask and blend enable (an MRT set's targets B..D
     * have their own); without it every target takes target A's. */
    want.independentBlend = have.independentBlend;
    s_vk.indep_blend_ok = have.independentBlend ? 1 : 0;
    /* PS3_ANISO (vk_eng_sampler): anisotropic filtering where the device has it. */
    want.samplerAnisotropy = have.samplerAnisotropy;
    if (have.samplerAnisotropy) {
        VkPhysicalDeviceProperties dp;
        pvkGetPhysicalDeviceProperties(s_vk.phys, &dp);
        s_vk_max_aniso = dp.limits.maxSamplerAnisotropy;
    }
    /* PS3_FRAMEGEN: synchronization2 (+ shaderFloat16) chained and
     * shaderStorageImageExtendedFormats in `want`; NULL and nothing changed when off. */
    const void* fg_next = vk_fg_device_prepare(&want);
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = fg_next,
                               .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
                               .enabledExtensionCount = s_vk.windowed ? 1u : 0u,
                               .ppEnabledExtensionNames = s_vk.windowed ? dev_exts : NULL,
                               .pEnabledFeatures = &want };
    /* Framebuffer fetch (vk_fbf_mode): rasterization-order attachment access
     * where the device has it, so a draw reads what the draws before it wrote
     * to its own target with no barrier between them. Asked for with the
     * extension; a device that then refuses is created again without it and
     * the barrier route is used. */
    s_vk.roaa_ok = 0;
    {
        const char* roaa_name = !vk_fbf_raster_order_wanted() ? NULL
            : vk_has_device_extension(s_vk.phys, VK_ROAA_EXT_NAME) ? VK_ROAA_EXT_NAME
            : vk_has_device_extension(s_vk.phys, VK_ROAA_ARM_NAME) ? VK_ROAA_ARM_NAME : NULL;
        if (roaa_name) {
            const char* exts[2]; u32 n_ext = 0;
            if (s_vk.windowed) exts[n_ext++] = dev_exts[0];
            exts[n_ext++] = roaa_name;
            vk_roaa_features roaa = { VK_ROAA_FEATURES_TYPE, (void*)fg_next, VK_TRUE, VK_FALSE, VK_FALSE };
            VkDeviceCreateInfo dci2 = dci;
            dci2.enabledExtensionCount = n_ext; dci2.ppEnabledExtensionNames = exts; dci2.pNext = &roaa;
            const VkResult r2 = pvkCreateDevice(s_vk.phys, &dci2, NULL, &s_vk.device);
            if (r2 == VK_SUCCESS) s_vk.roaa_ok = 1;
            else { s_vk.device = VK_NULL_HANDLE;
                   VK_LOG("framebuffer fetch: %s refused at device creation (VkResult %d); barriers instead\n",
                          roaa_name, (int)r2); }
        }
    }
    if (!s_vk.roaa_ok) {
        VkResult dr = pvkCreateDevice(s_vk.phys, &dci, NULL, &s_vk.device);
        if (dr != VK_SUCCESS && fg_next) {   /* PS3_FRAMEGEN's features refused: the device as always */
            s_vk.device = VK_NULL_HANDLE;
            vk_fg_device_refused(&want, &dci, dr);
            dr = pvkCreateDevice(s_vk.phys, &dci, NULL, &s_vk.device);
        }
        if (dr != VK_SUCCESS) { VK_LOG("%s failed (VkResult %d)\n", "vkCreateDevice", (int)dr); return -1; }
    }
#ifdef RSX_BE_INFAMOUS_ENGINE
    if (vk_fbf_mode())
        VK_LOG("framebuffer fetch: on (input attachments, %s; %s)\n",
               s_vk.roaa_ok ? "raster-order" : "barrier",
               vk_fbf_mode() == 2 ? "fetching draws in passes of their own, VK_FBFETCH=2"
                                  : "whole pass classes, VK_FBFETCH=1");
    else
        VK_LOG("framebuffer fetch: off (VK_FBFETCH unset or 0); colour feedback copies\n");
#endif
    if (vk_load_device_functions()) return -1;
    if (s_vk.windowed && vk_load_wsi_device_functions())
        vk_window_drop("the driver has no swapchain functions");
    pvkGetDeviceQueue(s_vk.device, s_vk.queue_family, 0, &s_vk.queue);

    VkCommandPoolCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                    .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                                    .queueFamilyIndex = s_vk.queue_family };
    VK_CHECK(pvkCreateCommandPool(s_vk.device, &pci, NULL, &s_vk.pool), "vkCreateCommandPool");
    VkCommandBufferAllocateInfo cai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                        .commandPool = s_vk.pool,
                                        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                        .commandBufferCount = 1 };
    VK_CHECK(pvkAllocateCommandBuffers(s_vk.device, &cai, &s_vk.cmd), "vkAllocateCommandBuffers");
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VK_CHECK(pvkCreateFence(s_vk.device, &fci, NULL, &s_vk.fence), "vkCreateFence");
    /* The present's own (see vk_state). */
    VK_CHECK(pvkCreateCommandPool(s_vk.device, &pci, NULL, &s_vk.present_pool), "vkCreateCommandPool");
    cai.commandPool = s_vk.present_pool;
    cai.commandBufferCount = VK_PRESENT_SLOTS;
    VK_CHECK(pvkAllocateCommandBuffers(s_vk.device, &cai, s_vk.present_cmds), "vkAllocateCommandBuffers");
    cai.commandBufferCount = 1;
    for (u32 i = 0; i < VK_PRESENT_SLOTS; i++)
        VK_CHECK(pvkCreateFence(s_vk.device, &fci, NULL, &s_vk.present_fences[i]), "vkCreateFence");
    s_vk.present_slot = 0;
    s_vk.present_cmd = s_vk.present_cmds[0];
    s_vk.present_fence = s_vk.present_fences[0];
    VK_CHECK(pvkCreateFence(s_vk.device, &fci, NULL, &s_vk.window_fence), "vkCreateFence");

    if (vk_pick_depth_format()) return -1;
    if (vk_create_image(&s_vk.color, VK_FORMAT_R8G8B8A8_UNORM, s_vk.width, s_vk.height,
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT)) return -1;
    if (vk_create_image(&s_vk.depth, s_vk.depth_format, s_vk.width, s_vk.height,
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, s_vk.depth_aspect)) return -1;
    if (vk_create_host_buffer(&s_vk.readback, (VkDeviceSize)s_vk.width * s_vk.height * 4u,
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT)) return -1;
    vk_rs_init();
    if (vk_create_render_pass()) return -1;
    if (vk_create_pipeline_objects()) return -1;
    if (vk_guest_init()) {
        VK_LOG("guest programs: setup failed, fixed-function path only\n");
        vk_guest_shutdown();
    }

    /* Both targets UNDEFINED -> GENERAL once. Colour starts opaque black so a
     * present before the first clear reads defined memory; depth starts at
     * the FAR plane, not zero -- zero is the near plane, and a guest that
     * enables LESS before its first depth clear would draw nothing (the
     * null backend makes the same choice). */
    if (vk_begin()) return -1;
    vk_barrier_image(s_vk.color.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
    vk_barrier_image(s_vk.depth.img, s_vk.depth_aspect, VK_IMAGE_LAYOUT_UNDEFINED);
    VkClearColorValue black = { .float32 = { 0.0f, 0.0f, 0.0f, 1.0f } };
    VkClearDepthStencilValue far_plane = { 1.0f, 0 };
    VkImageSubresourceRange cr = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    VkImageSubresourceRange dr = { s_vk.depth_aspect, 0, 1, 0, 1 };
    pvkCmdClearColorImage(s_vk.cmd, s_vk.color.img, VK_IMAGE_LAYOUT_GENERAL, &black, 1, &cr);
    pvkCmdClearDepthStencilImage(s_vk.cmd, s_vk.depth.img, VK_IMAGE_LAYOUT_GENERAL, &far_plane, 1, &dr);
    if (vk_submit_and_wait()) return -1;

    if (s_vk.windowed) {
        VkSemaphoreCreateInfo semi = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
        if (pvkCreateSemaphore(s_vk.device, &semi, NULL, &s_vk.sem_acquire) != VK_SUCCESS ||
            vk_create_swapchain())
            vk_window_drop("the swapchain could not be created");
    }
    return 0;
}

int rsx_vulkan_backend_init(u32 width, u32 height, const char* title)
{
    memset(&s_vk, 0, sizeof s_vk);
    if (vk_init_all(width, height, title)) {
        rsx_vulkan_backend_shutdown();
        return -1;
    }
    /* One path at a time: the FIFO walker feeds both the rsx_state vtable
     * and the register-file engine, so registering both would record every
     * draw twice (the rule the Metal backend's init follows).
     *
     * With guest programs on, the engine is the default -- as it became
     * Metal's once every host mode passed through it. It builds every
     * pipeline from the guest's programs, so without them it has nothing to
     * draw with, and the vtable's fixed-function path stays the default.
     * Either way PS3RECOMP_RSX_ENGINE=dispatch|vtable overrides. */
    {   /* VK_INDEX_CACHE: the one optional hook that is not in the table. */
        static rsx_draw_backend be;
        be = s_vk_engine_backend;
        if (vk_ic_on()) { be.draw_vbuf_ib = vk_eng_draw_vbuf_ib; VK_LOG("index cache: on\n"); }
        rsx_draw_engine_set_backend(&be);
    }
    rsx_draw_engine_set_default(s_g.on ? 1 : 0);
    if (rsx_draw_engine_enabled() && rsx_draw_engine_init(s_vk.width, s_vk.height) == 0)
        s_vk.eng_active = 1;
    else
        rsx_set_backend(&s_vulkan_backend);
    VK_LOG("%s path\n", s_vk.eng_active ? "register-file draw engine" : "vtable");
    /* PS3RECOMP_RSX_PRESENT_THREAD has a Vulkan half on the engine path only
     * (vk_pt_start, from vk_eng_init). */
    if (!s_vk.eng_active && rsx_present_thread_requested())
        rsx_present_thread_unsupported("vulkan", "the vtable path");
    VK_LOG("offscreen target %ux%u ready, depth format %d (%s)\n",
           s_vk.width, s_vk.height, (int)s_vk.depth_format, title ? title : "");
    return 0;
}

static double vk_hold_now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

void rsx_vulkan_backend_shutdown(void)
{
    rsx_vulkan_backend_present_finish();   /* a host that began one and quit */
    if (s_vk.fps_on) {
        pthread_mutex_lock(&s_vk.present_mu);
        vk_fps_report(1);
        s_vk.fps_on = 0;
        pthread_mutex_unlock(&s_vk.present_mu);
    }
    if (rsx_get_backend() == &s_vulkan_backend) rsx_set_backend(NULL);
    if (s_vk.eng_active) { rsx_draw_engine_shutdown(); s_vk.eng_active = 0; }
    rsx_draw_engine_set_backend(NULL);
    if (s_vk.windowed && s_vk.swapchain && s_vk.presented && s_vk.hold_seconds > 0.0) {
        VK_LOG("holding the last frame on screen for %.1f s "
               "(Esc or closing the window ends it early)\n", s_vk.hold_seconds);
        const double end = vk_hold_now() + s_vk.hold_seconds;
        while (s_vk.windowed && vk_hold_now() < end) {
            if (rsx_vulkan_backend_pump_messages() != 0) break;
            vk_present_window();         /* FIFO: paced by the display */
        }
    }
    if (s_vk.windowed || s_vk.window) vk_window_drop(NULL);
    if (s_vk.device) {
        vk_async_pipe_shutdown();
        vk_device_idle();
        vk_pc_shutdown();
        vk_guest_shutdown();
        for (int i = 0; i < VK_PIPELINE_SLOTS; i++)
            if (s_vk.pipelines[i]) pvkDestroyPipeline(s_vk.device, s_vk.pipelines[i], NULL);
        if (s_vk.pipe_layout) pvkDestroyPipelineLayout(s_vk.device, s_vk.pipe_layout, NULL);
        if (s_vk.desc_pool)   pvkDestroyDescriptorPool(s_vk.device, s_vk.desc_pool, NULL);
        if (s_vk.set_layout)  pvkDestroyDescriptorSetLayout(s_vk.device, s_vk.set_layout, NULL);
        if (s_vk.sampler)     pvkDestroySampler(s_vk.device, s_vk.sampler, NULL);
        if (s_vk.sampler_linear_clamp) pvkDestroySampler(s_vk.device, s_vk.sampler_linear_clamp, NULL);
        for (u32 i = 0; i < s_vk.samp_count; i++)
            pvkDestroySampler(s_vk.device, s_vk.samp_cache[i].s, NULL);
        if (s_vk.vs)          pvkDestroyShaderModule(s_vk.device, s_vk.vs, NULL);
        if (s_vk.fs)          pvkDestroyShaderModule(s_vk.device, s_vk.fs, NULL);
        if (s_vk.framebuffer) pvkDestroyFramebuffer(s_vk.device, s_vk.framebuffer, NULL);
        if (s_vk.render_pass) pvkDestroyRenderPass(s_vk.device, s_vk.render_pass, NULL);
        for (u32 u = 0; u < RSX_MAX_TEXTURES; u++) vk_destroy_image(&s_vk.tex[u]);
        vk_destroy_image(&s_vk.dummy);
        vk_destroy_image(&s_vk.depth);
        vk_destroy_image(&s_vk.color);
        vk_destroy_image(&s_rs_hi);
        vk_ip_drain();              /* VK_IMG_POOL: anything still kept (idle device) */
        vk_destroy_buffer(&s_vk.vertices);
        vk_destroy_buffer(&s_vk.readback);
        if (s_vk.fence) pvkDestroyFence(s_vk.device, s_vk.fence, NULL);
        if (s_vk.pool)  pvkDestroyCommandPool(s_vk.device, s_vk.pool, NULL);
        for (u32 i = 0; i < VK_PRESENT_SLOTS; i++) {
            if (s_vk.present_fences[i]) pvkDestroyFence(s_vk.device, s_vk.present_fences[i], NULL);
            if (s_vk.present_acquire[i]) pvkDestroySemaphore(s_vk.device, s_vk.present_acquire[i], NULL);
        }
        if (s_vk.window_fence)  pvkDestroyFence(s_vk.device, s_vk.window_fence, NULL);
        if (s_vk.present_pool)  pvkDestroyCommandPool(s_vk.device, s_vk.present_pool, NULL);
        pvkDestroyDevice(s_vk.device, NULL);
    }
    if (s_vk.instance && pvkDestroyInstance) pvkDestroyInstance(s_vk.instance, NULL);
#ifdef _WIN32
    if (s_vk.lib) FreeLibrary((HMODULE)s_vk.lib);
#else
    if (s_vk.lib) dlclose(s_vk.lib);
#endif
    free(s_vk.cpu_verts);
    pthread_mutex_destroy(&s_vk.queue_mu);
    pthread_mutex_destroy(&s_vk.present_mu);
    memset(&s_vk, 0, sizeof s_vk);
}

int rsx_vulkan_backend_pump_messages(void)
{
#ifdef _WIN32
    /* The message queue belongs to the thread that created the window: the
     * host pumps from that thread, as for the D3D12 backend. */
    if (!s_vk.windowed) return 0;
    MSG msg;
    int quit = 0;
    while (PeekMessageA(&msg, NULL, 0, 0, PM_REMOVE)) {
        if (msg.message == WM_QUIT) { quit = 1; continue; }
        TranslateMessage(&msg);
        DispatchMessageA(&msg);
    }
    return (quit || s_vk.window_closed) ? -1 : 0;
#else
    if (!s_vk.windowed) return 0;
    int quit = 0;
    SDL_Event e;
    while (SDL_PollEvent(&e)) {
        if (e.type == SDL_QUIT) quit = 1;
        else if (e.type == SDL_KEYDOWN && e.key.keysym.sym == SDLK_ESCAPE) quit = 1;
        else if (e.type == SDL_KEYDOWN && !e.key.repeat && s_vk.window &&
                 (e.key.keysym.sym == SDLK_F11 ||
                  (e.key.keysym.sym == SDLK_RETURN && (e.key.keysym.mod & KMOD_ALT)))) {
            /* Borderless fullscreen on the window's display, and back. */
            const int full = (SDL_GetWindowFlags(s_vk.window) & SDL_WINDOW_FULLSCREEN_DESKTOP) != 0;
            if (SDL_SetWindowFullscreen(s_vk.window, full ? 0 : SDL_WINDOW_FULLSCREEN_DESKTOP) == 0)
                SDL_ShowCursor(full ? SDL_ENABLE : SDL_DISABLE);
            s_vk_resized = 1;
        } else if (e.type == SDL_WINDOWEVENT &&
                   (e.window.event == SDL_WINDOWEVENT_SIZE_CHANGED || e.window.event == SDL_WINDOWEVENT_RESTORED ||
                    e.window.event == SDL_WINDOWEVENT_MAXIMIZED)) {
            s_vk_resized = 1;
        }
    }
    return quit ? -1 : 0;
#endif
}

void rsx_vulkan_backend_present(void)
{
    rsx_vulkan_backend_present_begin();
    rsx_vulkan_backend_present_finish();
}

void rsx_vulkan_backend_present_begin(void)
{
    if (!s_vk.device) return;
    s_vk.present_split = 1;
    if (s_vk.eng_active) rsx_draw_engine_present();
    else                 vk_cb_present(&s_vk, 0);
    s_vk.present_split = 0;
}

void rsx_vulkan_backend_present_finish(void)
{
    if (!s_vk.device) return;
    pthread_mutex_lock(&s_vk.present_mu);
    vk_present_complete_locked();
    pthread_mutex_unlock(&s_vk.present_mu);
}

u32 rsx_vulkan_backend_presented_center(void)
{
    /* Only a read-back present keeps the centre pixel. */
    return s_vk.present_readback_count ? (0xFF000000u | s_vk.last_center) : 0u;
}

u32 rsx_vulkan_backend_debug_color(void) { return s_vk.clear_argb; }

u32 rsx_vulkan_backend_readback_center(void)
{
    if (s_vk.eng_active) return rsx_draw_engine_readback_center();
    return s_vk.presented ? (0xFF000000u | s_vk.last_center) : 0u;
}

u32 rsx_vulkan_backend_guest_draws(void)
{
    return s_vk.eng_active ? rsx_draw_engine_guest_draws() : s_g.last_draws;
}

int rsx_vulkan_backend_depth_bounds(void)
{
    return s_vk.eng_active && s_vk.depth_bounds_ok;
}

#endif /* !_WIN32 || PS3RECOMP_RSX_VULKAN */
