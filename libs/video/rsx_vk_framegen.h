/*
 * ps3recomp - frame generation on the Vulkan backend (PS3_FRAMEGEN).
 *
 * Included once by rsx_vulkan_backend.c, after the present thread section
 * (it uses that section's stage ring, s_vpt, and the window blit) and before
 * vk_eng_present. Not a header of its own: everything here is static and
 * reaches the backend's state directly. The engine is ZeroFG
 * (third_party/zerofg, through rsx_framegen.h); the pacing is ours.
 *
 *   PS3_FRAMEGEN        unset / 0  off: nothing here runs, the instance and the
 *                                  device are created exactly as before and
 *                                  presents take their usual path
 *                       1          time resampling to a steady output rate
 *                                  (below); for a game whose rate wanders
 *                                  under the target (inFAMOUS: 17-23 fps)
 *                       2          classic x2: R, S, R, S, each real frame and
 *                                  then the frame between it and the next; for
 *                                  a game held at half the target (15 -> 30)
 *   PS3_FRAMEGEN_FPS    the output rate, default 30
 *   PS3_FRAMEGEN_HZ     the display's refresh; default SDL's display mode,
 *                       refined from the swapchain's own rhythm
 *   PS3_FRAMEGEN_SNAP   phases this close to 0 or 1 show the real frame
 *                       instead (default 0.08)
 *   PS3_FRAMEGEN_WAIT_US  how long a slot may wait for its generated frame
 *                       before the real one is shown instead (default 3000)
 *   PS3_FPS_CAP         with frame generation on, caps the real frames (the
 *                       game's rate), e.g. 20 for a steady 20 real / 30 shown
 *   PS3_FRAMEGEN_LEAD_MS  how long before its slot a generation is submitted
 *                       (default 20; at most a slot minus one refresh)
 *   PS3_FRAMEGEN_COMPAT=1  ZeroFG's portable backend only (no subgroup or
 *                       half-precision fast paths), if the automatic one
 *                       ever draws wrong on a driver
 *
 * Read once. Needs the window, the register-file engine path, an effective
 * Vulkan 1.3 device with synchronization2 and
 * shaderStorageImageExtendedFormats, and a graphics queue with compute; with
 * any of them missing, or ZeroFG's Create/Resize failing with both its
 * automatic and its portable backend, one line says why and the normal
 * present path runs. (The instance has then already been made with
 * apiVersion 1.3, which changes nothing for a 1.0 application.)
 *
 * Threads. The presenting thread (the FIFO walker) only copies the flipped
 * surface into one of VK_FG_REAL "real" images, the same GPU copy as the
 * present thread's stage, stamps it with the time of the flip and hands it
 * over. It never waits for the presenter: the ring is big enough that a free
 * image is always there (it waits at most 50 ms, then drops and counts, if
 * the presenter ever holds every image). A thread of its own presents: it
 * acquires a swapchain image every refresh (FIFO, so each acquire returns on
 * the display's rhythm: the presenter's clock), blits the image of the
 * current output slot into it -- the very blit every present makes, so a real
 * frame reaches the screen exactly as it would without frame generation --
 * waits for that blit's fence and presents. An output slot is k refreshes
 * (k = round(refresh / PS3_FRAMEGEN_FPS): 2 at 60 Hz, 3 at 90, 4 at 120).
 *
 * Pacing, PS3_FRAMEGEN=1. Each output slot s starts at vblank time T(s) and
 * shows the picture of content time c = T(s) - L. L is one base frame (a
 * trimmed mean of the last 8 flip intervals, plus half the spread) plus one
 * refresh (the generation is recorded a refresh before its slot) plus 3 ms,
 * and moves at most +3 / -1 ms a slot, so content time runs at an even pace;
 * it never goes backwards. The real frames A, B around c give the phase
 * p = (c - tA) / (tB - tA); within PS3_FRAMEGEN_SNAP of 0 or 1 the real frame
 * is shown, otherwise ZeroFG generates at p into one of VK_FG_OUT output
 * images, submitted a refresh before the slot. If its fence has not signalled
 * PS3_FRAMEGEN_WAIT_US after the slot starts, the nearer real frame is shown
 * instead, on time ("late"). If B has not arrived (a long game frame) A is
 * held. A game at or above the output rate, or below 9 fps (loading, menus),
 * gets no generation at all: the newest real frame at every refresh, as the
 * normal present path does.
 *
 * PS3_FRAMEGEN=2 queues, for each new real frame B after A, a generated
 * frame at 0.5 and then B, and shows one entry per slot; a queue past 4
 * entries drops generated frames first. A late generated frame is replaced
 * by its real frame, which then is not shown twice.
 *
 * Synchronisation (ZeroFG's INTEGRATION.md section 5). One queue, s_vk.queue:
 * every presenter submission and present holds queue_mu for the call only,
 * like every other one; the presenter never takes present_mu and never
 * drains the walker's submit thread (its submissions only touch its own
 * images, the real images whose copies are already in the queue, and the
 * swapchain, which no one else uses in this mode). Each generation command
 * buffer opens with a full barrier on everything submitted before it (the
 * stage copies it reads, and the blits that read the output it overwrites),
 * and one of VK_FG_GEN command buffers / frame contexts is reused only after
 * its fence (frame_context_count = 3). A blit of an output is submitted after
 * its generation and opens with a barrier, so it reads it complete; a real
 * image is overwritten by a stage copy only once the presenter no longer
 * names it (need_min), and that copy, submitted later, opens with a full
 * barrier too.
 *
 * Every ~5 s: "[framegen] real N/s, generated M/s, shown K/s ..." with the
 * GPU time of a generation (timestamps) and the latency L.
 */
#include <math.h>

#if defined(PS3RECOMP_HAVE_FRAMEGEN) && !defined(_WIN32)
#include "rsx_framegen.h"
#define VK_FG_BUILT 1
#else
#define VK_FG_BUILT 0
#endif

#define VK_FG_REAL 8        /* real frames kept: A, B, the newer ones, x2's queue, the one being copied */
#define VK_FG_OUT  3        /* generated: the shown one, the next one, one free */
#define VK_FG_GEN  3        /* generation command buffers = ZeroFG frame contexts */
#define VK_FG_SHOW 2
#define VK_FG_HIST 8
#define VK_FG_MS   1000000.0
#define VK_FG_LOG(...) fprintf(stderr, "[framegen] " __VA_ARGS__)

enum { VK_FG_NONE = 0, VK_FG_SHOW_REAL, VK_FG_SHOW_GEN };

typedef struct vk_fg_pick {
    int    kind;              /* VK_FG_SHOW_REAL / _GEN */
    int    real;              /* REAL: the real image; GEN: the real one shown if it is late */
    u64    real_seq;
    int    out, gen;          /* GEN: the output image, the command buffer that fills it */
    u64    a_seq;             /* GEN: the older frame of the pair (the oldest it names) */
    double content_ns;        /* the time the picture shows */
    int    repeat;            /* the slot before's picture again (x2, queue empty) */
} vk_fg_pick;

typedef struct vk_fg_item { int gen, a, b; u64 a_seq, b_seq; } vk_fg_item;   /* PS3_FRAMEGEN=2's queue */

static struct {
    int      mode_read, mode;     /* PS3_FRAMEGEN: 0 off, 1 resample, 2 x2 */
    u32      inst_api;            /* the instance asked for 1.3 */
    int      dev_ok;              /* the device has the features */
    VkPhysicalDeviceVulkan12Features f12;
    VkPhysicalDeviceVulkan13Features f13;
#if VK_FG_BUILT
    rsx_fg_caps caps;
    rsx_framegen* zfg;
#endif
    int      compat;
    int      on;                  /* the presenter runs and vk_eng_present stages into it */
    int      stopping;            /* atomic */
    int      started;
    pthread_t thread;
    int      sync_ok;
    pthread_mutex_t mu;           /* the real images' seq/t, need_min, the history */
    pthread_cond_t  cv;
    struct { vk_image im; u64 seq, t; int brk, busy; } real[VK_FG_REAL];
    u64      seq, latest, need_min, last_t;
    u64      hist[VK_FG_HIST];
    u32      hist_n, hist_i;
    u64      st_real, st_drop;    /* staged, dropped for want of an image */
    VkImageUsageFlags real_usage, out_usage;
    VkFormat out_fmt;
    vk_image out[VK_FG_OUT];
    VkCommandPool pool;
    VkCommandBuffer gen_cmd[VK_FG_GEN];
    VkFence  gen_fence[VK_FG_GEN];
    int      gen_busy[VK_FG_GEN], gen_timed[VK_FG_GEN];
    u32      gen_next;
    VkCommandBuffer show_cmd[VK_FG_SHOW];
    VkFence  show_fence[VK_FG_SHOW];
    VkSemaphore show_acq[VK_FG_SHOW];
    int      show_busy[VK_FG_SHOW];
    u32      show_next;
    VkQueryPool qp;
    double   tick_ns;
    u64      ts_mask;
    u32      ts_bits;
    double   hz, fps, snap;
    int      hz_forced;
    u32      k;
    u64      wait_ns;
    double   lead_ns;             /* PS3_FRAMEGEN_LEAD_MS: a generation is submitted this long before its slot */
    int      owns_stage;          /* the stage ring in s_vpt was made here */
    int      post;                /* run the post passes (the ordinary present does, the present thread not) */
    /* the presenter's window of statistics */
    u64      w_start, w_real0, w_drop0;
    u32      w_out, w_gen_sub, w_gen_shown, w_real_shown, w_dup, w_late, w_held, w_presents, w_fail, w_ts_n;
    double   w_ts_sum, w_ts_max, w_L_sum, w_age_sum;
    u32      w_L_n, w_age_n;
} s_fg;

static int vk_fg_mode(void)
{
    if (!s_fg.mode_read) {
        s_fg.mode_read = 1;
        const char* e = getenv("PS3_FRAMEGEN");
        if (!e || !*e || !strcmp(e, "0") || !strcmp(e, "off")) s_fg.mode = 0;
        else if (!strcmp(e, "1") || !strcmp(e, "on") || !strcmp(e, "resample")) s_fg.mode = 1;
        else if (!strcmp(e, "2") || !strcmp(e, "x2")) s_fg.mode = 2;
        else { VK_FG_LOG("PS3_FRAMEGEN=%s not understood (0, 1 or 2): off\n", e); s_fg.mode = 0; }
        if (s_fg.mode && !VK_FG_BUILT) {
            VK_FG_LOG("PS3_FRAMEGEN=%s, but this build has no frame generation (CMake PS3RECOMP_FRAMEGEN): off\n", e);
            s_fg.mode = 0;
        }
    }
    return s_fg.mode;
}

/* ---- instance and device (vk_init_all) ------------------------------------ */

/* The instance's apiVersion: 1.0 as always, 1.3 when frame generation is
 * asked for and there is a window to present it to. */
static u32 vk_fg_instance_api(void)
{
    s_fg.inst_api = 0;
    if (!vk_fg_mode()) return VK_API_VERSION_1_0;
    if (!s_vk.windowed) { VK_FG_LOG("off: no window\n"); return VK_API_VERSION_1_0; }
    s_fg.inst_api = VK_API_VERSION_1_3;
    return VK_API_VERSION_1_3;
}

static void vk_fg_instance_refused(VkResult r)
{
    VK_FG_LOG("off: vkCreateInstance with apiVersion 1.3 failed (VkResult %d); 1.0 as normal\n", (int)r);
    s_fg.inst_api = 0;
}

/* Before vkCreateDevice: when frame generation is wanted and the device can
 * run ZeroFG, turn on shaderStorageImageExtendedFormats in *want and return
 * the pNext chain (synchronization2, shaderFloat16 where the device has it).
 * Otherwise NULL and *want untouched: the device is created as always. */
static const void* vk_fg_device_prepare(VkPhysicalDeviceFeatures* want)
{
    s_fg.dev_ok = 0;
    if (!s_fg.inst_api) return NULL;
#if VK_FG_BUILT
    const char* why = NULL;
    VkPhysicalDeviceProperties p;
    pvkGetPhysicalDeviceProperties(s_vk.phys, &p);
    PFN_vkGetPhysicalDeviceFeatures2 gf2 = (PFN_vkGetPhysicalDeviceFeatures2)
        pvkGetInstanceProcAddr(s_vk.instance, "vkGetPhysicalDeviceFeatures2");
    PFN_vkGetPhysicalDeviceProperties2 gp2 = (PFN_vkGetPhysicalDeviceProperties2)
        pvkGetInstanceProcAddr(s_vk.instance, "vkGetPhysicalDeviceProperties2");
    VkPhysicalDeviceVulkan12Features h12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    VkPhysicalDeviceVulkan13Features h13 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
                                             .pNext = &h12 };
    VkPhysicalDeviceFeatures2 f2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &h13 };
    if (p.apiVersion < VK_API_VERSION_1_3) why = "the device is not Vulkan 1.3";
    else if (!gf2 || !gp2) why = "no vkGetPhysicalDeviceFeatures2";
    else {
        gf2(s_vk.phys, &f2);
        if (!h13.synchronization2) why = "no synchronization2";
        else if (!f2.features.shaderStorageImageExtendedFormats) why = "no shaderStorageImageExtendedFormats";
    }
    u32 ts_bits = 0;
    if (!why) {
        u32 n = 0;
        pvkGetPhysicalDeviceQueueFamilyProperties(s_vk.phys, &n, NULL);
        VkQueueFamilyProperties qf[64];
        if (n > 64) n = 64;
        pvkGetPhysicalDeviceQueueFamilyProperties(s_vk.phys, &n, qf);
        if (s_vk.queue_family >= n || !(qf[s_vk.queue_family].queueFlags & VK_QUEUE_COMPUTE_BIT))
            why = "the queue has no compute";
        else ts_bits = qf[s_vk.queue_family].timestampValidBits;
    }
    if (why) {
        VK_FG_LOG("off: %s; the normal present path\n", why);
        s_fg.inst_api = 0;
        return NULL;
    }
    VkPhysicalDeviceSubgroupSizeControlProperties ssc = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES };
    VkPhysicalDeviceSubgroupProperties sg = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
                                              .pNext = &ssc };
    VkPhysicalDeviceProperties2 p2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &sg };
    gp2(s_vk.phys, &p2);
    memset(&s_fg.caps, 0, sizeof s_fg.caps);
    s_fg.caps.api_version = p.apiVersion < s_fg.inst_api ? p.apiVersion : s_fg.inst_api;
    s_fg.caps.synchronization2 = 1;
    s_fg.caps.storage_ext_formats = 1;
    s_fg.caps.shader_float16 = h12.shaderFloat16 ? 1 : 0;
    s_fg.caps.subgroup_size = sg.subgroupSize;
    s_fg.caps.subgroup_min = ssc.minSubgroupSize;
    s_fg.caps.subgroup_max = ssc.maxSubgroupSize;
    s_fg.caps.subgroup_ops = sg.supportedOperations;
    s_fg.caps.subgroup_stages = sg.supportedStages;
    s_fg.ts_bits = ts_bits;
    s_fg.tick_ns = p.limits.timestampPeriod;
    memset(&s_fg.f12, 0, sizeof s_fg.f12);
    memset(&s_fg.f13, 0, sizeof s_fg.f13);
    s_fg.f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    s_fg.f12.shaderFloat16 = h12.shaderFloat16;
    s_fg.f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    s_fg.f13.pNext = &s_fg.f12;
    s_fg.f13.synchronization2 = VK_TRUE;
    want->shaderStorageImageExtendedFormats = VK_TRUE;
    s_fg.dev_ok = 1;
    return &s_fg.f13;
#else
    (void)want;
    return NULL;
#endif
}

/* vkCreateDevice refused the chain: back to the device as always. */
static void vk_fg_device_refused(VkPhysicalDeviceFeatures* want, VkDeviceCreateInfo* dci, VkResult r)
{
    VK_FG_LOG("off: vkCreateDevice with its features failed (VkResult %d); the normal device\n", (int)r);
    want->shaderStorageImageExtendedFormats = VK_FALSE;
    dci->pNext = NULL;
    s_fg.dev_ok = 0;
    s_fg.inst_api = 0;
}

#if VK_FG_BUILT

/* ---- the presenting thread: stage ------------------------------------------ */

/* mu held. A real image to copy into: one never used, else the oldest the
 * presenter no longer names. -1: none. */
static int vk_fg_free_real_locked(void)
{
    int best = -1;
    for (int i = 0; i < VK_FG_REAL; i++) {
        if (s_fg.real[i].busy) continue;
        if (!s_fg.real[i].seq) return i;
        if (s_fg.real[i].seq < s_fg.need_min && (best < 0 || s_fg.real[i].seq < s_fg.real[best].seq)) best = i;
    }
    return best;
}

static void vk_fg_stage(u32 surface)
{
    const u64 now = rsx_present_thread_now();
    vk_eng_obj* o = vk_eng_get(surface, VK_ENG_COLOR);
    if (!o) return;
    pthread_mutex_lock(&s_fg.mu);
    int slot = vk_fg_free_real_locked();
    while (slot < 0 && !__atomic_load_n(&s_fg.stopping, __ATOMIC_ACQUIRE) &&
           rsx_present_thread_now() - now < 50000000ull) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_nsec += 5000000L;
        if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
        pthread_cond_timedwait(&s_fg.cv, &s_fg.mu, &ts);
        slot = vk_fg_free_real_locked();
    }
    if (slot < 0) { s_fg.st_drop++; pthread_mutex_unlock(&s_fg.mu); return; }
    s_fg.real[slot].seq = 0;              /* not the presenter's to name until it is staged */
    s_fg.real[slot].busy = 1;
    pthread_mutex_unlock(&s_fg.mu);

    /* The present thread's stage (vk_pt_stage), into this real image, on its
     * ring (vk_pt_wait_stages waits for these copies too). */
    int ok = 0;
    const u32 c = s_vpt.stage_next;
    s_vpt.stage_next = (c + 1u) % VK_PT_STAGE_CMDS;
    if (__atomic_load_n(&s_vpt.stage_busy[c], __ATOMIC_ACQUIRE)) {
        pvkWaitForFences(s_vk.device, 1, &s_vpt.stage_fences[c], VK_TRUE, UINT64_MAX);
        __atomic_store_n(&s_vpt.stage_busy[c], 0, __ATOMIC_RELEASE);
    }
    pthread_mutex_lock(&s_vk.present_mu);
    VkCommandBuffer cb = s_vpt.stage_cmds[c];
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    if (pvkResetCommandBuffer(cb, 0) == VK_SUCCESS && pvkBeginCommandBuffer(cb, &bi) == VK_SUCCESS) {
        vk_cmd_after_everything(cb);
        vk_barrier_image_on(cb, o->im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
        vk_barrier_image_on(cb, s_fg.real[slot].im.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
        VkImageBlit blit = {
            .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .srcOffsets = { { 0, 0, 0 }, { (int32_t)o->w, (int32_t)o->h, 1 } },
            .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .dstOffsets = { { 0, 0, 0 }, { (int32_t)s_vk.width, (int32_t)s_vk.height, 1 } },
        };
        pvkCmdBlitImage(cb, o->im.img, VK_IMAGE_LAYOUT_GENERAL,
                        s_fg.real[slot].im.img, VK_IMAGE_LAYOUT_GENERAL, 1, &blit,
                        (o->w == s_vk.width && o->h == s_vk.height) ? VK_FILTER_NEAREST : VK_FILTER_LINEAR);
        VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                            .commandBufferCount = 1, .pCommandBuffers = &cb };
        pvkResetFences(s_vk.device, 1, &s_vpt.stage_fences[c]);
        if (pvkEndCommandBuffer(cb) == VK_SUCCESS && vk_queue_submit(&si, s_vpt.stage_fences[c]) == VK_SUCCESS) {
            __atomic_store_n(&s_vpt.stage_busy[c], 1, __ATOMIC_RELEASE);
            s_vk.present_order = 1;       /* later writes to the surface wait for this copy */
            ok = 1;
        }
    }
    pthread_mutex_unlock(&s_vk.present_mu);
    if (!ok) VK_FG_LOG("stage copy failed\n");

    pthread_mutex_lock(&s_fg.mu);
    if (ok) {
        const u64 gap = s_fg.last_t ? now - s_fg.last_t : 0;
        s_fg.real[slot].seq = ++s_fg.seq;
        s_fg.real[slot].t = now;
        s_fg.real[slot].brk = !s_fg.last_t || gap > 150000000ull;   /* a pause: nothing generated across it */
        if (!s_fg.real[slot].brk) {
            s_fg.hist[s_fg.hist_i] = gap;
            s_fg.hist_i = (s_fg.hist_i + 1u) % VK_FG_HIST;
            if (s_fg.hist_n < VK_FG_HIST) s_fg.hist_n++;
        }
        s_fg.last_t = now;
        s_fg.latest = s_fg.real[slot].seq;
        s_fg.st_real++;
    }
    s_fg.real[slot].busy = 0;
    pthread_cond_broadcast(&s_fg.cv);
    pthread_mutex_unlock(&s_fg.mu);
}

/* ---- the presenter ----------------------------------------------------------- */

typedef struct vk_fg_pt {             /* the presenter thread's own state */
    vk_fg_pick shown, plan;
    double R;                         /* refresh period, ns */
    double Rm; u32 Rm_n;
    double vbt;                       /* the vblank time of this iteration (smoothed) */
    u64    vb, next_slot_vb, prev_acq;
    u64    step;                      /* refreshes the last iteration advanced (2 when the system shows us at half the refresh) */
    int    clock;
    double L, last_c;
    int    passthrough, L_init;
    u64    cursor;                    /* resample: the older frame of the last plan */
    vk_fg_item q[8]; u32 qn;          /* x2 */
    u64    q_seq, q_prev_seq, skip_seq;
    int    q_prev;
    u32    out_next;
    u64    lead;                      /* refreshes before its slot a picture is planned (and its generation submitted) */
} vk_fg_pt;

/* mu held: the trimmed mean of the recent flip intervals and the
 * second-largest one (ns); 0 with fewer than three. */
static double vk_fg_tmean_locked(double* hi)
{
    u32 n = s_fg.hist_n;
    if (n < 3) { *hi = 0.0; return 0.0; }
    u64 v[VK_FG_HIST];
    memcpy(v, s_fg.hist, n * sizeof v[0]);
    for (u32 i = 1; i < n; i++)
        for (u32 j = i; j > 0 && v[j - 1] > v[j]; j--) { u64 t = v[j]; v[j] = v[j - 1]; v[j - 1] = t; }
    double sum = 0.0;
    for (u32 i = 1; i + 1 < n; i++) sum += (double)v[i];
    *hi = (double)v[n - 2];
    return sum / (double)(n - 2);
}

static void vk_fg_need_locked(const vk_fg_pt* P)
{
    u64 m = s_fg.latest;
    if (P->shown.kind == VK_FG_SHOW_REAL && P->shown.real_seq < m) m = P->shown.real_seq;
    if (P->plan.kind && P->plan.real_seq < m) m = P->plan.real_seq;
    if (P->plan.kind == VK_FG_SHOW_GEN && P->plan.a_seq < m) m = P->plan.a_seq;
    if (s_fg.mode == 2) {
        if (P->q_prev >= 0 && P->q_prev_seq < m) m = P->q_prev_seq;
        for (u32 i = 0; i < P->qn; i++) {
            const u64 s = P->q[i].gen ? P->q[i].a_seq : P->q[i].b_seq;
            if (s < m) m = s;
        }
    } else if (P->cursor && P->cursor < m) m = P->cursor;
    if (m != s_fg.need_min) { s_fg.need_min = m; pthread_cond_broadcast(&s_fg.cv); }
}

static int vk_fg_real_ok_locked(int i, u64 seq)
{
    return i >= 0 && i < VK_FG_REAL && seq && s_fg.real[i].seq == seq && !s_fg.real[i].busy;
}

static int vk_fg_newest_locked(void)
{
    int b = -1;
    for (int i = 0; i < VK_FG_REAL; i++)
        if (s_fg.real[i].seq && !s_fg.real[i].busy && (b < 0 || s_fg.real[i].seq > s_fg.real[b].seq)) b = i;
    return b;
}

static void vk_fg_pick_real(vk_fg_pick* pk, int i)
{
    memset(pk, 0, sizeof *pk);
    pk->kind = VK_FG_SHOW_REAL;
    pk->real = i;
    pk->real_seq = s_fg.real[i].seq;
    pk->content_ns = (double)s_fg.real[i].t;
}

/* mu held. PS3_FRAMEGEN=1: what slot time T shows. A GEN pick names the pair
 * in *a, *b and the phase. */
static vk_fg_pick vk_fg_plan_resample(vk_fg_pt* P, double T, int allow_gen, int* a, int* b, float* phase)
{
    vk_fg_pick pk; memset(&pk, 0, sizeof pk);
    const int newest = vk_fg_newest_locked();
    if (newest < 0) return pk;
    double hi = 0.0;
    const double tm = vk_fg_tmean_locked(&hi);
    const double slotP = (double)s_fg.k * P->R;
    if (!P->passthrough && (tm <= 0.0 || tm < 1.05 * slotP || tm > 110.0 * VK_FG_MS)) P->passthrough = 1;
    else if (P->passthrough && tm > 1.12 * slotP && tm < 95.0 * VK_FG_MS) {
        P->passthrough = 0;
        P->L = T - (double)s_fg.real[newest].t;   /* from where the picture is now; it grows from there */
        if (P->L < 0.0) P->L = 0.0;
    }
    if (P->passthrough) {
        vk_fg_pick_real(&pk, newest);
        P->last_c = (double)s_fg.real[newest].t;
        P->cursor = pk.real_seq;
        return pk;
    }
    double Lt = tm + (double)(P->lead ? P->lead : 1u) * P->R + 3.0 * VK_FG_MS + 0.5 * (hi - tm);
    if (Lt < P->R + 2.0 * VK_FG_MS) Lt = P->R + 2.0 * VK_FG_MS;
    if (Lt > 160.0 * VK_FG_MS) Lt = 160.0 * VK_FG_MS;
    double d = Lt - P->L;
    if (d > 3.0 * VK_FG_MS) d = 3.0 * VK_FG_MS;
    if (d < -1.0 * VK_FG_MS) d = -1.0 * VK_FG_MS;
    P->L += d;
    double c = T - P->L;
    if (c < P->last_c) c = P->last_c;          /* never backwards */
    P->last_c = c;
    s_fg.w_L_sum += P->L / VK_FG_MS; s_fg.w_L_n++;

    int A = -1, B = -1, oldest = -1;
    for (int i = 0; i < VK_FG_REAL; i++) {
        if (!s_fg.real[i].seq || s_fg.real[i].busy) continue;
        if (oldest < 0 || s_fg.real[i].seq < s_fg.real[oldest].seq) oldest = i;
        if ((double)s_fg.real[i].t <= c && (A < 0 || s_fg.real[i].seq > s_fg.real[A].seq)) A = i;
    }
    if (A < 0) { vk_fg_pick_real(&pk, oldest); P->cursor = pk.real_seq; return pk; }
    for (int i = 0; i < VK_FG_REAL; i++) {
        if (!s_fg.real[i].seq || s_fg.real[i].busy || s_fg.real[i].seq <= s_fg.real[A].seq) continue;
        if (B < 0 || s_fg.real[i].seq < s_fg.real[B].seq) B = i;
    }
    P->cursor = s_fg.real[A].seq;
    if (B < 0) { vk_fg_pick_real(&pk, A); s_fg.w_held++; return pk; }   /* B not here yet: hold A */
    const double tA = (double)s_fg.real[A].t, tB = (double)s_fg.real[B].t;
    const double p = tB > tA ? (c - tA) / (tB - tA) : 1.0;
    if (s_fg.real[B].brk || p < s_fg.snap || !allow_gen) { vk_fg_pick_real(&pk, p < 0.5 || s_fg.real[B].brk ? A : B); return pk; }
    if (p > 1.0 - s_fg.snap) { vk_fg_pick_real(&pk, B); return pk; }
    vk_fg_pick_real(&pk, p < 0.5 ? A : B);     /* the fallback */
    pk.kind = VK_FG_SHOW_GEN;
    pk.a_seq = s_fg.real[A].seq;
    pk.content_ns = c;
    *a = A; *b = B; *phase = (float)p;
    return pk;
}

/* mu held. PS3_FRAMEGEN=2: the next entry of the queue, after taking in the
 * frames staged since the last call. NONE when the queue is empty. */
static vk_fg_pick vk_fg_plan_x2(vk_fg_pt* P, int allow_gen, int* a, int* b, float* phase)
{
    vk_fg_pick pk; memset(&pk, 0, sizeof pk);
    for (;;) {                                  /* the new frames, oldest first */
        int f = -1;
        for (int i = 0; i < VK_FG_REAL; i++)
            if (s_fg.real[i].seq > P->q_seq && !s_fg.real[i].busy && (f < 0 || s_fg.real[i].seq < s_fg.real[f].seq)) f = i;
        if (f < 0) break;
        const u64 fs = s_fg.real[f].seq;
        if (P->q_prev >= 0 && !s_fg.real[f].brk && vk_fg_real_ok_locked(P->q_prev, P->q_prev_seq) && P->qn < 8) {
            vk_fg_item it = { 1, P->q_prev, f, P->q_prev_seq, fs };
            P->q[P->qn++] = it;
        }
        if (P->qn < 8) { vk_fg_item it = { 0, -1, f, 0, fs }; P->q[P->qn++] = it; }
        P->q_prev = f; P->q_prev_seq = fs; P->q_seq = fs;
    }
    while (P->qn > 4) {                         /* behind: generated frames go first */
        u32 drop = 0;
        for (u32 i = 0; i < P->qn; i++) if (P->q[i].gen) { drop = i; break; }
        if (!P->q[drop].gen) s_fg.st_drop++;
        memmove(&P->q[drop], &P->q[drop + 1], (P->qn - drop - 1) * sizeof P->q[0]);
        P->qn--;
    }
    while (P->qn) {
        vk_fg_item it = P->q[0];
        memmove(&P->q[0], &P->q[1], (P->qn - 1) * sizeof P->q[0]);
        P->qn--;
        if (!it.gen && it.b_seq == P->skip_seq) continue;   /* shown already, for its late generated frame */
        if (!vk_fg_real_ok_locked(it.b, it.b_seq)) continue;
        if (!it.gen) { vk_fg_pick_real(&pk, it.b); return pk; }
        if (!allow_gen || !vk_fg_real_ok_locked(it.a, it.a_seq)) continue;
        vk_fg_pick_real(&pk, it.b);             /* the fallback */
        pk.kind = VK_FG_SHOW_GEN;
        pk.a_seq = it.a_seq;
        pk.content_ns = 0.5 * ((double)s_fg.real[it.a].t + (double)s_fg.real[it.b].t);
        *a = it.a; *b = it.b; *phase = 0.5f;
        return pk;
    }
    return pk;
}

static void vk_fg_gen_collect(u32 g)
{
    if (!s_fg.qp || !s_fg.gen_timed[g]) return;
    s_fg.gen_timed[g] = 0;
    uint64_t ts[2];
    if (pvkGetQueryPoolResults(s_vk.device, s_fg.qp, 2u * g, 2, sizeof ts, ts, sizeof ts[0],
                               VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return;
    const double ms = (double)((ts[1] - ts[0]) & s_fg.ts_mask) * s_fg.tick_ns / VK_FG_MS;
    s_fg.w_ts_sum += ms; s_fg.w_ts_n++;
    if (ms > s_fg.w_ts_max) s_fg.w_ts_max = ms;
}

static void vk_fg_fill_image(rsx_fg_image* d, const vk_image* im, VkFormat f, VkImageUsageFlags u, u64 seq)
{
    memset(d, 0, sizeof *d);
    d->image = im->img; d->view = im->view; d->layout = VK_IMAGE_LAYOUT_GENERAL; d->format = f;
    d->width = s_vk.width; d->height = s_vk.height; d->usage = u;
    d->create_flags = vk_image_flags();
    d->sequence = seq;
}

/* Record and submit a generation of (a, b) at `phase` into output `out`.
 * The command buffer index, or -1. */
static int vk_fg_gen_submit(int a, u64 a_seq, int b, u64 b_seq, float phase, int out)
{
    const u32 g = s_fg.gen_next;
    s_fg.gen_next = (g + 1u) % VK_FG_GEN;
    if (s_fg.gen_busy[g]) {                     /* its frame context is free again only once it ran */
        pvkWaitForFences(s_vk.device, 1, &s_fg.gen_fence[g], VK_TRUE, UINT64_MAX);
        s_fg.gen_busy[g] = 0;
        vk_fg_gen_collect(g);
    }
    VkCommandBuffer cb = s_fg.gen_cmd[g];
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    if (pvkResetCommandBuffer(cb, 0) != VK_SUCCESS || pvkBeginCommandBuffer(cb, &bi) != VK_SUCCESS) return -1;
    vk_cmd_after_everything(cb);                /* the stage copies it reads; the blits of the output it writes */
    if (s_fg.qp) {
        pvkCmdResetQueryPool(cb, s_fg.qp, 2u * g, 2);
        pvkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, s_fg.qp, 2u * g);
    }
    rsx_fg_image A, B, O;
    vk_fg_fill_image(&A, &s_fg.real[a].im, VK_FORMAT_R8G8B8A8_UNORM, s_fg.real_usage, a_seq);
    vk_fg_fill_image(&B, &s_fg.real[b].im, VK_FORMAT_R8G8B8A8_UNORM, s_fg.real_usage, b_seq);
    vk_fg_fill_image(&O, &s_fg.out[out], s_fg.out_fmt, s_fg.out_usage, 0);
    const int st = rsx_framegen_interpolate(s_fg.zfg, cb, g, &A, &B, phase, &O);
    if (s_fg.qp) pvkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s_fg.qp, 2u * g + 1u);
    if (pvkEndCommandBuffer(cb) != VK_SUCCESS || st != RSX_FG_OK) {
        if (s_fg.w_fail++ < 3) VK_FG_LOG("Interpolate failed: %s\n", rsx_framegen_status_name(st));
        return -1;
    }
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
    pvkResetFences(s_vk.device, 1, &s_fg.gen_fence[g]);
    pthread_mutex_lock(&s_vk.queue_mu);
    const VkResult r = pvkQueueSubmit(s_vk.queue, 1, &si, s_fg.gen_fence[g]);
    pthread_mutex_unlock(&s_vk.queue_mu);
    if (r != VK_SUCCESS) { VK_FG_LOG("vkQueueSubmit (generation) failed (VkResult %d)\n", (int)r); return -1; }
    s_fg.gen_busy[g] = 1;
    s_fg.gen_timed[g] = s_fg.qp != VK_NULL_HANDLE;
    s_fg.w_gen_sub++;
    return (int)g;
}

/* A swapchain image, waited for with a finite timeout (a shutdown is never
 * stuck behind it). 1 = acquired into show_acq[k]. */
static int vk_fg_acquire(u32 k, u32* idx)
{
    int window = s_vk.windowed && (s_vk.swapchain || s_vk_resized) && !vk_window_hidden();
    if (window && s_vk_resized) {
        vk_swapchain_lost();
        window = s_vk.windowed && s_vk.swapchain && !s_vk_resized;
    }
    if (!window) return 0;
    VkResult r;
    for (;;) {
        r = pvkAcquireNextImageKHR(s_vk.device, s_vk.swapchain, 100000000ull /* 100 ms */,
                                   s_fg.show_acq[k], VK_NULL_HANDLE, idx);
        if ((r == VK_TIMEOUT || r == VK_NOT_READY) && !__atomic_load_n(&s_fg.stopping, __ATOMIC_ACQUIRE)) continue;
        break;
    }
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_ERROR_SURFACE_LOST_KHR) { vk_swapchain_lost(); return 0; }
    if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) {
        if (r != VK_TIMEOUT && r != VK_NOT_READY) VK_FG_LOG("vkAcquireNextImageKHR failed (VkResult %d)\n", (int)r);
        return 0;
    }
    return 1;
}

/* The window blit of `img` into swapchain image idx, its fence waited for
 * (so the present below never waits for the GPU inside queue_mu), and the
 * present. */
static void vk_fg_show(u32 k, u32 idx, VkImage img)
{
    VkCommandBuffer cb = s_fg.show_cmd[k];
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    if (pvkResetCommandBuffer(cb, 0) != VK_SUCCESS || pvkBeginCommandBuffer(cb, &bi) != VK_SUCCESS) {
        VK_FG_LOG("show recording failed\n");
        return;   /* an acquired image stays unpresented; a later acquire recycles it */
    }
    vk_record_window_blit_from(cb, idx, img, s_vk.width, s_vk.height);
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                        .waitSemaphoreCount = 1, .pWaitSemaphores = &s_fg.show_acq[k],
                        .pWaitDstStageMask = &wait_stage,
                        .commandBufferCount = 1, .pCommandBuffers = &cb,
                        .signalSemaphoreCount = 1, .pSignalSemaphores = &s_vk.sc_done[idx] };
    pvkResetFences(s_vk.device, 1, &s_fg.show_fence[k]);
    VkResult r = pvkEndCommandBuffer(cb);
    if (r == VK_SUCCESS) {
        pthread_mutex_lock(&s_vk.queue_mu);
        r = pvkQueueSubmit(s_vk.queue, 1, &si, s_fg.show_fence[k]);
        pthread_mutex_unlock(&s_vk.queue_mu);
    }
    if (r != VK_SUCCESS) { VK_FG_LOG("vkQueueSubmit (show) failed (VkResult %d)\n", (int)r); return; }
    pvkWaitForFences(s_vk.device, 1, &s_fg.show_fence[k], VK_TRUE, UINT64_MAX);
    VkPresentInfoKHR pi = {
        .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .waitSemaphoreCount = 1, .pWaitSemaphores = &s_vk.sc_done[idx],
        .swapchainCount = 1, .pSwapchains = &s_vk.swapchain, .pImageIndices = &idx,
    };
    pthread_mutex_lock(&s_vk.queue_mu);
    r = pvkQueuePresentKHR(s_vk.queue, &pi);
    pthread_mutex_unlock(&s_vk.queue_mu);
    s_fg.w_presents++;
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_ERROR_SURFACE_LOST_KHR || r == VK_SUBOPTIMAL_KHR) vk_swapchain_lost();
    else if (r != VK_SUCCESS) VK_FG_LOG("vkQueuePresentKHR failed (VkResult %d)\n", (int)r);
}

static void vk_fg_report(const vk_fg_pt* P, u64 now)
{
    if (!s_fg.w_start) { s_fg.w_start = now; return; }
    if (now - s_fg.w_start < 5000000000ull) return;
    const double s = (double)(now - s_fg.w_start) / 1e9;
    pthread_mutex_lock(&s_fg.mu);
    const u64 real = s_fg.st_real, drop = s_fg.st_drop;
    pthread_mutex_unlock(&s_fg.mu);
    VK_FG_LOG("real %.1f/s, generated %.1f/s, shown %.1f/s (%.1f real + %.1f generated, %.1f repeats), late %u, "
              "held %u, dropped %llu, gen_ms avg %.2f max %.2f (GPU%s), latency ms L %.1f real age %.1f, "
              "presents %.1f/s at %.1f Hz, %s%s\n",
              (double)(real - s_fg.w_real0) / s, (double)s_fg.w_gen_sub / s, (double)s_fg.w_out / s,
              (double)s_fg.w_real_shown / s, (double)s_fg.w_gen_shown / s, (double)s_fg.w_dup / s,
              s_fg.w_late, s_fg.w_held,
              (unsigned long long)(drop - s_fg.w_drop0),
              s_fg.w_ts_n ? s_fg.w_ts_sum / s_fg.w_ts_n : 0.0, s_fg.w_ts_max, s_fg.qp ? "" : " timestamps unavailable",
              s_fg.w_L_n ? s_fg.w_L_sum / s_fg.w_L_n : 0.0, s_fg.w_age_n ? s_fg.w_age_sum / s_fg.w_age_n : 0.0,
              (double)s_fg.w_presents / s, 1e9 / P->R,
              s_fg.mode == 2 ? "x2" : "resample", s_fg.mode == 1 && P->passthrough ? " (passthrough)" : "");
    s_fg.w_start = now; s_fg.w_real0 = real; s_fg.w_drop0 = drop;
    s_fg.w_out = s_fg.w_gen_sub = s_fg.w_gen_shown = s_fg.w_real_shown = s_fg.w_dup = s_fg.w_late = s_fg.w_held = 0;
    s_fg.w_presents = s_fg.w_ts_n = s_fg.w_L_n = s_fg.w_age_n = 0;
    s_fg.w_ts_sum = s_fg.w_ts_max = s_fg.w_L_sum = s_fg.w_age_sum = 0.0;
}

static void* vk_fg_main(void* arg)
{
    (void)arg;
#ifdef __ANDROID__
    prctl(PR_SET_TIMERSLACK, 1000UL, 0, 0, 0);
    if (ps3_android_adpf_register_thread)
        ps3_android_adpf_register_thread((int32_t)syscall(SYS_gettid));
#endif
    static vk_fg_pt P;
    memset(&P, 0, sizeof P);
    P.R = P.Rm = 1e9 / s_fg.hz;
    P.q_prev = -1;
    while (!__atomic_load_n(&s_fg.stopping, __ATOMIC_ACQUIRE)) {
        pthread_mutex_lock(&s_fg.mu);
        while (!s_fg.latest && !__atomic_load_n(&s_fg.stopping, __ATOMIC_ACQUIRE)) {
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            ts.tv_nsec += 100000000L;
            if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
            pthread_cond_timedwait(&s_fg.cv, &s_fg.mu, &ts);
        }
        pthread_mutex_unlock(&s_fg.mu);
        if (__atomic_load_n(&s_fg.stopping, __ATOMIC_ACQUIRE)) break;

        /* Wake just before the refresh the clock expects. With FIFO the
         * acquire then waits for it anyway; with MAILBOX or IMMEDIATE
         * (PS3_VSYNC=0), which never wait, this is the only pacing. */
        if (P.clock) {
            const double wake = P.vbt + P.R - 1.5 * VK_FG_MS;
            const u64 t = rsx_present_thread_now();
            if (wake > (double)t && wake - (double)t < 2.0 * P.R) {
                const u64 w = (u64)wake;
                struct timespec ts = { (time_t)(w / 1000000000ull), (long)(w % 1000000000ull) };
                clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL);
            }
        }
        const u32 k = s_fg.show_next;
        s_fg.show_next = (k + 1u) % VK_FG_SHOW;
        u32 idx = 0;
        if (!vk_fg_acquire(k, &idx)) {
            /* Nothing can be shown (hidden window, lost swapchain): keep only
             * the newest frame and start the clock again once it can. */
            pthread_mutex_lock(&s_fg.mu);
            memset(&P.shown, 0, sizeof P.shown);
            memset(&P.plan, 0, sizeof P.plan);
            P.qn = 0; P.cursor = 0; P.clock = 0;
            vk_fg_need_locked(&P);
            pthread_mutex_unlock(&s_fg.mu);
            if (!__atomic_load_n(&s_fg.stopping, __ATOMIC_ACQUIRE)) {
                struct timespec ts = { 0, 16000000L };
                nanosleep(&ts, NULL);
            }
            continue;
        }
        const u64 now = rsx_present_thread_now();

        /* The clock: each acquire returns on a refresh (FIFO); count them
         * and keep a smoothed vblank time. */
        if (!P.clock) {
            P.clock = 1; P.vbt = (double)now; P.vb = 0; P.next_slot_vb = 0; P.prev_acq = now; P.step = 1;
        } else {
            const double d = (double)(now - P.prev_acq);
            P.prev_acq = now;
            long n = lround(d / P.R);
            if (n < 1) n = 1;
            if (n == 1 && d > 0.7 * P.R && d < 1.3 * P.R) {
                P.Rm += 0.01 * (d - P.Rm);
                if (++P.Rm_n >= 240 && !s_fg.hz_forced) P.R = P.Rm;
            }
            P.vb += (u64)n;
            P.step = (u64)n;
            P.vbt += (double)n * P.R;
            const double err = (double)now - P.vbt;
            if (fabs(err) > 3.0 * P.R) P.vbt = (double)now;
            else P.vbt += 0.05 * err;
        }

        /* A new output slot: its picture, prepared a refresh ago. */
        if (P.vb >= P.next_slot_vb) {
            int a = -1, b = -1; float ph = 0.0f;
            if (!P.plan.kind) {                 /* nothing prepared (the first slot, after a gap) */
                pthread_mutex_lock(&s_fg.mu);
                P.plan = s_fg.mode == 2 ? vk_fg_plan_x2(&P, 0, &a, &b, &ph)
                                        : vk_fg_plan_resample(&P, P.vbt, 0, &a, &b, &ph);
                if (!P.plan.kind) { P.plan = P.shown; P.plan.repeat = 1; }   /* x2, queue empty: the same picture */
                vk_fg_need_locked(&P);
                pthread_mutex_unlock(&s_fg.mu);
            }
            if (P.plan.kind == VK_FG_SHOW_GEN && !P.plan.repeat) {
                const VkResult fr = pvkWaitForFences(s_vk.device, 1, &s_fg.gen_fence[P.plan.gen], VK_TRUE, s_fg.wait_ns);
                if (fr == VK_SUCCESS) {
                    s_fg.gen_busy[P.plan.gen] = 0;
                    vk_fg_gen_collect((u32)P.plan.gen);
                } else {                         /* late: the real frame, on time */
                    P.plan.kind = VK_FG_SHOW_REAL;
                    P.plan.content_ns = (double)s_fg.real[P.plan.real].t;
                    P.skip_seq = P.plan.real_seq;
                    s_fg.w_late++;
                }
            }
            const int dup = P.plan.repeat || (P.plan.kind == VK_FG_SHOW_REAL && P.shown.kind == VK_FG_SHOW_REAL &&
                                              P.plan.real_seq == P.shown.real_seq);
            if (P.plan.kind) {
                if (dup) s_fg.w_dup++;
                else {
                    s_fg.w_out++;
                    __atomic_add_fetch(&s_vk.presented, 1, __ATOMIC_RELAXED);
                    if (P.plan.kind == VK_FG_SHOW_GEN) s_fg.w_gen_shown++;
                    else {
                        s_fg.w_real_shown++;
                        s_fg.w_age_sum += ((double)now - (double)s_fg.real[P.plan.real].t) / VK_FG_MS;
                        s_fg.w_age_n++;
                    }
                }
                P.shown = P.plan;
                P.shown.repeat = 0;
            }
            memset(&P.plan, 0, sizeof P.plan);
            P.next_slot_vb = P.vb + ((s_fg.mode == 1 && P.passthrough) ? 1u : s_fg.k);
        }

        if (P.shown.kind)
            vk_fg_show(k, idx, P.shown.kind == VK_FG_SHOW_GEN ? s_fg.out[P.shown.out].img
                                                              : s_fg.real[P.shown.real].im.img);
        else
            vk_fg_show(k, idx, s_fg.real[0].im.img);    /* not reached: a slot always has a picture */

        /* Prepare the next slot's picture PS3_FRAMEGEN_LEAD_MS ahead (at least
         * by the iteration before it, at most a refresh after this slot), so
         * its generation is not still queued behind the game's batches. */
        {
            u64 lead = (u64)ceil(s_fg.lead_ns / P.R);
            const u64 lmax = s_fg.k > 1 ? s_fg.k - 1u : 1u;
            if (lead > lmax) lead = lmax;
            if (lead < P.step) lead = P.step;
            P.lead = lead;
        }
        if (!P.plan.kind && P.vb + P.lead >= P.next_slot_vb) {
            int a = -1, b = -1; float ph = 0.0f;
            const double T = P.vbt + (double)(P.next_slot_vb - P.vb) * P.R;
            pthread_mutex_lock(&s_fg.mu);
            P.plan = s_fg.mode == 2 ? vk_fg_plan_x2(&P, 1, &a, &b, &ph)
                                    : vk_fg_plan_resample(&P, T, 1, &a, &b, &ph);
            if (!P.plan.kind) { P.plan = P.shown; P.plan.repeat = 1; }
            const u64 a_seq = a >= 0 ? s_fg.real[a].seq : 0, b_seq = b >= 0 ? s_fg.real[b].seq : 0;
            vk_fg_need_locked(&P);               /* the pair stays put until it is submitted */
            pthread_mutex_unlock(&s_fg.mu);
            if (P.plan.kind == VK_FG_SHOW_GEN && !P.plan.repeat) {
                u32 o = P.out_next;
                if (P.shown.kind == VK_FG_SHOW_GEN && o == (u32)P.shown.out) o = (o + 1u) % VK_FG_OUT;
                P.out_next = (o + 1u) % VK_FG_OUT;
                const int g = vk_fg_gen_submit(a, a_seq, b, b_seq, ph, (int)o);
                if (g >= 0) { P.plan.gen = g; P.plan.out = (int)o; }
                else P.plan.kind = VK_FG_SHOW_REAL;
            }
        }

        pthread_mutex_lock(&s_fg.mu);
        vk_fg_need_locked(&P);
        pthread_mutex_unlock(&s_fg.mu);
        vk_fg_report(&P, now);
    }
    return NULL;
}

/* ---- start, stop, the present hook ----------------------------------------- */

static void vk_fg_destroy_image(vk_image* im)   /* the queue is idle */
{
    if (im->view) pvkDestroyImageView(s_vk.device, im->view, NULL);
    if (im->img)  pvkDestroyImage(s_vk.device, im->img, NULL);
    if (im->mem)  pvkFreeMemory(s_vk.device, im->mem, NULL);
    memset(im, 0, sizeof *im);
}

static void vk_fg_free(void)   /* the queue is idle */
{
    if (s_fg.zfg) { rsx_framegen_close(s_fg.zfg); s_fg.zfg = NULL; }
    for (int i = 0; i < VK_FG_REAL; i++) vk_fg_destroy_image(&s_fg.real[i].im);
    for (int i = 0; i < VK_FG_OUT; i++) vk_fg_destroy_image(&s_fg.out[i]);
    for (int i = 0; i < VK_FG_GEN; i++)
        if (s_fg.gen_fence[i]) pvkDestroyFence(s_vk.device, s_fg.gen_fence[i], NULL);
    for (int i = 0; i < VK_FG_SHOW; i++) {
        if (s_fg.show_fence[i]) pvkDestroyFence(s_vk.device, s_fg.show_fence[i], NULL);
        if (s_fg.show_acq[i]) pvkDestroySemaphore(s_vk.device, s_fg.show_acq[i], NULL);
    }
    if (s_fg.qp) pvkDestroyQueryPool(s_vk.device, s_fg.qp, NULL);
    if (s_fg.pool) pvkDestroyCommandPool(s_vk.device, s_fg.pool, NULL);
    if (s_fg.owns_stage) {
        for (u32 i = 0; i < VK_PT_STAGE_CMDS; i++)
            if (s_vpt.stage_fences[i]) pvkDestroyFence(s_vk.device, s_vpt.stage_fences[i], NULL);
        if (s_vpt.stage_pool) pvkDestroyCommandPool(s_vk.device, s_vpt.stage_pool, NULL);
        memset(&s_vpt, 0, sizeof s_vpt);
    }
    if (s_fg.sync_ok) { pthread_cond_destroy(&s_fg.cv); pthread_mutex_destroy(&s_fg.mu); }
    /* Keep what was read at init (the mode, the device's caps) for a restart. */
    const int mode_read = s_fg.mode_read, mode = s_fg.mode, dev_ok = s_fg.dev_ok;
    const u32 inst_api = s_fg.inst_api;
    const rsx_fg_caps caps = s_fg.caps;
    const u32 ts_bits = s_fg.ts_bits;
    const double tick_ns = s_fg.tick_ns;
    memset(&s_fg, 0, sizeof s_fg);
    s_fg.mode_read = mode_read; s_fg.mode = mode; s_fg.dev_ok = dev_ok; s_fg.inst_api = inst_api;
    s_fg.caps = caps; s_fg.ts_bits = ts_bits; s_fg.tick_ns = tick_ns;
}

static double vk_fg_env_num(const char* name, double def, double lo, double hi)
{
    const char* e = getenv(name);
    if (!e || !*e) return def;
    const double v = atof(e);
    return v >= lo && v <= hi ? v : def;
}

#endif /* VK_FG_BUILT */

/* Joins the presenter and frees everything it made. Idempotent. */
static void vk_fg_stop(void)
{
#if VK_FG_BUILT
    if (!s_fg.on && !s_fg.started && !s_fg.pool && !s_fg.zfg && !s_fg.sync_ok) return;
    __atomic_store_n(&s_fg.on, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&s_fg.stopping, 1, __ATOMIC_RELEASE);
    if (s_fg.started) {
        pthread_mutex_lock(&s_fg.mu);
        pthread_cond_broadcast(&s_fg.cv);
        pthread_mutex_unlock(&s_fg.mu);
        pthread_join(s_fg.thread, NULL);
        s_fg.started = 0;
    }
    if (s_vk.device) vk_device_idle();
    vk_fg_free();
#endif
}

/* From vk_eng_init, in place of the present thread: 1 = the presenter runs. */
static int vk_fg_start(void)
{
#if VK_FG_BUILT
    /* vk_eng_init calls it: the engine path, before s_vk.eng_active is set. */
    if (!s_fg.dev_ok || !s_vk.windowed || s_fg.on || !s_vk.device) return 0;
    const char* why = NULL;
    s_fg.stopping = 0;
    if (pthread_mutex_init(&s_fg.mu, NULL) == 0) {
        if (pthread_cond_init(&s_fg.cv, NULL) == 0) s_fg.sync_ok = 1;
        else pthread_mutex_destroy(&s_fg.mu);
    }
    if (!s_fg.sync_ok) why = "no mutex";

    /* Generated frames: A2B10G10R10, which ZeroFG writes directly, where the
     * device can also blit it to the window with linear filtering; else RGBA8
     * (ZeroFG blits its own 10-bit picture into it). */
    VkFormatProperties fp;
    pvkGetPhysicalDeviceFormatProperties(s_vk.phys, VK_FORMAT_A2B10G10R10_UNORM_PACK32, &fp);
    const VkFormatFeatureFlags need10 = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_BLIT_SRC_BIT |
                                        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                        VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    if ((fp.optimalTilingFeatures & need10) == need10) {
        s_fg.out_fmt = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
        s_fg.out_usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    } else {
        s_fg.out_fmt = VK_FORMAT_R8G8B8A8_UNORM;
        s_fg.out_usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    }
    s_fg.real_usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

    VkCommandPoolCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                    .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                                    .queueFamilyIndex = s_vk.queue_family };
    VkCommandBufferAllocateInfo cai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY };
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkSemaphoreCreateInfo semi = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    if (!why && pvkCreateCommandPool(s_vk.device, &pci, NULL, &s_fg.pool) != VK_SUCCESS) why = "no command pool";
    if (!why) {
        cai.commandPool = s_fg.pool; cai.commandBufferCount = VK_FG_GEN;
        if (pvkAllocateCommandBuffers(s_vk.device, &cai, s_fg.gen_cmd) != VK_SUCCESS) why = "no command buffers";
        cai.commandBufferCount = VK_FG_SHOW;
        if (!why && pvkAllocateCommandBuffers(s_vk.device, &cai, s_fg.show_cmd) != VK_SUCCESS) why = "no command buffers";
    }
    for (int i = 0; !why && i < VK_FG_GEN; i++)
        if (pvkCreateFence(s_vk.device, &fci, NULL, &s_fg.gen_fence[i]) != VK_SUCCESS) why = "no fences";
    for (int i = 0; !why && i < VK_FG_SHOW; i++)
        if (pvkCreateFence(s_vk.device, &fci, NULL, &s_fg.show_fence[i]) != VK_SUCCESS ||
            pvkCreateSemaphore(s_vk.device, &semi, NULL, &s_fg.show_acq[i]) != VK_SUCCESS) why = "no fences";
    for (int i = 0; !why && i < VK_FG_REAL; i++)
        if (vk_create_image(&s_fg.real[i].im, VK_FORMAT_R8G8B8A8_UNORM, s_vk.width, s_vk.height,
                            s_fg.real_usage, VK_IMAGE_ASPECT_COLOR_BIT)) why = "no images";
    for (int i = 0; !why && i < VK_FG_OUT; i++)
        if (vk_create_image(&s_fg.out[i], s_fg.out_fmt, s_vk.width, s_vk.height,
                            s_fg.out_usage, VK_IMAGE_ASPECT_COLOR_BIT)) why = "no images";
    /* Every image UNDEFINED -> GENERAL once, cleared (a slot shown before its
     * first copy shows black). */
    if (!why) {
        VkCommandBuffer cb = s_fg.show_cmd[0];
        VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
        VkResult r = pvkBeginCommandBuffer(cb, &bi);
        if (r == VK_SUCCESS) {
            static const VkClearColorValue black = { { 0.0f, 0.0f, 0.0f, 1.0f } };
            const VkImageSubresourceRange cr = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
            for (int i = 0; i < VK_FG_REAL + VK_FG_OUT; i++) {
                const VkImage img = i < VK_FG_REAL ? s_fg.real[i].im.img : s_fg.out[i - VK_FG_REAL].img;
                vk_barrier_image_on(cb, img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED);
                pvkCmdClearColorImage(cb, img, VK_IMAGE_LAYOUT_GENERAL, &black, 1, &cr);
            }
            r = pvkEndCommandBuffer(cb);
        }
        VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
        if (r == VK_SUCCESS) r = vk_queue_submit(&si, s_fg.show_fence[0]);
        if (r == VK_SUCCESS) r = pvkWaitForFences(s_vk.device, 1, &s_fg.show_fence[0], VK_TRUE, UINT64_MAX);
        if (r != VK_SUCCESS) why = "the images could not be prepared";
    }
    /* GPU timestamps for the generation time, where the queue has them. */
    if (!why && s_fg.ts_bits && s_fg.tick_ns > 0.0) {
        VkQueryPoolCreateInfo qi = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                                     .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2u * VK_FG_GEN };
        if (pvkCreateQueryPool(s_vk.device, &qi, NULL, &s_fg.qp) != VK_SUCCESS) s_fg.qp = VK_NULL_HANDLE;
        s_fg.ts_mask = s_fg.ts_bits >= 64 ? ~0ull : ((1ull << s_fg.ts_bits) - 1ull);
    }
    int st = RSX_FG_INVALID, st_known = 0;
    if (!why) {
        st_known = 1;
        s_fg.zfg = rsx_framegen_open(s_vk.instance, s_vk.phys, s_vk.device, pvkGetInstanceProcAddr, &s_fg.caps,
                                     VK_FG_GEN, s_vk.width, s_vk.height, VK_FORMAT_R8G8B8A8_UNORM, s_fg.out_fmt,
                                     vk_env_on("PS3_FRAMEGEN_COMPAT"), &st, &s_fg.compat);
        if (!s_fg.zfg) why = "ZeroFG Create/Resize failed with both backends";
    }
    /* The stage's ring: the present thread's (it is not running), so
     * vk_pt_wait_stages waits for these copies as for its own. */
    if (!why && !s_vpt.stage_pool) {
        memset(&s_vpt, 0, sizeof s_vpt);
        s_fg.owns_stage = 1;
        if (pvkCreateCommandPool(s_vk.device, &pci, NULL, &s_vpt.stage_pool) != VK_SUCCESS) why = "no command pool";
        if (!why) {
            cai.commandPool = s_vpt.stage_pool; cai.commandBufferCount = VK_PT_STAGE_CMDS;
            if (pvkAllocateCommandBuffers(s_vk.device, &cai, s_vpt.stage_cmds) != VK_SUCCESS) why = "no command buffers";
        }
        for (u32 i = 0; !why && i < VK_PT_STAGE_CMDS; i++)
            if (pvkCreateFence(s_vk.device, &fci, NULL, &s_vpt.stage_fences[i]) != VK_SUCCESS) why = "no fences";
    }

    /* The display: its refresh and the output slot in refreshes. */
    s_fg.fps = vk_fg_env_num("PS3_FRAMEGEN_FPS", 30.0, 5.0, 240.0);
    s_fg.hz = vk_fg_env_num("PS3_FRAMEGEN_HZ", 0.0, 20.0, 500.0);
    s_fg.hz_forced = s_fg.hz > 0.0;
    if (!s_fg.hz_forced) {
        SDL_DisplayMode dm;
        const int di = s_vk.window ? SDL_GetWindowDisplayIndex(s_vk.window) : -1;
        if (di >= 0 && SDL_GetCurrentDisplayMode(di, &dm) == 0 && dm.refresh_rate >= 20 && dm.refresh_rate <= 500)
            s_fg.hz = (double)dm.refresh_rate;
        else s_fg.hz = 60.0;
    }
    s_fg.k = (u32)lround(s_fg.hz / s_fg.fps);
    if (s_fg.k < 1) s_fg.k = 1;
    s_fg.snap = vk_fg_env_num("PS3_FRAMEGEN_SNAP", 0.08, 0.0, 0.49);
    s_fg.wait_ns = (u64)(vk_fg_env_num("PS3_FRAMEGEN_WAIT_US", 3000.0, 0.0, 100000.0) * 1000.0);
    s_fg.lead_ns = vk_fg_env_num("PS3_FRAMEGEN_LEAD_MS", 20.0, 0.0, 100.0) * 1e6;
    s_fg.post = !rsx_present_thread_requested();

    if (!why) {
        __atomic_store_n(&s_fg.on, 1, __ATOMIC_RELEASE);
        if (pthread_create(&s_fg.thread, NULL, vk_fg_main, NULL) != 0) {
            __atomic_store_n(&s_fg.on, 0, __ATOMIC_RELEASE);
            why = "no thread";
        } else s_fg.started = 1;
    }
    if (why) {
        VK_FG_LOG("off: %s%s%s; the normal present path\n", why,
                  st_known && !s_fg.zfg ? " -- last status: " : "",
                  st_known && !s_fg.zfg ? rsx_framegen_status_name(st) : "");
        vk_fg_stop();
        return 0;
    }
    VK_FG_LOG("on: %s, %.0f fps out on a %.1f Hz display (a slot = %u refresh%s), ZeroFG %s backend, "
              "generated frames %s, %d real + %d generated images, %ux%u, timestamps %s\n",
              s_fg.mode == 2 ? "x2 (R, S, R, S)" : "time resampling", s_fg.fps, s_fg.hz, s_fg.k,
              s_fg.k == 1 ? "" : "es", s_fg.compat ? "portable (kCompat)" : "automatic",
              s_fg.out_fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ? "A2B10G10R10" : "RGBA8",
              VK_FG_REAL, VK_FG_OUT, s_vk.width, s_vk.height, s_fg.qp ? "on" : "unavailable");
    return 1;
#else
    return 0;
#endif
}

/* From vk_eng_present, on the presenting thread. 1 = staged for the presenter. */
static int vk_fg_present(void* user, u32 surface)
{
#if VK_FG_BUILT
    if (!__atomic_load_n(&s_fg.on, __ATOMIC_ACQUIRE)) return 0;
    /* The post passes as the path frame generation stands in for: the present
     * thread's skips them, the ordinary present runs them. */
    if (s_fg.post) surface = vk_post_frame(user, surface);
    /* The copy below is queued behind the batch (one queue, and the copy
     * starts after a full barrier); VK_FLUSH_NOWAIT: a batch-end flush that
     * need not wait for the GPU, as the present thread's path. */
    if (s_eb_pending) vk_eng_flush_cap();
    vk_fg_stage(surface);
    /* PS3RECOMP_VK_FPS / VK_PRESENT_PROF: the presenter's own presents never
     * reach vk_present_window, so count the real frames here ([RSX FPS]
     * display = real frames a second, with the in-run A/B's ab= tag) and
     * report the walker's per-frame waits once per real frame. */
    if (s_vk.fps_on) {
        pthread_mutex_lock(&s_vk.present_mu);
        metal_frame_rate_guest(&s_vk.fps);
        metal_frame_rate_presented(&s_vk.fps, vk_now_seconds());
        vk_fps_report(0);
        pthread_mutex_unlock(&s_vk.present_mu);
    }
    if (vk_pp_on()) vk_pp_note();
    /* PS3_FPS_CAP caps the REAL frames here (the presenter's own presents
     * never go through vk_queue_present): e.g. PS3_FPS_CAP=20 with
     * PS3_FRAMEGEN=1 keeps the game at a steady 20 and shows 30. The frame is
     * staged first, so the presenter has it while this thread waits. */
    vk_fps_cap_pace();
    return 1;
#else
    (void)user; (void)surface;
    return 0;
#endif
}
