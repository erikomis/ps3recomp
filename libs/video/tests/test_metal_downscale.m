/* PS3_DOWNSCALE: the present's supersampling reduction on a real Metal device,
 * with no window (python3 tools/test_metal_downscale.py builds and runs it).
 *
 *   fit       the drawable sizing (gfx_drawable_fit) and the option's parsing
 *   reduce    a one-pixel checkerboard -- the finest detail a picture holds,
 *             the kind that shimmers on edges -- through eng_blit_to_display
 *             into a drawable three (and one and a half) times smaller must
 *             come out an even grey, every source pixel weighed in; the layer
 *             shrinking the drawable samples instead (bilinear: at 3x one
 *             source pixel in nine, black or white). A flat picture keeps its
 *             value up to the borders, and two reductions in one command
 *             buffer (PS3_FRAMEGEN's two pictures) each get their own result
 *   old       PS3_DOWNSCALE=0, or an internal resolution of 1, or a drawable
 *             as large as the picture: the old present, pixel for pixel
 *   fallback  MetalPerformanceShaders missing: one line, the option off, the
 *             frame still presented (sampled)
 *   unreadable a display buffer a shader may not read turns it off; without a
 *             window the drawable stays the internal size (both checks after
 *             the inFAMOUS 1 port's test of the same path) */
#include "../rsx_metal_backend.m"
#include <assert.h>

/* What eng_blit_to_display (and the window code the file carries) reaches
 * outside it. The menu stays closed. */
float cellAvconfExt_display_gamma(void) { return 1.0f; }
volatile int g_ps3_overlay_active;
void ps3_overlay_render(void* cb, void* dst) { (void)cb; (void)dst; assert(!"menu closed"); }
volatile uint32_t g_pad_mouse_buttons;

static id<MTLTexture> tex(NSUInteger w, NSUInteger h, MTLTextureUsage usage)
{
    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:w height:h mipmapped:NO];
    td.usage = usage;
    td.storageMode = MTLStorageModeShared;
    id<MTLTexture> t = [s_dev newTextureWithDescriptor:td];
    assert(t);
    return t;
}

enum { PAT_CHECKER, PAT_FLAT, PAT_RAMP };
static id<MTLTexture> picture(NSUInteger w, NSUInteger h, int pat)
{
    id<MTLTexture> t = tex(w, h, MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget);
    uint8_t* px = malloc(w * h * 4);
    for (NSUInteger y = 0; y < h; y++)
        for (NSUInteger x = 0; x < w; x++) {
            uint8_t* p = px + (y * w + x) * 4;
            const uint8_t v = pat == PAT_CHECKER ? (((x ^ y) & 1) ? 255 : 0)
                            : pat == PAT_FLAT    ? 200
                            : (uint8_t)(x * 255 / (w - 1));
            p[0] = p[1] = p[2] = v; p[3] = 255;
        }
    [t replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:px bytesPerRow:w * 4];
    free(px);
    return t;
}

static id<MTLTexture> drawable(NSUInteger w, NSUInteger h)
{
    return tex(w, h, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
}

static uint8_t* pixels(id<MTLTexture> t)
{
    uint8_t* px = malloc([t width] * [t height] * 4);
    [t getBytes:px bytesPerRow:[t width] * 4 fromRegion:MTLRegionMake2D(0, 0, [t width], [t height]) mipmapLevel:0];
    return px;
}

static void present(id<MTLTexture> src, id<MTLTexture> dst)
{
    id<MTLCommandBuffer> cb = [s_queue commandBuffer];
    eng_blit_to_display(cb, src, dst);
    [cb commit];
    [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusCompleted);
}

/* The green channel's range away from the borders (m pixels in). */
static void range(id<MTLTexture> t, int m, int* lo, int* hi)
{
    uint8_t* px = pixels(t);
    const int w = (int)[t width], h = (int)[t height];
    *lo = 255; *hi = 0;
    for (int y = m; y < h - m; y++)
        for (int x = m; x < w - m; x++) {
            const int v = px[(y * w + x) * 4 + 1];
            if (v < *lo) *lo = v;
            if (v > *hi) *hi = v;
        }
    free(px);
}

static void set_down(const char* env, float scale)
{
    if (env) setenv("PS3_DOWNSCALE", env, 1); else unsetenv("PS3_DOWNSCALE");
    s_res_scale = scale;
    gfx_downscale_load();
}

static void check_fit(void)
{
    double w, h;
    /* this Mac's 1280x720-point window on a Retina screen: 2560x1440 pixels */
    gfx_drawable_fit(2560, 1440, 3840, 2160, 0, 1, &w, &h); assert(w == 2560 && h == 1440);   /* x3 */
    gfx_drawable_fit(2560, 1440, 3200, 1800, 0, 1, &w, &h); assert(w == 2560 && h == 1440);   /* x2.5 */
    gfx_drawable_fit(2560, 1440, 2560, 1440, 0, 1, &w, &h); assert(w == 2560 && h == 1440);   /* x2: as large */
    gfx_drawable_fit(2560, 1440, 1920, 1080, 0, 1, &w, &h); assert(w == 1920 && h == 1080);   /* x1.5: smaller */
    /* fullscreen on its 3024x1964 pixels: fitted 3024x1701 */
    gfx_drawable_fit(3024, 1964, 3840, 2160, 0, 1, &w, &h); assert(w == 3024 && h == 1701);
    gfx_drawable_fit(3024, 1964, 2560, 1440, 0, 1, &w, &h); assert(w == 2560 && h == 1440);
    /* PS3_ASPECT=21:9 at x3 (5040x2160) in the 16:9 window: the wide shape */
    gfx_drawable_fit(2560, 1440, 5040, 2160, 0, 1, &w, &h); assert(w == 2560 && h == 1097);
    /* off, or MetalFX up only: the picture's size; MetalFX as it was */
    gfx_drawable_fit(2560, 1440, 3840, 2160, 0, 0, &w, &h); assert(w == 3840 && h == 2160);
    gfx_drawable_fit(2560, 1440, 3840, 2160, 1, 0, &w, &h); assert(w == 3840 && h == 2160);
    gfx_drawable_fit(2560, 1440, 1280, 720, 1, 1, &w, &h);  assert(w == 2560 && h == 1440);
    gfx_drawable_fit(0, 0, 3840, 2160, 1, 1, &w, &h);       assert(w == 3840 && h == 2160);   /* no view yet */
    assert(gfx_downscale_from(NULL) == 1 && gfx_downscale_from("") == 1);
    assert(gfx_downscale_from("1") == 1 && gfx_downscale_from("lanczos") == 1 && gfx_downscale_from("on") == 1);
    assert(gfx_downscale_from("0") == 0 && gfx_downscale_from("off") == 0 && gfx_downscale_from("OFF") == 0);
    set_down(NULL, 3.0f);  assert(s_gfx_down && s_gfx_down_on);
    set_down("0", 3.0f);   assert(!s_gfx_down && !s_gfx_down_on);
    set_down(NULL, 1.0f);  assert(!s_gfx_down && !s_gfx_down_on);   /* native: the old path */
    set_down(NULL, 1.5f);  assert(s_gfx_down);
    /* PS3_RES_SCALE=auto: the largest quarter step that fits the pixels it is shown in */
    assert(res_scale_from("auto") == 0.0f && res_scale_from("AUTO") == 0.0f);
    assert(res_scale_from(NULL) == 1.0f && res_scale_from("2") == 2.0f && res_scale_from("1440p") == 2.0f);
    assert(res_scale_from("2.6") == 2.5f && res_scale_from("9") == 1.0f && res_scale_from("x") == 1.0f);
    assert(rsx_res_scale_for(2560, 1440, 1280, 720) == 2.0f);    /* 1440p: 1:1 */
    assert(rsx_res_scale_for(1920, 1080, 1280, 720) == 1.5f);    /* 1080p */
    assert(rsx_res_scale_for(3840, 2160, 1280, 720) == 3.0f);    /* 4K */
    assert(rsx_res_scale_for(5120, 2880, 1280, 720) == 4.0f);    /* 5K */
    assert(rsx_res_scale_for(3024, 1964, 1280, 720) == 2.25f);   /* MacBook Pro 14": width bound */
    assert(rsx_res_scale_for(3440, 1440, 1280, 720) == 2.0f);    /* ultrawide at 16:9: height bound */
    assert(rsx_res_scale_for(3440, 1440, 1680, 720) == 2.0f);    /* ultrawide at PS3_ASPECT=21:9 */
    assert(rsx_res_scale_for(2560, 1440, 1680, 720) == 1.5f);    /* 21:9 in a 16:9 screen: width bound */
    assert(rsx_res_scale_for(1280, 720, 1280, 720) == 1.0f && rsx_res_scale_for(800, 600, 1280, 720) == 1.0f);
    assert(rsx_res_scale_for(7680, 4320, 1280, 720) == 4.0f);    /* capped */
    assert(rsx_res_scale_for(0, 0, 1280, 720) == 1.0f);
    setenv("PS3_RES_SCALE", "auto", 1);
    s_headless = 1; res_scale_load(); assert(s_res_scale == 1.0f);   /* no window: native */
    setenv("PS3_RES_SCALE", "1.5", 1);
    res_scale_load(); assert(s_res_scale == 1.5f);
    unsetenv("PS3_RES_SCALE"); s_res_scale = 1.0f; res_axes_update();
    puts("[downscale] fit and parsing passed");
}

static void check_reduce(void)
{
    set_down(NULL, 3.0f);
    id<MTLTexture> src = picture(192, 108, PAT_CHECKER), dst = drawable(64, 36);
    present(src, dst);
    if (!s_gfx_down_on) { puts("[downscale] MetalPerformanceShaders not available here; fallback taken"); return; }
    assert(s_gfx_ds_out && [s_gfx_ds_out width] == 64 && [s_gfx_ds_out height] == 36 &&
           [s_gfx_ds_out storageMode] == MTLStorageModePrivate);
    int lo, hi;
    range(dst, 0, &lo, &hi);
    printf("[downscale] checkerboard 192x108 -> 64x36 (x3): %d..%d, borders included\n", lo, hi);
    assert(lo >= 120 && hi <= 135);           /* an even grey; sampling gives 0 and 255 */

    /* the same sizes keep the output */
    id<MTLTexture> again = s_gfx_ds_out;
    present(src, dst);
    assert(s_gfx_ds_out == again);

    /* x1.5, the 3840x2160 picture in this Mac's 2560x1440-pixel window */
    id<MTLTexture> src15 = picture(384, 216, PAT_CHECKER), dst15 = drawable(256, 144);
    present(src15, dst15);
    range(dst15, 0, &lo, &hi);
    printf("[downscale] checkerboard 384x216 -> 256x144 (x1.5): %d..%d\n", lo, hi);
    assert(lo >= 110 && hi <= 145);
    { /* what the layer did with it: bilinear, the same sizes */
      id<MTLTexture> lin = drawable(256, 144);
      id<MTLCommandBuffer> cb = [s_queue commandBuffer];
      id<MTLRenderPipelineState> ps = s_eng_blit_pso;
      MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
      rp.colorAttachments[0].texture = lin; rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
      rp.colorAttachments[0].storeAction = MTLStoreActionStore;
      id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
      [e setRenderPipelineState:ps];
      [e setFragmentTexture:src15 atIndex:0];
      [e setFragmentSamplerState:s_eng_linear_sampler atIndex:0];
      const struct { float gamma, sharp, px[2], vib, con, vig, grain, time, lsz, lamt, pad,
                     csh, cmid, chi, cla; } p = { 1.0f, 0.0f, { 1.0f / 256, 1.0f / 144 }, 0.0f, 1.0f };
      [e setFragmentBytes:&p length:sizeof p atIndex:0];
      [e setFragmentTexture:src15 atIndex:1];
      [e setFragmentSamplerState:s_eng_linear_sampler atIndex:1];
      [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
      [e endEncoding];
      [cb commit]; [cb waitUntilCompleted];
      int blo, bhi; range(lin, 0, &blo, &bhi);
      printf("[downscale] the same with the layer's bilinear sampling: %d..%d\n", blo, bhi);
      assert(bhi - blo > 2 * (hi - lo)); }

    /* a flat picture stays flat up to the borders (the edge mode clamps) */
    id<MTLTexture> flat = picture(192, 108, PAT_FLAT);
    present(flat, dst);
    range(dst, 0, &lo, &hi);
    assert(lo >= 199 && hi <= 201);

    /* PS3_FRAMEGEN: two pictures reduced in one command buffer, each into its
     * own target, share the kernel's output in turn and must not mix */
    id<MTLTexture> ramp = picture(192, 108, PAT_RAMP), d1 = drawable(64, 36), d2 = drawable(64, 36);
    id<MTLCommandBuffer> cb = [s_queue commandBuffer];
    eng_blit_to_display(cb, src, d1);
    eng_blit_to_display(cb, ramp, d2);
    [cb commit]; [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusCompleted);
    range(d1, 0, &lo, &hi);
    assert(lo >= 120 && hi <= 135);
    uint8_t* px = pixels(d2);
    for (int y = 0; y < 36; y++)
        for (int x = 1; x < 64; x++) assert(px[(y * 64 + x) * 4 + 1] >= px[(y * 64 + x - 1) * 4 + 1]);
    assert(px[1] < 10 && px[63 * 4 + 1] > 245);
    free(px);
    puts("[downscale] reduce passed");
}

/* The old present for a 3x smaller drawable: the point sampler takes the
 * pixel under each centre, (3x+1, 3y+1). */
static void check_old(void)
{
    id<MTLTexture> src = picture(192, 108, PAT_CHECKER);
    const char* envs[] = { "0", "off" };
    for (int k = 0; k < 3; k++) {
        if (k < 2) set_down(envs[k], 3.0f); else set_down(NULL, 1.0f);   /* or native */
        assert(!s_gfx_down_on);
        id<MTLTexture> dst = drawable(64, 36);
        present(src, dst);
        uint8_t* px = pixels(dst);
        for (int y = 0; y < 36; y++)
            for (int x = 0; x < 64; x++) {
                const uint8_t want = (((3 * x + 1) ^ (3 * y + 1)) & 1) ? 255 : 0;
                assert(px[(y * 64 + x) * 4 + 1] == want && px[(y * 64 + x) * 4 + 3] == 255);
            }
        free(px);
        assert(!s_gfx_ds_out);                 /* the kernel never ran */
    }
    /* on, but the drawable as large as the picture: the same bytes as off */
    id<MTLTexture> ramp = picture(192, 108, PAT_RAMP), a = drawable(192, 108), b = drawable(192, 108);
    set_down("0", 3.0f);  present(ramp, a);
    set_down(NULL, 3.0f); present(ramp, b);
    assert(s_gfx_down_on && !s_gfx_ds_out);
    uint8_t* pa = pixels(a), *pb = pixels(b);
    assert(!memcmp(pa, pb, 192 * 108 * 4));
    free(pa); free(pb);
    puts("[downscale] old path passed");
}

static void check_fallback(void)
{
    s_gfx_ds_class = "PS3NoSuchLanczosScale";
    set_down(NULL, 3.0f);
    id<MTLTexture> src = picture(192, 108, PAT_FLAT), dst = drawable(64, 36);
    present(src, dst);
    assert(!s_gfx_down_on && !s_gfx_ds_kernel && !s_gfx_ds_out);
    int lo, hi;
    range(dst, 0, &lo, &hi);
    assert(lo == 200 && hi == 200);           /* still presented, sampled */
    present(src, dst);                        /* and the line is said once */
    puts("[downscale] fallback passed");
}

/* A display buffer a shader may not read: the reduction gives up for good,
 * and with no window (or after giving up) the drawable is the internal size. */
static void check_unreadable(void)
{
    set_down(NULL, 3.0f);
    res_axes_update();
    s_width = 64; s_height = 36;
    s_layer = [CAMetalLayer layer];
    wm_keep_drawable();                       /* no window: the picture's size */
    assert(s_layer.drawableSize.width == 192 && s_layer.drawableSize.height == 108);
    id<MTLTexture> bad = tex(192, 108, MTLTextureUsageRenderTarget);
    id<MTLCommandBuffer> cb = [s_queue commandBuffer];
    assert(gfx_downscale(cb, bad, 64, 36) == nil);
    [cb commit]; [cb waitUntilCompleted];
    assert(!s_gfx_down_on && !s_gfx_ds_out);
    wm_keep_drawable();
    assert(s_layer.drawableSize.width == 192 && s_layer.drawableSize.height == 108);
    s_layer = nil;
    puts("[downscale] unreadable source passed");
}

int main(int argc, char** argv)
{
    @autoreleasepool {
        assert(argc == 2);
        s_dev = MTLCreateSystemDefaultDevice();
        if (!s_dev) { puts("[downscale] no Metal device; skipped"); return 0; }
        s_queue = [s_dev newCommandQueue];
        assert(s_queue && eng_init(NULL, 0, 0) == 0);
        if      (!strcmp(argv[1], "fit"))      check_fit();
        else if (!strcmp(argv[1], "reduce"))   check_reduce();
        else if (!strcmp(argv[1], "old"))      check_old();
        else if (!strcmp(argv[1], "fallback")) check_fallback();
        else if (!strcmp(argv[1], "unreadable")) check_unreadable();
        else return 2;
    }
    return 0;
}
