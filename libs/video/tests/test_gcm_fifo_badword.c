/* The FIFO walker meets a block its writer has not finished
 * (GCM_FIFO_BADWORD_WAIT_MS, cellGcmSys.c gcm_fifo_bad_wait).
 *
 * The inFAMOUS 2 walking freeze (Android, 2026-12-23): the walker stopped on a
 * self-JUMP park at the end of a main-memory block, then found the park
 * overwritten with the next commands while the words after them still held
 * the memory's old contents (floats). It decoded those, ran on through
 * garbage and the FIFO never recovered.
 *
 *   ring:  SET_REFERENCE 1, JUMP B
 *   B:     0x1740 = 0x1432, park (JUMP B+8)
 *   pass 1 parks at B+8. The writer then stores only the first two new words
 *   over the park; B+16.. still hold 0xBC85079C 0xBC5AA054 (negative floats).
 *   pass 2 must stop at B+16 without consuming it (wait on, the default);
 *   the writer finishes (SET_REFERENCE 2, JUMP put); pass 3 reaches put with
 *   both fences queued.
 * Second case: the words stay bad; after the wait runs out the walker resyncs
 *   to put instead of decoding them.
 * With GCM_FIFO_BADWORD_WAIT_MS=0 (old behaviour) pass 2 runs past B+16.
 *
 * cc -std=gnu17 -I include -I libs/video libs/video/tests/test_gcm_fifo_badword.c
 *   -Wl,-dead_strip -pthread -o /tmp/t && /tmp/t && GCM_FIFO_BADWORD_WAIT_MS=0 /tmp/t
 */
#include "../cellGcmSys.c"
#include <stdio.h>
#include <stdlib.h>
uint8_t* vm_base;
uint32_t ppu_vm_size;
int g_resv_store_active;
uint32_t g_ww_lo, g_ww_hi;
void ppu_resv_break_store(uint64_t ea) { (void)ea; }
void ps3_ww_report_inline(uint32_t a, uint64_t v, int w) { (void)a; (void)v; (void)w; }
int spu_coh_is_reserved(uint32_t a) { (void)a; return 0; }
void spu_coh_notify_write(uint32_t a) { (void)a; }
void spu_lockline_lock(void) {}
void spu_lockline_unlock(void) {}
ps3_guest_caller_fn g_ps3_guest_caller;
/* The rest of the walker's world: no graphics backend, no lifted program. */
PPU_THREAD_LOCAL ppu_context* g_active_ctx;
u32 g_rsx_last_reference;
void (*g_spu_put_hook)(uint32_t ea, uint32_t size);
int (*g_spu_put_order_hook)(uint32_t ea, uint32_t size, const uint8_t* src, uint32_t* offs, int max);
void rsx_raise_user_cmd(uint32_t arg) { (void)arg; }
void ppu_dump_bctrl_ring(uint32_t n, const char* why) { (void)n; (void)why; }
void ppu_dump_guest_stack(ppu_context* c, const char* why) { (void)c; (void)why; }
void rsx_state_init(rsx_state* state) { (void)state; }
int  rsx_process_method(rsx_state* state, u32 method, u32 data) { (void)state; if (method == 0x50) g_rsx_last_reference = data; return 0; }
int  rsx_draw_engine_enabled(void) { return 0; }
void rsx_draw_engine_method(u32 method, u32 arg) { (void)method; (void)arg; }
void rsx_draw_engine_note_flip(u32 buffer_id) { (void)buffer_id; }
void rsx_draw_engine_guest_read(u32 l, u32 o, u32 p, u32 w, u32 h) { (void)l; (void)o; (void)p; (void)w; (void)h; }
void rsx_draw_engine_guest_wrote(u32 l, u32 o, u32 p, u32 w, u32 h) { (void)l; (void)o; (void)p; (void)w; (void)h; }
int  rsx_live_draw_enabled(void) { return 0; }
void rsx_live_draw_method(u32 method, u32 arg) { (void)method; (void)arg; }
int  rsx_live_draw_blit(u32 a, u32 b, u32 c, u32 d, u32 e, u32 f, u32 w, u32 h)
{ (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)w; (void)h; return 0; }
void rsx_live_draw_note_resolve(u32 a, u32 b, u32 c, u32 d) { (void)a; (void)b; (void)c; (void)d; }
int  rsx_live_draw_resolve_blit(u32 a, u32 b, u32 c, u32 d, u32 e, u32 f, u32 g, u32 h,
                                u32 i, u32 j, u32 k, u32 l)
{ (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)h; (void)i; (void)j; (void)k; (void)l; return 0; }


void rsx_draw_engine_methods_be(u32 method, const u8* be, u32 count) { (void)method; (void)be; (void)count; }
int  rsx_draw_engine_write_back_to(int l, u32 o, u32 p, int dl, u32 d) { (void)l; (void)o; (void)p; (void)dl; (void)d; return 0; }
rsx_backend* rsx_get_backend(void) { return 0; }

#define IO_ADDR   0x00100000u
#define IO_SIZE   0x00400000u
#define CMD_SIZE  0x00080000u

static uint32_t g_heap = 0x00800000u;
static u32 host_alloc(u32 size, u32 align)
{
    if (!align) align = 4;
    g_heap = (g_heap + align - 1u) & ~(align - 1u);
    u32 r = g_heap; g_heap += size; return r;
}
static void host_w32(u32 ea, u32 v) { vm_write32(ea, v); }

static int fails;
static void check(int ok, const char* what) { printf("[%s] %s\n", ok ? "PASS" : "FAIL", what); fails += !ok; }

/* The fences the walker published (ctrl->ref), in order. One is published
 * per pass, so every pass notes a change, and drain_refs passes on until the
 * queue is empty. */
static u32 s_pub[16]; static unsigned s_npub; static u32 s_lastref;
static void pass(void)
{
    gcm_rsx_process_fifo_unlocked();
    const u32 v = vm_read32(GCM_CONTROL_GUEST_ADDR + 8);
    if (v != s_lastref && s_npub < 16) s_pub[s_npub++] = v;
    s_lastref = v;
}
static unsigned drain_refs(u32* out, unsigned max)
{
    for (int i = 0; i < 200 && !gcm_refq_empty(&s_refq); i++) {
        pass(); struct timespec t = { 0, 1000000L }; nanosleep(&t, NULL);
    }
    unsigned n = s_npub < max ? s_npub : max;
    memcpy(out, s_pub, n * sizeof(u32));
    s_npub = 0; s_lastref = 0; vm_write32(GCM_CONTROL_GUEST_ADDR + 8, 0);
    return n;
}
static void sleep_ms(int ms) { struct timespec t = { 0, ms * 1000000L }; nanosleep(&t, NULL); }

/* ring at IO R, block at IO B; returns put */
static u32 setup(u32 R, u32 B, u32 put_io)
{
    const u32 r = gcm_io2ea(R), b = gcm_io2ea(B);
    for (u32 i = 0; i < 0x100; i += 4) { vm_write32(r + i, 0); vm_write32(b + i, 0); }
    vm_write32(r + 0, 0x00040050u); vm_write32(r + 4, 1);          /* SET_REFERENCE 1 */
    vm_write32(r + 8, 0x20000000u | B);                              /* JUMP B */
    vm_write32(b + 0, 0x00041740u); vm_write32(b + 4, 0x1432);      /* vertex format */
    vm_write32(b + 8, 0x20000000u | (B + 8));                        /* park */
    vm_write32(b + 16, 0xBC85079Cu); vm_write32(b + 20, 0xBC5AA054u); /* old contents */
    vm_write32(b + 24, 0x3C13BADFu); vm_write32(b + 28, 0xBCC4DF10u);
    s_fifo_getoff = R;
    vm_write32(GCM_CONTROL_GUEST_ADDR + 0, put_io);
    return put_io;
}

int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    const char* e = getenv("GCM_FIFO_BADWORD_WAIT_MS");
    const int wait_on = !(e && atoi(e) == 0);
    if (!e) setenv("GCM_FIFO_BADWORD_WAIT_MS", "100", 1);
    const uint32_t vm_size = ppu_hle_inject_base + 0x10000u;
    vm_base = (uint8_t*)calloc(1, vm_size);
    if (!vm_base) { puts("FAIL: guest VM alloc"); return 1; }
    ppu_vm_size = vm_size;
    u32 ctx_out = host_alloc(4, 4);
    cellGcmSetupContext(ctx_out, CMD_SIZE, IO_SIZE, IO_ADDR, host_alloc, host_w32);

    const u32 R = 0x00010000u, B = 0x00200000u, PUT = 0x00010100u;
    u32 refs[8];

    /* Case 1: the writer finishes while the walker waits. */
    setup(R, B, PUT);
    pass();
    check(s_fifo_getoff == B + 8, "pass 1 stops on the park");
    const u32 b = gcm_io2ea(B);
    vm_write32(b + 8, 0x00041744u); vm_write32(b + 12, 0x2222);        /* first new words only */
    pass();
    if (wait_on) {
        check(s_fifo_getoff == B + 16, "pass 2 stops on the old word after them, not consumed");
        pass();
        check(s_fifo_getoff == B + 16, "a pass before the writer finishes stays there");
        vm_write32(b + 20, 2);                                          /* data first ... */
        vm_write32(b + 24, 0x20000000u | PUT);
        vm_write32(b + 16, 0x00040050u);                                /* ... header last */
        pass();
        check(s_fifo_getoff == PUT, "pass 3 decodes the finished block and reaches put");
        const unsigned n = drain_refs(refs, 8);
        check(n == 2 && refs[0] == 1 && refs[1] == 2, "both fences queued, in order");

        /* Case 2: the words never get fixed: resync to put after the wait. */
        setup(R, B, PUT);
        pass();
        vm_write32(b + 8, 0x00041744u); vm_write32(b + 12, 0x2222);
        pass();
        check(s_fifo_getoff == B + 16, "case 2: waiting on the bad word");
        for (int i = 0; i < 30 && s_fifo_getoff == B + 16; i++) { sleep_ms(10); pass(); }
        check(s_fifo_getoff == PUT, "case 2: the wait ran out, resynced to put (not decoded)");
        drain_refs(refs, 8);

        /* Case 3: an unmapped CALL that its writer corrects. */
        setup(R, B, PUT);
        pass();
        vm_write32(b + 8, 0x00041744u); vm_write32(b + 12, 0x2222);
        vm_write32(b + 16, 0xBC24F1CAu);                                /* "CALL" to unmapped IO */
        pass();
        check(s_fifo_getoff == B + 16, "case 3: unmapped CALL waited on, not resynced");
        vm_write32(b + 20, 2); vm_write32(b + 24, 0x20000000u | PUT); vm_write32(b + 16, 0x00040050u);
        pass();
        check(s_fifo_getoff == PUT, "case 3: corrected word decoded, put reached");
        const unsigned n3 = drain_refs(refs, 8);
        check(n3 == 2 && refs[0] == 1 && refs[1] == 2, "case 3: the block's fence was not lost");
    } else {
        check(s_fifo_getoff != B + 16, "old behaviour: pass 2 does not stop on the old word");
    }
    printf("[gcm_fifo_badword] %s (%d failed, wait %s)\n", fails ? "FAIL" : "PASS", fails, wait_on ? "on" : "off");
    free(vm_base);
    return fails ? 1 : 0;
}
