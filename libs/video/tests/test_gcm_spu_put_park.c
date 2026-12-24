/* An SPU fills a command-buffer hole the FIFO walker is parked in
 * (GCM_SPU_PUT_PARK_LAST and GCM_FIFO_BADWORD_REWIND, cellGcmSys.c).
 *
 * inFAMOUS 2 froze on the Android tablet (Pbase, 2026-12-23): Edge geometry's
 * SPU PUT of 0xF0 bytes into a hole whose first word was the walker's park had
 * stored only its first doubleword when the walker read it; the next word was
 * still the memory's old 0 (a NOP), the one after an old float. The walker
 * ended up on a data word, waited 500 ms, resynced and lost the label
 * releases the SPUs wait for.
 *
 *  1. the order hook finds the park under a PUT (old and new JUMP form), only
 *     in IO pages the walker has decoded commands in;
 *  2. a writer stopped between the two halves of the ordered copy (what a
 *     preempted SPU thread is) leaves the park in place: the walker stays
 *     parked, then decodes the whole fill and reaches put;
 *  3. the old shape (first doubleword only, then the rest): the walker misreads
 *     (Pbase); once the fill lands it walks again from the misread word
 *     (rewind) and reaches put with both fences; GCM_FIFO_BADWORD_REWIND=0
 *     stays on the data word;
 *  4. Pfifo's shape: an old 0x47000000 read as a 448-word method sends the
 *     walker 0x704 bytes ahead onto a word that never changes; rewind;
 *  5. threads: a writer filling a parked slot again and again, a reader
 *     polling the park as the walker does: with the ordered copy no torn fill
 *     is ever seen, with one ascending copy (the old PUT) torn fills are
 *     counted (informational: it shows the race is real on this machine).
 *
 * cc -std=gnu17 -O1 -w -I include -I libs/video libs/video/tests/test_gcm_spu_put_park.c
 *   -Wl,-dead_strip -pthread -o /tmp/t && /tmp/t && GCM_SPU_PUT_PARK_LAST=0 /tmp/t
 *   && GCM_FIFO_BADWORD_REWIND=0 /tmp/t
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

#include <pthread.h>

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

static u32 s_pub[16]; static unsigned s_npub; static u32 s_lastref;
static void pass(void)
{
    gcm_rsx_process_fifo_unlocked();
    const u32 v = vm_read32(GCM_CONTROL_GUEST_ADDR + 8);
    if (v != s_lastref && s_npub < 16) s_pub[s_npub++] = v;
    s_lastref = v;
}
static void sleep_ms(int ms) { struct timespec t = { 0, ms * 1000000L }; nanosleep(&t, NULL); }
static unsigned drain_refs(u32* out, unsigned max)
{
    for (int i = 0; i < 200 && !gcm_refq_empty(&s_refq); i++) { pass(); sleep_ms(1); }
    unsigned n = s_npub < max ? s_npub : max;
    memcpy(out, s_pub, n * sizeof(u32));
    s_npub = 0; s_lastref = 0; vm_write32(GCM_CONTROL_GUEST_ADDR + 8, 0);
    return n;
}
static void be32(u8* p, u32 v) { p[0] = (u8)(v >> 24); p[1] = (u8)(v >> 16); p[2] = (u8)(v >> 8); p[3] = (u8)v; }

#define FILL 0xF0u
static u8 s_fill[FILL];   /* the SPU's local-store buffer: the hole's commands, guest byte order */
static void make_fill(u32 put_io)
{
    static const u32 w[] = { 0x00041740u, 0x00001432u, 0x00041680u, 0x015FC6D0u, 0x00041748u, 0x00001416u,
                             0x00040050u, 0x00000002u /* SET_REFERENCE 2 */ };
    memset(s_fill, 0, sizeof s_fill);                       /* NOP padding */
    for (unsigned i = 0; i < sizeof w / 4; i++) be32(s_fill + i * 4, w[i]);
    be32(s_fill + sizeof w, 0x20000000u | put_io);           /* JUMP put */
}

/* ring at R: SET_REFERENCE 1, JUMP B. B: the PPU's head (0x168C, 0x16A0), the
 * hole at B+0x10: park, then what the memory held before (Pbase's words). */
static u32 setup_hole(u32 R, u32 B, u32 put_io)
{
    const u32 r = gcm_io2ea(R), b = gcm_io2ea(B);
    for (u32 i = 0; i < 0x100; i += 4) { vm_write32(r + i, 0); vm_write32(b + i, 0x3F800000u); }
    vm_write32(r + 0, 0x00040050u); vm_write32(r + 4, 1);
    vm_write32(r + 8, 0x20000000u | B);
    vm_write32(b + 0, 0x0004168Cu); vm_write32(b + 4, 0x0F28EE20u);
    vm_write32(b + 8, 0x000416A0u); vm_write32(b + 12, 0x0F28EE24u);
    vm_write32(b + 0x10, 0x20000000u | (B + 0x10));            /* park */
    vm_write32(b + 0x14, 0x00001432u);
    vm_write32(b + 0x18, 0x00000000u);                          /* old: a NOP */
    vm_write32(b + 0x1C, 0x3B69963Eu);                          /* old: a float ("JUMP" to unmapped IO) */
    s_fifo_getoff = R;
    make_fill(put_io);
    vm_write32(GCM_CONTROL_GUEST_ADDR + 0, put_io);
    return b + 0x10;                                            /* the PUT's EA */
}

/* ---- 5: the ordering itself, two threads ---------------------------------- */
#define SLOT_WORDS 60u
static u32 s_slot_ea, s_park_word;
static volatile unsigned s_gen_ack, s_stop;
static int s_ordered;
static unsigned long s_torn, s_seen;
static void* writer_thread(void* arg)
{
    const unsigned gens = (unsigned)(uintptr_t)arg;
    u8 buf[SLOT_WORDS * 4]; u32 off0 = 0;
    u8* dst = vm_ptr8(s_slot_ea);
    for (unsigned g = 1; g <= gens; g++) {
        while (__atomic_load_n(&s_gen_ack, __ATOMIC_ACQUIRE) != g - 1u && !s_stop) {}
        gm_store32(dst, s_park_word);                           /* the PPU re-parks the hole */
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        for (u32 i = 0; i < SLOT_WORDS; i++) be32(buf + i * 4, g);
        if (s_ordered) gm_copy_to_words_last(dst, buf, sizeof buf, &off0, 1);
        else gm_copy_to(dst, buf, sizeof buf);
    }
    return NULL;
}
static void* reader_thread(void* arg)
{
    const unsigned gens = (unsigned)(uintptr_t)arg;
    const u8* p = vm_ptr8(s_slot_ea);
    for (unsigned g = 1; g <= gens; g++) {
        u32 h;
        do h = ps3_bswap32(__atomic_load_n((const u32*)p, __ATOMIC_ACQUIRE));   /* as the walker reads */
        while (h != g && !s_stop);
        s_seen++;
        for (u32 i = 1; i < SLOT_WORDS; i++)
            if (ps3_bswap32(gm_load32(p + i * 4)) != g) { s_torn++; break; }
        __atomic_store_n(&s_gen_ack, g, __ATOMIC_RELEASE);
    }
    return NULL;
}
static unsigned long race(int ordered, unsigned gens)
{
    s_ordered = ordered; s_torn = s_seen = 0; s_gen_ack = 0; s_stop = 0;
    pthread_t w, r;
    pthread_create(&r, NULL, reader_thread, (void*)(uintptr_t)gens);
    pthread_create(&w, NULL, writer_thread, (void*)(uintptr_t)gens);
    pthread_join(w, NULL); pthread_join(r, NULL);
    return s_torn;
}

int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    const char* e = getenv("GCM_SPU_PUT_PARK_LAST");
    const int park_last = !(e && *e == '0');
    const char* er = getenv("GCM_FIFO_BADWORD_REWIND");
    const int rewind = !(er && *er == '0');
    setenv("GCM_FIFO_BADWORD_WAIT_MS", "100", 1);
    const uint32_t vm_size = ppu_hle_inject_base + 0x10000u;
    vm_base = (uint8_t*)calloc(1, vm_size);
    if (!vm_base) { puts("FAIL: guest VM alloc"); return 1; }
    ppu_vm_size = vm_size;
    u32 ctx_out = host_alloc(4, 4);
    cellGcmSetupContext(ctx_out, CMD_SIZE, IO_SIZE, IO_ADDR, host_alloc, host_w32);

    const u32 R = 0x00010000u, B = 0x00200000u, PUT = 0x00010100u;
    u32 refs[8], offs[8];
    int (*hook)(u32, u32, const u8*, u32*, int) = g_spu_put_order_hook;
    check(park_last ? hook == gcm_spu_put_order : hook == NULL,
          park_last ? "order hook installed (default)" : "GCM_SPU_PUT_PARK_LAST=0: no order hook");

    /* 1. Finding the park. */
    {
        u32 pea = setup_hole(R, B, PUT);
        check(gcm_spu_put_order(pea, FILL, s_fill, offs, 8) == 0, "page the walker never read: not looked at");
        pass();
        check(s_fifo_getoff == B + 0x10, "pass 1 stops on the hole's park");
        int n = gcm_spu_put_order(pea, FILL, s_fill, offs, 8);
        if (park_last) check(n == 1 && offs[0] == 0, "park found at the PUT's first word");
        vm_write32(pea, (B + 0x10) | 1u);                         /* new-form park */
        n = gcm_spu_put_order(pea, FILL, s_fill, offs, 8);
        if (park_last) check(n == 1 && offs[0] == 0, "new-form park found too");
        vm_write32(pea, 0x20000000u | (B + 0x14));                /* a JUMP elsewhere: not a park */
        check(gcm_spu_put_order(pea, FILL, s_fill, offs, 8) == 0, "a JUMP to another address is no park");
        vm_write32(pea + 0x40, 0x20000000u | (B + 0x50));         /* park in the middle of the PUT */
        n = gcm_spu_put_order(pea, FILL, s_fill, offs, 8);
        if (park_last) check(n == 1 && offs[0] == 0x40, "park inside the PUT found at its offset");
        check(gcm_spu_put_order(0x00700000u, FILL, s_fill, offs, 8) == 0, "EA outside IO: not looked at");
    }

    /* 2. The fix: a writer stopped between the halves of the ordered copy. */
    if (park_last) {
        u32 pea = setup_hole(R, B, PUT);
        pass();
        check(s_fifo_getoff == B + 0x10, "2: parked on the hole");
        const unsigned waits0 = s_bw_waits;
        int n = gcm_spu_put_order(pea, FILL, s_fill, offs, 8);
        u8* dst = vm_ptr8(pea);
        gm_copy_to_except_words(dst, s_fill, FILL, offs, n);      /* ... preempted here ... */
        pass(); pass();
        check(s_fifo_getoff == B + 0x10 && s_bw_waits == waits0,
              "2: everything but the park stored: still parked, no bad word read");
        gm_store_words_last(dst, s_fill, offs, n);
        gcm_note_spu_put(pea, FILL);
        pass();
        check(s_fifo_getoff == PUT, "2: park replaced last: the whole fill decoded, put reached");
        unsigned k = drain_refs(refs, 8);
        check(k == 2 && refs[0] == 1 && refs[1] == 2, "2: both fences, in order");
        check(s_bw_waits == waits0, "2: no bad-word wait at all");
    }

    /* 3. The old copy shape (Pbase 0x10E610): first doubleword only. */
    {
        u32 pea = setup_hole(R, B, PUT);
        pass();
        u8* dst = vm_ptr8(pea);
        gm_copy_to(dst, s_fill, 8);
        pass();
        check(s_fifo_getoff == B + 0x1C, "3: old copy: 0x18 read as a NOP, waiting on the old float at 0x1C");
        gm_copy_to(dst + 8, s_fill + 8, FILL - 8);
        gcm_note_spu_put(pea, FILL);
        const unsigned rw0 = s_bw_rewound;
        pass();
        if (rewind) {
            check(s_bw_rewound == rw0 + 1, "3: rewound to the misread word");
            if (s_fifo_getoff != PUT) pass();
            check(s_fifo_getoff == PUT, "3: walked again from 0x18, put reached");
            unsigned k = drain_refs(refs, 8);
            check(k == 2 && refs[0] == 1 && refs[1] == 2, "3: the hole's fence was not lost");
        } else {
            pass();
            check(s_fifo_getoff == B + 0x1C, "3: GCM_FIFO_BADWORD_REWIND=0: stays on the data word (old)");
            for (int i = 0; i < 30 && s_fifo_getoff == B + 0x1C; i++) { sleep_ms(10); pass(); }
            drain_refs(refs, 8);
        }
    }

    /* 4. Pfifo 0x536D50: an old 0x47000000 sends the walker 0x704 bytes on. */
    if (rewind) {
        const u32 G = 0x00240000u, r = gcm_io2ea(R), g = gcm_io2ea(G);
        for (u32 i = 0; i < 0x800; i += 4) vm_write32(g + i, 0x3F800000u);
        vm_write32(r + 0, 0x00040050u); vm_write32(r + 4, 1); vm_write32(r + 8, 0x20000000u | G);
        vm_write32(g + 0, 0x20000000u | G);                       /* park at the hole start */
        vm_write32(g + 8, 0x47000000u);                           /* old: "NI method 0, 448 words" */
        vm_write32(g + 0x70C, 0x0A172A80u);                       /* where that lands: never changes */
        s_fifo_getoff = R; make_fill(PUT); vm_write32(GCM_CONTROL_GUEST_ADDR + 0, PUT);
        pass();
        check(s_fifo_getoff == G, "4: parked at the hole start");
        gm_copy_to(vm_ptr8(g), s_fill, 8);
        pass();
        check(s_fifo_getoff == G + 0x70C, "4: misread 0x47000000, waiting 0x704 bytes on");
        gm_copy_to(vm_ptr8(g) + 8, s_fill + 8, FILL - 8);
        gcm_note_spu_put(g, FILL);
        pass();
        if (s_fifo_getoff != PUT) pass();
        check(s_fifo_getoff == PUT, "4: rewound to G+8 and reached put");
        unsigned k = drain_refs(refs, 8);
        check(k == 2 && refs[0] == 1 && refs[1] == 2, "4: both fences");
    }

    /* 5. Two threads. */
    {
        s_slot_ea = gcm_io2ea(0x00280000u); s_park_word = ps3_bswap32(0x20000000u | 0x00280000u);
        const unsigned gens = 200000;
        unsigned long t_new = race(1, gens);
        unsigned long t_old = race(0, gens);
        printf("[info] 5: %u fills each: ordered copy %lu torn, one ascending copy %lu torn\n", gens, t_new, t_old);
        check(t_new == 0, "5: ordered copy: the reader never sees a torn fill");
    }

    printf("[gcm_spu_put_park] %s (%d failed, park-last %s, rewind %s)\n", fails ? "FAIL" : "PASS", fails,
           park_last ? "on" : "off", rewind ? "on" : "off");
    free(vm_base);
    return fails ? 1 : 0;
}
