/* SPU_CH_GENWAIT (runtime/spu/spu_channels.c, spu_ch_park): a notify that lands
 * between a blocking read's predicate test and its sleep is not lost.
 *
 * The idle-kernel idiom: GETLLAR a line, enable the lock-line-lost event, block
 * in rdch SPU_RdEventStat. A writer stores to the line under its stripe and
 * notifies (spu_coh_notify_write -> spu_ch_wake) at a random moment around the
 * park. The re-poll period is stretched to 300 ms, so a wait that ends through
 * the re-poll with its event already pending (s_chw_late) is a lost notify.
 * Legacy park: some are lost. SPU_CH_GENWAIT: none may be. Whatever the knob,
 * rdch returns the same value. (After inFAMOUS 1's test_spu_ch_wake.c.)
 *
 * spu_channels.c is compiled in (file-static functions and knobs).
 * Build from the fork root:
 *   clang -std=gnu17 -O1 -I include -I runtime/spu -I runtime/platform \
 *     -o /tmp/test_spu_ch_genwait runtime/spu/tests/test_spu_ch_genwait.c \
 *     runtime/spu/spu_drain.c runtime/spu/spu_lockstep.c runtime/spu/spu_coherency.c \
 *     runtime/spu/spu_workload.c runtime/spu/spurs_policy.c runtime/spu/spurs_job.c \
 *     runtime/spu/spu_tsp_weak.c runtime/spu/spu_vm_pagemap.c \
 *     runtime/spu/spurs_policy_blob_weak.c runtime/spu/spu_interp.c \
 *     runtime/platform/win32_compat.c -lpthread -lm
 * Usage: test_spu_ch_genwait [rounds=3000]
 */
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static _Alignas(4096) uint8_t g_guest_mem[1u << 20];
uint8_t* vm_base = g_guest_mem;
uint32_t ppu_vm_size = 0;

#include "../spu_channels.c"


/* What the SPU runtime sources reference from the rest of the toolkit (not reached here). */
uint32_t g_barrier_sync_watch, g_spu_image_src_ea, g_spu_image_ls_start, g_spu_image_span;
uint32_t g_ydkj_real_taskset_ea, g_ydkj_real_taskid, g_ydkj_real_spurs_ea;
void spurs_ef_set_from_spu(uint32_t flag_ea, uint16_t bits) { (void)flag_ea; (void)bits; }
void ydkj_wake_all_event_flags(void) {}
unsigned long long ps3_ms_now(void) { return GetTickCount64(); }
uint64_t spurs_pm_build_context() { return 0; }

#define LINE_A 0x00020000u
#define LSA_A  0x00001000u
static spu_context g_a;
static volatile int g_done; static volatile uint32_t g_value;

static void wrch(spu_context* c, uint32_t ch, uint32_t v) { spu_wrch(c, ch, spu_make_preferred_u32(v)); }
static void arm(void)
{
    spu_context_init(&g_a, 0);
    memset(g_guest_mem + LINE_A, 0, 128);
    wrch(&g_a, MFC_LSA, LSA_A); wrch(&g_a, MFC_EAH, 0); wrch(&g_a, MFC_EAL, LINE_A);
    wrch(&g_a, MFC_Cmd, MFC_GETLLAR_CMD);
    wrch(&g_a, SPU_WrEventAck, 0xFFFFFFFFu);
    wrch(&g_a, SPU_WrEventMask, SPU_EVENT_LR);
    g_done = 0; g_value = 0;
}
static void* waiter(void* arg)
{
    (void)arg;
    u128 v = spu_rdch(&g_a, SPU_RdEventStat);
    g_value = spu_preferred_u32(&v);
    __atomic_store_n(&g_done, 1, __ATOMIC_RELEASE);
    return NULL;
}
static void announced_write(uint8_t v)
{
    const uint64_t m = spu_lockline_mask_ea(LINE_A);
    spu_lockline_lock_mask(m);
    g_guest_mem[LINE_A + 8] = v;
    spu_coh_notify_write(LINE_A);
    spu_lockline_unlock_mask(m);
}
static unsigned long race(int genwait, int rounds, int* bad)
{
    (void)spu_ch_park;                       /* knobs: set directly, not from the environment */
    s_chw_genwait = genwait; s_chw_poll_ms = 300; s_chw_stat = 0; s_chw_late = 0;
    unsigned seed = 12345;
    for (int i = 0; i < rounds; i++) {
        arm();
        pthread_t t; pthread_create(&t, NULL, waiter, NULL);
        while (g_a.status != SPU_STATUS_WAITING_CHANNEL && !g_done) YieldProcessor();
        seed = seed * 1103515245u + 12345u;
        for (unsigned k = (seed >> 16) % 4000; k; k--) YieldProcessor();   /* land around the park */
        announced_write((uint8_t)(i + 1));
        pthread_join(t, NULL);
        if (!(g_value & SPU_EVENT_LR)) (*bad)++;
    }
    return s_chw_late;
}
int main(int argc, char** argv)
{
    const int rounds = argc > 1 ? atoi(argv[1]) : 3000;
    g_spu_force_ch_block = 1;
    int bad = 0;
    const unsigned long legacy = race(0, rounds, &bad);
    const unsigned long gen    = race(1, rounds, &bad);
    printf("lost notifies in %d raced hand-offs: legacy=%lu genwait=%lu; wrong rdch values=%d\n", rounds, legacy, gen, bad);
    const int ok = gen == 0 && bad == 0;
    printf("%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
