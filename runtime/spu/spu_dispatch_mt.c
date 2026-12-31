/* Clang-compiled musttail fast path for SPU indirect-branch dispatch.
 *
 * The full resolver (spu_indirect_branch, runtime/spu/spu_channels.c) lives in
 * the MSVC-built ps3recomp_runtime.lib, where __attribute__((musttail)) is
 * unavailable -- its `fn(ctx)` is a plain call, so a guest loop that iterates
 * through an indirect branch (the Bink decoder's per-command dispatch) leaks
 * one ~650-byte resolver frame per iteration and blows the thread stack a few
 * thousand iterations into the first really-decoding movie frame (observed as
 * a silent STATUS_GUARD_PAGE_VIOLATION death).
 *
 * This TU is compiled by clang inside the game build: on a registry hit the
 * dispatch is a GUARANTEED tail call -- zero stack growth. Anything unusual
 * (policy-module service addresses, the taskset PM syscall at LS 0xA70, the
 * image-23 cri hack, lookup miss diagnostics) falls back to the full resolver.
 */
#include "spu_context.h"
#include "spu_slot_verify.h"
#include <stdio.h>
#include <stdlib.h>

typedef void (*spu_dispatch_fn)(spu_context*);
spu_dispatch_fn spu_lookup(uint32_t addr, int image_id);  /* spu_channels.c (exported) */
void spu_indirect_branch(spu_context* ctx);               /* full resolver in the lib */
extern volatile uint32_t g_spu_reg_gen;                   /* spu_channels.c */

void spu_indirect_branch_mt(spu_context* ctx)
{
    uint32_t pc = ctx->pc & SPU_LS_MASK;
#ifndef SPU_LS_NO_DIAG
    /* PS3_SPU_PCWATCH: attribute silent SPU spins (a task that stops logging
     * but never returns). Each SPU job runs on its own host thread, so a
     * thread-local counter + small PC ring is race-free; a trace line prints
     * every ~4M dispatches -- a healthy task finishes long before tripping. */
    { static int s_watch = -1;
      int w = __atomic_load_n(&s_watch, __ATOMIC_RELAXED);
      if (__builtin_expect(w < 0, 0)) {
          w = getenv("PS3_SPU_PCWATCH") ? 1 : 0;
          __atomic_store_n(&s_watch, w, __ATOMIC_RELAXED);
      }
      if (__builtin_expect(w, 0)) {
          static _Thread_local unsigned long long n;
          static _Thread_local uint32_t ring[8];
          ring[n & 7] = pc;
          if ((++n & 0x3FFFFFu) == 0)
              fprintf(stderr, "[spu-pcwatch] image=%d %lluM dispatches; recent pc:"
                      " %05X %05X %05X %05X %05X %05X %05X %05X\n",
                      ctx->image_id, n >> 20, ring[0], ring[1], ring[2], ring[3],
                      ring[4], ring[5], ring[6], ring[7]);
      } }
#endif
    /* Policy modules MUST use this fast path for ordinary branches too: the
     * lib resolver's plain `fn(ctx)` cannot tail under MSVC, so routing every
     * policy-mode branch there stacked one resolver frame per PM loop
     * iteration -- the moment the jobmanager PM got REAL work (intro skip ->
     * loading jobs) it recursed ~28k deep and stack-overflowed the SPURS
     * kernel thread (C00000FD, bt = spu_indirect_branch repeating). Only the
     * kernel-service addresses (exit-to-kernel / select-workload, which the
     * lib intercepts and RETURNS from without dispatching) and the special
     * HLE addresses still take the slow path. */
    int special = (ctx->policy_mode &&
                   (pc == SPURS_PM_EXIT_TO_KERNEL_LS ||
                    pc == SPURS_PM_SELECT_WORKLOAD_LS))
                  || pc == SPURS_TASKSET_PM_SYSCALL_LS
                  || ctx->image_id == SPU_RESOLVER_ONLY_IMAGE_ID;
    if (__builtin_expect(!special, 1)) {
        /* Fast inline direct-mapped cache (shared with spu_indirect_branch):
         * avoids walking resident_code[] and calling out-of-line spu_lookup(). */
        const uint32_t reg_gen = __atomic_load_n(&g_spu_reg_gen, __ATOMIC_RELAXED);
        typeof(&ctx->ib_cache[0]) ce = &ctx->ib_cache[(pc >> 2) & (SPU_IB_CACHE_SIZE - 1)];
        if (__builtin_expect(ce->fn && ce->pc == pc && ce->gen == ctx->ib_gen &&
                             ce->reg_gen == reg_gen && ce->img == ctx->image_id &&
                             ce->ovl == ctx->resident_ovl && ce->task == ctx->resident_task, 1)) {
            const int cs = ce->slot;
            if (__builtin_expect(cs < 0 || !spu_slot_word_stale(ctx, (unsigned)cs, pc), 1)) {
                if (cs >= 0 && ctx->resident_code[cs].reloc) ctx->code_base = ctx->resident_code[cs].lsa;
                ctx->pc = pc;
                __attribute__((musttail)) return ce->fn(ctx);
            }
        }
        /* Resident overlay first (mirrors the full resolver): streamed plugin
         * code owns its LS range; base-image entries at the same address are
         * stale bytes and must lose. */
        spu_dispatch_fn fn = 0;
        int owned = 0, owner_slot = -1, stale_seen = 0;
        for (unsigned slot = 0; slot < SPU_RESIDENT_CODE_SLOTS; ++slot)
            if (ctx->resident_code[slot].image_id &&
                pc - ctx->resident_code[slot].lsa < ctx->resident_code[slot].size) {
                {
                  if (spu_slot_word_stale(ctx, slot, pc)) { owned = -1; stale_seen = 1; continue; } }   /* not this slot's code */
                owner_slot = (int)slot;
                if (!ctx->resident_code[slot].reloc) fn = spu_lookup(pc, ctx->resident_code[slot].image_id);
                else if ((fn = spu_lookup(pc - ctx->resident_code[slot].lsa, ctx->resident_code[slot].image_id)))
                    ctx->code_base = ctx->resident_code[slot].lsa;
                owned = 1; break;
            }
        if (owned <= 0 && ctx->resident_ovl) fn = spu_lookup(pc, ctx->resident_ovl);   /* owned < 0: only stale slots */
        if (!owned && !fn) fn = spu_lookup(pc, ctx->image_id);
        for (unsigned slot = 0; slot < SPU_RESIDENT_CODE_SLOTS && !fn && owned >= 0; ++slot)   /* resident module code outside its image */
            if (ctx->resident_code[slot].image_id && !ctx->resident_code[slot].reloc) fn = spu_lookup(pc, ctx->resident_code[slot].image_id);
        if (fn) {
            if (!stale_seen && ctx->resident_task == 0) {
                ce->pc = pc; ce->gen = ctx->ib_gen; ce->reg_gen = reg_gen;
                ce->img = ctx->image_id; ce->ovl = ctx->resident_ovl; ce->task = 0;
                ce->slot = owner_slot; ce->fn = fn;
            }
            ctx->pc = pc;
            __attribute__((musttail)) return fn(ctx);
        }
    }
    /* slow / special path: full resolver (diagnostics, intercepts, miss log) */
    __attribute__((musttail)) return spu_indirect_branch(ctx);
}
