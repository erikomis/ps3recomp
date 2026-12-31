/*
 * ps3recomp - PPU <-> SPU lock-line coherence
 *
 * An SPU that issues GETLLAR holds a reservation on a 128-byte line and then
 * spins, waiting for someone else to change it. On real hardware a store by
 * ANY other processor to that line kills the reservation and raises
 * SPU_EVENT_LR on the reserving SPU, which is how a parked SPURS idle service
 * learns that the PPU has posted work. Emulated, the two halves live on
 * different host threads with nothing between them, so the SPU half alone gets
 * PUTLLC right (it compares the line before committing) while the PPU half
 * never tells anyone it wrote. The service sleeps through the signal.
 *
 * This is the missing half. Every line an SPU reserves is marked in a bitmap;
 * the PPU store paths (runtime/ppu/ppu_memory.h and runtime/ppu/ppu_loader.cpp)
 * check the bitmap, and on a hit commit the store under the same lock-line lock
 * the SPU's GETLLAR/PUTLLC transaction takes, then notify. That does two things
 * at once: the store can no longer land inside a PUTLLC's compare/commit window
 * (where it would be silently reverted), and the reserving SPU gets its event.
 *
 * The bitmap check is a shift and a load against a global that stays zero until
 * an SPU actually reserves something, so a title that never runs SPU code pays
 * one predictable branch per store.
 */

#ifndef SPU_COHERENCY_H
#define SPU_COHERENCY_H

#include "spu_context.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* SPU external event: lock-line reservation lost. */
#define SPU_EVENT_LR  0x400u

/* The lock-line lock, striped by line. Every lock-line transaction, SPU and
 * PPU alike -- the SPU's GETLLAR snapshot and PUTLLC compare-and-commit, a
 * PPU store or stwcx to a line some SPU has reserved -- holds the stripe of
 * each 128-byte line it reads or writes, so transactions on different lines
 * run in parallel and those on one line serialize exactly as before.
 *
 * spu_lockline_lock/unlock take EVERY stripe: the old global lock, for the
 * rare operation that has to exclude all line traffic (the context registry)
 * and for callers that do not name an address. Several stripes are always
 * taken in ascending order, so no two holders deadlock.
 *
 * An agent moving its reservation from line A to line B holds both stripes:
 * a notifier writing A then never sees the owner half-way through re-pointing
 * it, so a reservation is neither kept past a write nor lost to a spurious
 * one. Reservation fields read under another line's stripe are accessed
 * atomically. */
#define SPU_LL_STRIPES 64
void     spu_lockline_lock(void);
void     spu_lockline_unlock(void);
uint64_t spu_lockline_mask_ea(uint32_t ea);
uint64_t spu_lockline_mask_range(uint32_t ea, uint32_t len);
void     spu_lockline_lock_mask(uint64_t mask);
void     spu_lockline_unlock_mask(uint64_t mask);

/* A lock-free read of `ea`'s line, seqlock style: every stripe holder bumps
 * the stripe's sequence (odd while held). begin waits for an even value and
 * returns it; the read is good if valid() still sees that value. A GETLLAR
 * reads this way, so SPUs polling one line no longer serialize on its lock. */
uint32_t spu_lockline_read_begin(uint32_t ea);
int      spu_lockline_read_valid(uint32_t ea, uint32_t seq);

/* PS3_COH_LOCKFREE (read once; default 0; 1 and 2 only on POSIX ARM64 with
 * clang and on x86-64, always 0 elsewhere): plain stores into a reserved line
 * take no stripe.
 *   0  every writer of a reserved line holds its stripe (the old contract);
 *   1  a PPU plain store (the lifted code's inline stores, vm_write*) stores,
 *      fences and breaks the reservations on the line without the stripe;
 *   2  as 1, and SPU DMA PUTs into reserved lines too.
 * What keeps that safe (spu_coherency.c, "Lock-free plain stores"):
 *  - a PUTLLC commits only the 16-byte parts it changes, each with a 128-bit
 *    compare-and-swap against its snapshot (spu_ll_commit_merge). A plain
 *    store that lands between the PUTLLC's compare and its write is never
 *    overwritten: before anything was written the PUTLLC fails, after that
 *    the bytes the store changed are kept;
 *  - a GETLLAR re-reads the line after publishing its reservation and reads
 *    again if a plain store slipped in (store, fence, look at reservations on
 *    one side; publish, fence, re-read on the other: one of them sees the
 *    other), so the snapshot is one the line really held and a store after
 *    it still breaks the reservation and wakes the SPU;
 *  - PUTLLC, PUTLLUC, PPU stwcx. and the context registry keep their stripes. */
extern int g_spu_coh_lockfree;            /* -1 until read */
int  spu_coh_lockfree_init(void);         /* reads PS3_COH_LOCKFREE once, returns the mode */
static inline int spu_coh_lockfree(void)
{
    const int v = __atomic_load_n(&g_spu_coh_lockfree, __ATOMIC_RELAXED);
    return __builtin_expect(v >= 0, 1) ? v : spu_coh_lockfree_init();
}
/* A PPU store of n bytes (host = the guest address's host pointer) to a line
 * marked reserved: under the stripe and notified (mode 0), or stored, fenced
 * and notified without it. */
void spu_coh_store_reserved(uint8_t* host, uint32_t ea, const void* src, uint32_t n);
/* A PPU store to [ea, ea+n), already made, found its line marked on the
 * re-check after the store: notify (under the stripe in mode 0). */
void spu_coh_stored_reserved(uint32_t ea, uint32_t n);
/* An SPU DMA PUT to [ea, ea+n), already made: notify every reserved line of
 * the span except `self`'s own reservation, without a stripe. Mode 2 only. */
void spu_coh_dma_stored_lockfree(uint32_t ea, uint32_t n, const void* self);
/* The PUTLLC commit for the lock-free modes: write the 16-byte parts of the
 * 128-byte line at `mem` (16-byte aligned) where `src` differs from `snap`,
 * each by one 128-bit compare-and-swap. Returns 0 (nothing written) if the
 * first changed part no longer holds its snapshot, 1 when every changed part
 * is written; a later part that moved keeps the bytes the other store changed.
 * The caller holds the line's stripe and has compared the line to `snap`. */
int  spu_ll_commit_merge(uint8_t* mem, const uint8_t* snap, const uint8_t* src);
/* How often a plain store moved the first changed part (the PUTLLC failed),
 * and how many merge retries a later part took (its bytes were kept). */
extern unsigned long g_spu_ll_commit_moved, g_spu_ll_commit_merged;

/* Mark `ea`'s 128-byte line as SPU-reserved and remember `ctx` as a possible
 * reservation holder. Called from the SPU's GETLLAR with the lock held.
 *
 * Lines are marked and never unmarked. A line the SPURS kernel reserves is
 * reserved again microseconds later, so unmarking would buy nothing; a stale
 * mark costs one locked PPU store to a line the kernel owns anyway. */
void spu_coh_reserve(spu_context* ctx, uint32_t ea);

/* The line the calling PPU thread holds an lwarx reservation on, or ~0u. */
uint32_t spu_coh_ppu_held_line(void);

/* Is `addr`'s line marked? The PPU store fast path -- a range-free O(1) bitmap
 * lookup guarded by a global that is zero until the first GETLLAR. */
int spu_coh_is_reserved(uint32_t addr);

/* Fast inline span check for SPU DMA PUTs: scans 64 lines (8 KB) per 64-bit
 * load instead of calling spu_coh_is_reserved() + acquire fence per 128-byte
 * line. Returns 1 if any 128-byte line in [ea, ea+size) is marked reserved. */
extern int s_coh_armed;
extern unsigned char s_coh_bitmap[];
static inline int spu_coh_span_reserved(uint32_t ea, uint32_t size)
{
    if (!size) return 0;
    if (__builtin_expect(!__atomic_load_n(&s_coh_armed, __ATOMIC_ACQUIRE), 0)) return 0;
    const uint32_t l0 = ea >> 7;
    const uint32_t l1 = (ea + size - 1u) >> 7;
    uint32_t b0 = l0 >> 3;
    const uint32_t b1 = l1 >> 3;
    if (b0 == b1) {
        const unsigned char mask = (unsigned char)(((2u << (l1 - l0)) - 1u) << (l0 & 7u));
        return (__atomic_load_n(&s_coh_bitmap[b0], __ATOMIC_RELAXED) & mask) != 0;
    }
    if (l0 & 7u) {
        const unsigned char mask = (unsigned char)(0xFFu << (l0 & 7u));
        if (__atomic_load_n(&s_coh_bitmap[b0], __ATOMIC_RELAXED) & mask) return 1;
        b0++;
    }
    while (b0 < b1 && (b0 & 7u)) {
        if (__atomic_load_n(&s_coh_bitmap[b0], __ATOMIC_RELAXED)) return 1;
        b0++;
    }
    while (b0 + 8u <= b1) {
        const uint64_t* p = (const uint64_t*)__builtin_assume_aligned(&s_coh_bitmap[b0], 8);
        if (__atomic_load_n(p, __ATOMIC_RELAXED)) return 1;
        b0 += 8u;
    }
    while (b0 < b1) {
        if (__atomic_load_n(&s_coh_bitmap[b0], __ATOMIC_RELAXED)) return 1;
        b0++;
    }
    const unsigned char tmask = (unsigned char)((2u << (l1 & 7u)) - 1u);
    return (__atomic_load_n(&s_coh_bitmap[b1], __ATOMIC_RELAXED) & tmask) != 0;
}

/* A store by the PPU landed on `ea`'s line. Raise SPU_EVENT_LR on every SPU
 * whose live reservation covers it, drop that reservation, and wake the host
 * thread in case it is parked in `rdch SPU_RdEventStat`.
 *
 * Expects the lock-line lock held, so that the store this is reporting and the
 * reservation state it clears are seen by an SPU's PUTLLC as one transaction. */
void spu_coh_notify_write(uint32_t ea);
/* Remove a context from the reserving set. MUST be called before a
 * transient (stack-allocated) spu_context goes out of scope. */
void spu_coh_unregister(spu_context* ctx);
void spu_process_barrier(void);
void spu_coh_forget_range(uintptr_t lo, uintptr_t hi);  /* thread exit */
/* As above, but leaves `self`'s own reservation alone: an SPU's own MFC
 * write does not cost it its reservation on hardware. */
void spu_coh_notify_write_except(uint32_t ea, const void* self);
/* A store by the current PPU thread: like spu_coh_notify_write, but leaves
 * that thread's own lwarx reservation alone. */
void spu_coh_notify_write_from_ppu(uint32_t ea);

/* Line watch: a PPU thread's wait for an SPU to write a piece of main memory.
 *
 * Titles wait for SPU work by polling the memory the SPU updates -- a job
 * list's counters, a done flag -- with sys_timer_usleep(1..10) in between,
 * tens of thousands of wake-ups a second. A port that knows such a loop
 * (which guest call site, which address) turns its sleep into this: the
 * thread sleeps until an SPU PUTLLC or PUTLLUC (or a PPU store to a line an
 * SPU has reserved) touches [ea, ea+len), or until timeout_us. SPU DMA PUTs
 * count once the port chains ps3_linewatch_note into g_spu_put_hook.
 *
 * The watch stays armed between two calls of the same thread with the same
 * range, so a write that lands while the guest is re-checking its condition
 * is not lost: the next call returns at once. Only the first call of a new
 * wait can miss a write (the one between the guest's check and the arming),
 * and that one costs the timeout. Returns 1 = written, 0 = timeout, -1 = no
 * watch available (more threads than slots; sleep as before). */
int ps3_linewatch_wait(uint32_t ea, uint32_t len, uint64_t timeout_us);
/* Wake every watcher without marking anything written (it returns 0). */
void ps3_linewatch_kick(void);
/* [ea, ea+size) was written by a writer the coherency layer does not see. */
void ps3_linewatch_note(uint32_t ea, uint32_t size);

/* PPU lwarx/ldarx reservations: the whole 128-byte granule, cleared by any
 * other agent's store to it (see spu_coherency.c). reserve/holds/drop expect
 * the lock-line lock held; thread_exit takes it. */
void spu_coh_ppu_reserve(uint32_t ea);
int  spu_coh_ppu_holds(uint32_t ea);
void spu_coh_ppu_drop(void);
void spu_coh_ppu_thread_exit(void);

/* Count of LR events delivered. A parked SPURS service that never wakes with
 * this at zero is a coherence miss; nonzero moves the question downstream. */
extern unsigned long g_spu_lr_raise;

#ifdef __cplusplus
}
#endif

#endif /* SPU_COHERENCY_H */
