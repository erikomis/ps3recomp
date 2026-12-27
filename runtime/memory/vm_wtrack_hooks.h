/*
 * ps3recomp - the two hooks of PS3RECOMP_ENG_WTRACK (libs/video/rsx_wtrack.h)
 *
 * The tracker makes guest pages read-only to see writes. It sets these when
 * it turns on: every other protection change in the arena goes through the
 * first (vm__mprotect_pages in vm.h, the Win32 shim's VirtualAlloc commit /
 * VirtualFree decommit / VirtualProtect), so the two cannot race, and a kernel
 * write into guest memory (read/fread/recv/urandom into a guest buffer) calls
 * the second first through vm_wtrack_pin, since the kernel gets EFAULT instead
 * of a fault the tracker could take.
 *
 * Weak definitions, one in every object that includes this, merged by the
 * linker into one variable. A weak REFERENCE would not do: it does not pull
 * the defining object out of a static library and stays NULL (what made the
 * first inFAMOUS 2 tracker inert on Android); a definition needs nothing
 * pulled, and the tracker's own object (the RSX engine) always is.
 * Kept separate from vm.h because that header's vm_protect collides with
 * Mach's in some translation units.
 */
#ifndef PS3RECOMP_VM_WTRACK_HOOKS_H
#define PS3RECOMP_VM_WTRACK_HOOKS_H

#include <stddef.h>

#if !defined(_WIN32)
#include <sys/mman.h>
#ifdef __cplusplus
extern "C" {
#endif
#ifndef PS3_WTRACK_HOOKS_DEFINED
#define PS3_WTRACK_HOOKS_DEFINED
__attribute__((weak)) int  (*ps3_vm_mprotect_hook)(void* p, size_t n, int prot) = 0;
__attribute__((weak)) void (*ps3_wtrack_pin_hook)(void* p, size_t n) = 0;
#endif
#ifdef __cplusplus
}
#endif
/* Before a kernel write lands in [p, p+n) (a host pointer; one outside the
 * guest arena is ignored by the tracker). */
static inline void vm_wtrack_pin(void* p, size_t n)
{
    void (*h)(void*, size_t) = __atomic_load_n(&ps3_wtrack_pin_hook, __ATOMIC_ACQUIRE);
    if (h && n) h(p, n);
}
/* mprotect, through the tracker when it is on. */
static inline int vm_wtrack_mprotect(void* p, size_t n, int prot)
{
    int (*h)(void*, size_t, int) = __atomic_load_n(&ps3_vm_mprotect_hook, __ATOMIC_ACQUIRE);
    return h ? h(p, n, prot) : mprotect(p, n, prot);
}
#else
static inline void vm_wtrack_pin(void* p, size_t n) { (void)p; (void)n; }
#endif

#endif
