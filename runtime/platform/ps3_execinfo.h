/* backtrace(3) for the runtime's diagnostic stack dumps. Android's libc has
 * it only from API 33 (the APK targets 31): below that the dumps print an
 * empty stack instead of failing to build. */
#ifndef PS3_EXECINFO_H
#define PS3_EXECINFO_H
#if defined(__ANDROID__) && __ANDROID_API__ < 33
static inline int backtrace(void** buf, int n) { (void)buf; (void)n; return 0; }
static inline void backtrace_symbols_fd(void* const* buf, int n, int fd) { (void)buf; (void)n; (void)fd; }
#elif !defined(_WIN32)
#include <execinfo.h>
#endif
#endif
