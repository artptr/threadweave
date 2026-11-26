#pragma once

#include <cstdio>
#include <cstdlib>

namespace tw::detail {
[[noreturn]] inline void assert_fail(const char* expr, const char* file, int line) {
    std::fprintf(stderr, "threadweave assertion failed: %s\n  at %s:%d\n", expr, file, line);
    std::abort();
}
} // namespace tw::detail

// Always-on check for invariants whose violation would corrupt memory.
#define TW_CHECK(cond)                                                                                       \
    do {                                                                                                     \
        if (!(cond)) ::tw::detail::assert_fail(#cond, __FILE__, __LINE__);                                   \
    } while (0)

// Debug-only check; compiled out in optimized builds. Never put side effects in `cond`.
#ifdef NDEBUG
#define TW_ASSERT(cond) ((void)0)
#else
#define TW_ASSERT(cond) TW_CHECK(cond)
#endif
