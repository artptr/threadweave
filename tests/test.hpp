#pragma once

// Minimal self-registering test harness (no third-party dependency).
//   TW_TEST(name) { TW_EXPECT(cond); TW_EXPECT_NEAR(a, b, eps); }

#include <atomic>
#include <cmath>
#include <cstdio>
#include <vector>

namespace tw::test {

struct Case {
    const char* name;
    void (*fn)();
};

inline std::vector<Case>& registry() {
    static std::vector<Case> r;
    return r;
}

inline std::atomic<int>& failures() {
    static std::atomic<int> f{0};
    return f;
}

struct Registrar {
    Registrar(const char* name, void (*fn)()) { registry().push_back({name, fn}); }
};

inline void fail(const char* file, int line, const char* expr) {
    ++failures();
    std::fprintf(stderr, "  FAILED %s:%d: %s\n", file, line, expr);
}

} // namespace tw::test

#define TW_TEST(name)                                                                                        \
    static void name();                                                                                      \
    static ::tw::test::Registrar name##_registrar(#name, &name);                                             \
    static void name()

#define TW_EXPECT(cond)                                                                                      \
    do {                                                                                                     \
        if (!(cond)) ::tw::test::fail(__FILE__, __LINE__, #cond);                                            \
    } while (0)

#define TW_EXPECT_NEAR(a, b, eps)                                                                            \
    do {                                                                                                     \
        if (!(std::fabs(double(a) - double(b)) <= double(eps)))                                              \
            ::tw::test::fail(__FILE__, __LINE__, #a " ~= " #b);                                              \
    } while (0)
