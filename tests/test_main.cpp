#include "test.hpp"

#include <cstring>

// Usage: tw_tests [substring]  - runs every test whose name contains the substring.
int main(int argc, char** argv) {
    const char* filter = argc > 1 ? argv[1] : nullptr;
    int run = 0;
    for (const auto& c : tw::test::registry()) {
        if (filter && !std::strstr(c.name, filter)) continue;
        const int before = tw::test::failures().load();
        c.fn();
        ++run;
        std::printf("%s %s\n", tw::test::failures() == before ? "[ ok ]" : "[FAIL]", c.name);
    }
    std::printf("%d tests, %d failed checks\n", run, tw::test::failures().load());
    return tw::test::failures() == 0 && run > 0 ? 0 : 1;
}
