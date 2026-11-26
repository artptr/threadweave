#pragma once

#include <chrono>

namespace tw {

// Monotonic seconds since an arbitrary epoch.
inline double now_seconds() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

class Stopwatch {
public:
    Stopwatch() : start_(now_seconds()) {}
    void reset() { start_ = now_seconds(); }
    double elapsed_ms() const { return (now_seconds() - start_) * 1000.0; }

private:
    double start_;
};

} // namespace tw
