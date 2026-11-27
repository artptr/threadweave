#pragma once

#include "core/types.hpp"
#include "math/vec.hpp"

#include <cmath>

// Construction-time helpers shared by the demo scenes: deterministic random numbers and noise.
namespace tw::demo {

inline float smoothstep(float e0, float e1, float x) {
    const float t = clamp01((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}

// Deterministic, platform-independent random numbers (std distributions differ between
// standard libraries, which would change the scene per platform).
struct Rng {
    u64 state;
    float next() { // [0, 1)
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return float(u32(state >> 40)) * (1.0f / 16777216.0f);
    }
    float range(float a, float b) { return a + (b - a) * next(); }
};

inline float lattice(i32 x, i32 z, u32 seed) { // [-1, 1]
    u32 h = u32(x) * 0x8DA6B343u ^ u32(z) * 0xD8163841u ^ seed * 0xCB1AB31Fu;
    h ^= h >> 13;
    h *= 0x5BD1E995u;
    h ^= h >> 15;
    return float(h & 0xFFFFFFu) * (2.0f / 16777215.0f) - 1.0f;
}

// 2D value noise in [-1, 1].
inline float value_noise(float x, float z, u32 seed) {
    const float fx = std::floor(x), fz = std::floor(z);
    const i32 ix = i32(fx), iz = i32(fz);
    float tx = x - fx, tz = z - fz;
    tx = tx * tx * (3.0f - 2.0f * tx);
    tz = tz * tz * (3.0f - 2.0f * tz);
    const float a = lattice(ix, iz, seed), b = lattice(ix + 1, iz, seed);
    const float c = lattice(ix, iz + 1, seed), d = lattice(ix + 1, iz + 1, seed);
    return (a + (b - a) * tx) + ((c + (d - c) * tx) - (a + (b - a) * tx)) * tz;
}

inline float fbm(float x, float z, int octaves, u32 seed) {
    float sum = 0.0f, amp = 0.5f, norm = 0.0f;
    for (int o = 0; o < octaves; ++o) {
        sum += amp * value_noise(x, z, seed + u32(o));
        norm += amp;
        const float rx = 1.6f * x + 1.2f * z, rz = -1.2f * x + 1.6f * z; // rotate + double
        x = rx;
        z = rz;
        amp *= 0.5f;
    }
    return sum / norm;
}

} // namespace tw::demo
