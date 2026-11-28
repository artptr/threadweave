#pragma once

#include "core/aligned_array.hpp"
#include "core/types.hpp"
#include "render/shading.hpp"

#include <algorithm>
#include <array>

namespace tw {

class JobSystem;

// Bloom (Lighting::bloom) on the full-precision colour planes, after shading:
//
//   prefilter   level 0, half resolution: each texel averages the bright-pass light of its 2x2
//               pixels, weighted by 1 / (1 + luminance) (Karis): a lone sub-pixel glint cannot
//               dominate a texel, so specular sparkle does not flicker in the bloom
//   downsample  level i + 1 is a 2x2 box of level i, down to BloomSettings::levels levels
//   blur        every level: separable 5-tap binomial (1 4 6 4 1) / 16, rows then columns
//   upsample    from the smallest level up, level i += bilinear(level i + 1): level 0 then holds
//               every level's blur, wider and wider, summed
//
// compose_rows (shading.hpp) adds level 0, bilinear and scaled by intensity / levels, to the
// linear colour before the tonemap. Every pass is a parallel_for over the rows of the level it
// writes and reads only planes earlier passes completed, so the result does not depend on the
// thread count. The planes are kept between frames (no allocation once the size is steady).
inline constexpr u32 kMaxBloomLevels = 8;
// Widest level 0 row (Framebuffer is at most 8192 wide): bounds per-job row buffers.
inline constexpr u32 kMaxBloomWidth = 4096;

// One row of a 2x bilinear upsample: level-i texel (or pixel) x lies at x / 2 - 0.25 in the source
// row's texel-centre coordinates, so pair X (outputs 2X and 2X + 1) is 0.25 s[X-1] + 0.75 s[X]
// and 0.75 s[X] + 0.25 s[X+1], neighbours clamped to [0, src_w). Writes d[2(X - x_begin)] and
// d[2(X - x_begin) + 1] for X in [x_begin, x_end), x_end <= src_w. The interior loop has no
// clamps, so it vectorizes.
TW_FORCEINLINE void expand_pairs(const float* TW_RESTRICT s, u32 src_w, u32 x_begin, u32 x_end,
                                 float* TW_RESTRICT d) {
    const u32 lo = std::max(x_begin, 1u), hi = std::max(lo, std::min(x_end, src_w - 1));
    auto edge = [&](u32 x) {
        const u32 o = 2 * (x - x_begin);
        d[o] = 0.25f * s[x ? x - 1 : 0] + 0.75f * s[x];
        d[o + 1] = 0.75f * s[x] + 0.25f * s[std::min(x + 1, src_w - 1)];
    };
    for (u32 x = x_begin; x < std::min(lo, x_end); ++x) edge(x);
    {
        const float* TW_RESTRICT prev = s + lo - 1;
        const float* TW_RESTRICT mid = s + lo;
        const float* TW_RESTRICT next = s + lo + 1;
        float* TW_RESTRICT out = d + 2 * (lo - x_begin);
        const u32 n = hi - lo;
        for (u32 k = 0; k < n; ++k) {
            out[2 * k] = 0.25f * prev[k] + 0.75f * mid[k];
            out[2 * k + 1] = 0.75f * mid[k] + 0.25f * next[k];
        }
    }
    for (u32 x = std::max(hi, x_begin); x < x_end; ++x) edge(x);
}

// One row of the vertical half of the same upsample: out = a + f (b - a), vectorizable.
TW_FORCEINLINE void lerp_rows(const float* TW_RESTRICT a, const float* TW_RESTRICT b, float f, u32 n,
                              float* TW_RESTRICT out) {
    for (u32 x = 0; x < n; ++x) out[x] = a[x] + f * (b[x] - a[x]);
}

class BloomChain {
public:
    // Runs every pass on the planes hdr[0..2] (linear rows of `stride` floats, width x height) and
    // returns the summed level 0, scaled for compose_rows.
    BloomView run(JobSystem& jobs, const BloomSettings& settings, const float* const hdr[3], u32 stride,
                  u32 width, u32 height);

private:
    struct Level {
        u32 width = 0, height = 0, stride = 0;
        AlignedArray<float> c[3]; // the level (r, g, b)
        AlignedArray<float> t[3]; // horizontal blur output
    };
    std::array<Level, kMaxBloomLevels> levels_;
};

} // namespace tw
