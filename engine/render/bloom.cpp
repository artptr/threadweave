#include "render/bloom.hpp"

#include "core/assert.hpp"
#include "jobs/job_system.hpp"

#include <algorithm>
#include <cmath>

namespace tw {

namespace {

// Rows per job: several jobs per thread, so uneven rows still balance.
u32 row_grain(const JobSystem& jobs, u32 rows) {
    const u32 jobs_wanted = jobs.thread_count() * 4;
    return std::max(1u, (rows + jobs_wanted - 1) / jobs_wanted);
}

// Bright-pass weight of linear colour with luminance `lum`: 0 below threshold - knee, a quadratic
// knee up to threshold + knee, then the part above the threshold (per unit of colour).
TW_FORCEINLINE float bright_weight(float lum, float threshold, float knee) {
    float soft = std::clamp(lum - threshold + knee, 0.0f, 2.0f * knee);
    soft = soft * soft / (4.0f * knee + 1e-5f);
    return std::max(soft, lum - threshold) / std::max(lum, 1e-5f);
}

TW_FORCEINLINE float luminance(float r, float g, float b) {
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

// Separable 5-tap binomial blur of one row: out[x] = (in[x-2] + 4 in[x-1] + 6 in[x] + 4 in[x+1]
// + in[x+2]) / 16, indices clamped to the row. The interior loop has no clamps, so it vectorizes.
void blur_row(const float* TW_RESTRICT in, float* TW_RESTRICT out, u32 w) {
    auto at = [&](i32 x) { return in[std::clamp(x, 0, i32(w) - 1)]; };
    auto edge = [&](i32 x) {
        out[x] =
            (at(x - 2) + 4.0f * at(x - 1) + 6.0f * at(x) + 4.0f * at(x + 1) + at(x + 2)) * (1.0f / 16.0f);
    };
    if (w < 5) {
        for (u32 x = 0; x < w; ++x) edge(i32(x));
        return;
    }
    edge(0);
    edge(1);
    for (u32 x = 2; x < w - 2; ++x)
        out[x] =
            (in[x - 2] + 4.0f * in[x - 1] + 6.0f * in[x] + 4.0f * in[x + 1] + in[x + 2]) * (1.0f / 16.0f);
    edge(i32(w) - 2);
    edge(i32(w) - 1);
}

} // namespace

BloomView BloomChain::run(JobSystem& jobs, const BloomSettings& s, const float* const hdr[3], u32 stride,
                          u32 width, u32 height) {
    TW_CHECK(s.levels >= 1 && s.levels <= kMaxBloomLevels);
    // Levels, each half the one before (rounded up), while at least 2 texels on each side.
    u32 n = 0;
    for (u32 w = (width + 1) / 2, h = (height + 1) / 2; n < s.levels && w >= 2 && h >= 2;
         w = (w + 1) / 2, h = (h + 1) / 2, ++n) {
        Level& L = levels_[n];
        L.width = w;
        L.height = h;
        L.stride = (w + 15) & ~15u; // whole cache lines per row
        for (int c = 0; c < 3; ++c) {
            L.c[c].resize(usize(L.stride) * h);
            L.t[c].resize(usize(L.stride) * h);
        }
    }
    if (n == 0) return {};

    // Prefilter: bright pass and Karis-weighted 2x2 average into level 0.
    {
        Level& L = levels_[0];
        const float thr = s.threshold, knee = s.knee;
        TW_CHECK(L.width <= kMaxBloomWidth);
        const u32 last_x = width - 1, last_y = height - 1;
        jobs.parallel_for(L.height, row_grain(jobs, L.height), [&](u32, u32 begin, u32 end) {
            for (u32 y = begin; y < end; ++y) {
                const usize rows[2] = {usize(std::min(2 * y, last_y)) * stride,
                                       usize(std::min(2 * y + 1, last_y)) * stride};
                float* TW_RESTRICT out[3] = {L.c[0].data() + usize(y) * L.stride,
                                             L.c[1].data() + usize(y) * L.stride,
                                             L.c[2].data() + usize(y) * L.stride};
                const float* TW_RESTRICT r0 = hdr[0] + rows[0];
                const float* TW_RESTRICT g0 = hdr[1] + rows[0];
                const float* TW_RESTRICT b0 = hdr[2] + rows[0];
                const float* TW_RESTRICT r1 = hdr[0] + rows[1];
                const float* TW_RESTRICT g1 = hdr[1] + rows[1];
                const float* TW_RESTRICT b1 = hdr[2] + rows[1];
                // Texel x averages pixels (x0, x1) of both rows: whole pairs first (no clamps, so
                // the loop vectorizes), then a last texel over the last column of an odd width.
                auto texel = [&](u32 x, u32 x0, u32 x1) {
                    float sr = 0.0f, sg = 0.0f, sb = 0.0f, sw = 0.0f;
                    auto add = [&](float r, float g, float b) {
                        const float lum = luminance(r, g, b);
                        const float bw = bright_weight(lum, thr, knee);
                        const float w = 1.0f / (1.0f + lum * bw); // Karis: by bright luminance
                        sr += r * bw * w;
                        sg += g * bw * w;
                        sb += b * bw * w;
                        sw += w;
                    };
                    add(r0[x0], g0[x0], b0[x0]);
                    add(r0[x1], g0[x1], b0[x1]);
                    add(r1[x0], g1[x0], b1[x0]);
                    add(r1[x1], g1[x1], b1[x1]);
                    const float inv = 1.0f / sw;
                    out[0][x] = sr * inv;
                    out[1][x] = sg * inv;
                    out[2][x] = sb * inv;
                };
                const u32 pairs = width / 2;
                for (u32 x = 0; x < pairs; ++x) texel(x, 2 * x, 2 * x + 1);
                if (pairs < L.width) texel(pairs, last_x, last_x);
            }
        });
    }

    // Downsample: 2x2 boxes, edge texels clamped.
    for (u32 i = 1; i < n; ++i) {
        const Level& P = levels_[i - 1];
        Level& L = levels_[i];
        jobs.parallel_for(L.height, row_grain(jobs, L.height), [&](u32, u32 begin, u32 end) {
            for (u32 y = begin; y < end; ++y) {
                const usize r0 = usize(std::min(2 * y, P.height - 1)) * P.stride;
                const usize r1 = usize(std::min(2 * y + 1, P.height - 1)) * P.stride;
                for (int c = 0; c < 3; ++c) {
                    const float* TW_RESTRICT a = P.c[c].data() + r0;
                    const float* TW_RESTRICT b = P.c[c].data() + r1;
                    float* TW_RESTRICT out = L.c[c].data() + usize(y) * L.stride;
                    const u32 pairs = P.width / 2; // texels with both columns inside level i - 1
                    for (u32 x = 0; x < pairs; ++x)
                        out[x] = 0.25f * (a[2 * x] + a[2 * x + 1] + b[2 * x] + b[2 * x + 1]);
                    if (pairs < L.width) // odd width: the last column pairs with itself
                        out[pairs] = 0.5f * (a[2 * pairs] + b[2 * pairs]);
                }
            }
        });
    }

    // Blur every level: rows into t, then columns back into c.
    for (u32 i = 0; i < n; ++i) {
        Level& L = levels_[i];
        jobs.parallel_for(L.height, row_grain(jobs, L.height), [&](u32, u32 begin, u32 end) {
            for (u32 y = begin; y < end; ++y)
                for (int c = 0; c < 3; ++c)
                    blur_row(L.c[c].data() + usize(y) * L.stride, L.t[c].data() + usize(y) * L.stride,
                             L.width);
        });
        jobs.parallel_for(L.height, row_grain(jobs, L.height), [&](u32, u32 begin, u32 end) {
            const i32 last = i32(L.height) - 1;
            for (u32 y = begin; y < end; ++y) {
                usize rows[5];
                for (int k = 0; k < 5; ++k) rows[k] = usize(std::clamp(i32(y) + k - 2, 0, last)) * L.stride;
                for (int c = 0; c < 3; ++c) {
                    const float* TW_RESTRICT t = L.t[c].data();
                    float* TW_RESTRICT out = L.c[c].data() + usize(y) * L.stride;
                    const float* TW_RESTRICT r0 = t + rows[0];
                    const float* TW_RESTRICT r1 = t + rows[1];
                    const float* TW_RESTRICT r2 = t + rows[2];
                    const float* TW_RESTRICT r3 = t + rows[3];
                    const float* TW_RESTRICT r4 = t + rows[4];
                    for (u32 x = 0; x < L.width; ++x)
                        out[x] =
                            (r0[x] + 4.0f * r1[x] + 6.0f * r2[x] + 4.0f * r3[x] + r4[x]) * (1.0f / 16.0f);
                }
            }
        });
    }

    // Upsample and accumulate, smallest level first: level i += bilinear(level i + 1). Texel x of
    // level i lies at x / 2 - 0.25 in level i + 1's texel-centre coordinates.
    for (u32 i = n - 1; i-- > 0;) {
        const Level& S = levels_[i + 1];
        Level& L = levels_[i];
        jobs.parallel_for(L.height, row_grain(jobs, L.height), [&](u32, u32 begin, u32 end) {
            const i32 last_y = i32(S.height) - 1;
            float v[kMaxBloomWidth / 2 + 1]; // the source row, interpolated vertically
            float e[kMaxBloomWidth + 2];     // ... and horizontally (whole pairs)
            for (u32 y = begin; y < end; ++y) {
                const float sy = 0.5f * float(y) - 0.25f;
                const float fly = std::floor(sy), fy = sy - fly;
                const usize s0 = usize(std::clamp(i32(fly), 0, last_y)) * S.stride;
                const usize s1 = usize(std::clamp(i32(fly) + 1, 0, last_y)) * S.stride;
                for (int c = 0; c < 3; ++c) {
                    lerp_rows(S.c[c].data() + s0, S.c[c].data() + s1, fy, S.width, v);
                    expand_pairs(v, S.width, 0, (L.width + 1) / 2, e);
                    float* TW_RESTRICT out = L.c[c].data() + usize(y) * L.stride;
                    for (u32 x = 0; x < L.width; ++x) out[x] += e[x];
                }
            }
        });
    }

    const Level& L = levels_[0];
    return {
        {L.c[0].data(), L.c[1].data(), L.c[2].data()}, L.stride, L.width, L.height, s.intensity / float(n)};
}

} // namespace tw
