#include "render/framebuffer.hpp"
#include "render/raster.hpp"
#include "test.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

using namespace tw;

namespace {

constexpr u32 kSize = 64;

ClipVertex at_pixel(double px, double py) {
    ClipVertex v{};
    v.x = float(px / kSize * 2.0 - 1.0);
    v.y = float(1.0 - py / kSize * 2.0);
    v.z = 0.5f;
    v.w = 1.0f;
    return v;
}

// Rasterizes each triangle alone and accumulates how many triangles covered each pixel.
std::vector<int> coverage(const std::vector<std::array<ClipVertex, 3>>& tris) {
    Framebuffer fb(kSize, kSize);
    const Viewport vp = Viewport::make(kSize, kSize);
    std::vector<int> count(kSize * kSize, 0);
    for (const auto& tri : tris) {
        std::fill_n(fb.tile_depth(0), kTilePixels, 0.0f);
        std::fill_n(fb.tile_visibility(0), kTilePixels, kNoTriangle);
        TriSetup out[kMaxClippedTriangles];
        const int n = clip_and_setup(tri.data(), vp, false, 0, out);
        for (int i = 0; i < n; ++i) raster_triangle_in_tile(out[i], 1, 0, 0, fb.tile_depth(0), fb.tile_visibility(0));
        for (u32 y = 0; y < kSize; ++y)
            for (u32 x = 0; x < kSize; ++x) count[y * kSize + x] += fb.visibility_at(x, y) != kNoTriangle;
    }
    return count;
}

} // namespace

TW_TEST(raster_fan_is_watertight_without_overlap) {
    // Irregular convex polygon around an off-grid centre, fanned into triangles.
    const double cx = 31.3, cy = 30.7;
    std::vector<std::pair<double, double>> ring;
    for (int i = 0; i < 17; ++i) {
        const double a = (double(i) + 0.37 * std::sin(i * 1.7)) / 17.0 * 2.0 * 3.14159265358979;
        ring.push_back({cx + 26.0 * std::cos(a), cy + 24.0 * std::sin(a)});
    }
    std::vector<std::array<ClipVertex, 3>> tris;
    for (usize i = 0; i < ring.size(); ++i) {
        const auto& p = ring[i];
        const auto& q = ring[(i + 1) % ring.size()];
        tris.push_back({at_pixel(cx, cy), at_pixel(p.first, p.second), at_pixel(q.first, q.second)});
    }
    const std::vector<int> cov = coverage(tris);

    int max_cov = 0, missing = 0;
    for (u32 y = 0; y < kSize; ++y)
        for (u32 x = 0; x < kSize; ++x) {
            max_cov = std::max(max_cov, cov[y * kSize + x]);
            // Pixel centre strictly inside the polygon (margin > snapping error) must be hit.
            const double sx = x + 0.5, sy = y + 0.5;
            bool inside = true;
            for (usize i = 0; i < ring.size(); ++i) {
                const auto& p = ring[i];
                const auto& q = ring[(i + 1) % ring.size()];
                const double ex = q.first - p.first, ey = q.second - p.second;
                const double cross = ex * (sy - p.second) - ey * (sx - p.first);
                inside &= cross / std::sqrt(ex * ex + ey * ey) > 0.1;
            }
            if (inside && cov[y * kSize + x] != 1) ++missing;
        }
    TW_EXPECT(max_cov == 1);
    TW_EXPECT(missing == 0);
}

TW_TEST(raster_top_left_rule_on_pixel_centres) {
    // Grid of quads whose vertices sit exactly on pixel centres: many samples lie exactly on
    // shared edges and vertices, so only a correct fill rule yields single coverage.
    std::vector<std::array<ClipVertex, 3>> tris;
    for (int gy = 0; gy < 6; ++gy)
        for (int gx = 0; gx < 6; ++gx) {
            const double x0 = 8.5 + gx * 8, y0 = 8.5 + gy * 8, x1 = x0 + 8, y1 = y0 + 8;
            tris.push_back({at_pixel(x0, y0), at_pixel(x1, y0), at_pixel(x1, y1)});
            tris.push_back({at_pixel(x0, y0), at_pixel(x1, y1), at_pixel(x0, y1)});
        }
    const std::vector<int> cov = coverage(tris);
    int wrong = 0;
    for (u32 y = 0; y < kSize; ++y)
        for (u32 x = 0; x < kSize; ++x) {
            // Region [8.5, 56.5): centres x+0.5 in that half-open range -> pixels 8..55.
            const bool in = x >= 8 && x < 56 && y >= 8 && y < 56;
            if (cov[y * kSize + x] != (in ? 1 : 0)) ++wrong;
        }
    TW_EXPECT(wrong == 0);
}

TW_TEST(raster_backface_culling) {
    const Viewport vp = Viewport::make(kSize, kSize);
    TriSetup out[kMaxClippedTriangles];
    // CCW in NDC (y up) is front-facing.
    const ClipVertex ccw[3] = {at_pixel(10, 50), at_pixel(50, 50), at_pixel(30, 10)};
    const ClipVertex cw[3] = {ccw[0], ccw[2], ccw[1]};
    TW_EXPECT(clip_and_setup(ccw, vp, true, 0, out) == 1);
    TW_EXPECT(clip_and_setup(cw, vp, true, 0, out) == 0);
    TW_EXPECT(clip_and_setup(cw, vp, false, 0, out) == 1);
}

TW_TEST(clip_near_plane_and_guard_band) {
    const Viewport vp = Viewport::make(kSize, kSize);
    // One vertex behind the near plane (z > w), one far outside the guard band.
    ClipVertex v[3] = {{-0.5f, -0.5f, 0.5f, 1.0f, {}}, {0.5f, -0.5f, 0.5f, 1.0f, {}}, {0.0f, 0.5f, 2.0f, 1.0f, {}}};
    TriSetup out[kMaxClippedTriangles];
    const int n = clip_and_setup(v, vp, true, 0, out);
    TW_EXPECT(n >= 1);
    v[2] = {0.0f, 5000.0f, 0.5f, 1.0f, {}};
    const int m = clip_and_setup(v, vp, true, 0, out);
    TW_EXPECT(m >= 1);
    for (int i = 0; i < m; ++i) {
        TW_EXPECT(out[i].min_x >= 0 && out[i].max_x < i32(kSize));
        TW_EXPECT(out[i].min_y >= 0 && out[i].max_y < i32(kSize));
    }
}

TW_TEST(tiled_index_is_a_bijection) {
    // Every pixel of the padded area maps to a distinct slot inside the plane; 8x8 blocks are
    // contiguous runs of 64.
    Framebuffer fb(130, 70);
    const usize n = usize(fb.tile_count()) * kTilePixels;
    std::vector<int> seen(n, 0);
    bool in_range = true;
    for (u32 y = 0; y < fb.padded_height(); ++y)
        for (u32 x = 0; x < fb.stride(); ++x) {
            const usize i = fb.tiled_index(x, y);
            if (i >= n) { in_range = false; continue; }
            ++seen[i];
        }
    TW_EXPECT(in_range);
    TW_EXPECT(std::all_of(seen.begin(), seen.end(), [](int c) { return c == 1; }));
    TW_EXPECT(fb.tiled_index(72, 8) + 63 == fb.tiled_index(79, 15));
    TW_EXPECT(fb.tiled_index(64, 0) == kTilePixels);
}
