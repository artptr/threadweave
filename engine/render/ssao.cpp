#include "render/ssao.hpp"

#include "render/framebuffer.hpp"

#include <cmath>

namespace tw {

namespace {

constexpr int kAoPatterns = 16; // 4x4 texels
constexpr double kTwoPi = 6.283185307179586;
// Spiral turns over the kAoSamples taps; coprime with it so no two taps share an angle.
constexpr int kAoTurns = 5;
// Below this disc radius (pixels) the samples cannot resolve occluders: AO fades out between
// kAoMinRadiusPx and twice that, and is skipped entirely below it (most of a distant landscape).
constexpr float kAoMinRadiusPx = 2.0f;

// Sample offsets per pattern texel, as fractions of the disc radius: a spiral from the centre
// outwards (denser near the centre, where contact occlusion is), rotated by the pattern's angle and
// shifted radially by its own offset. Built once; a pure function of the constants above.
struct AoKernel {
    float dx[kAoPatterns][kAoSamples];
    float dy[kAoPatterns][kAoSamples];
};

const AoKernel& ao_kernel() {
    static const AoKernel kernel = [] {
        // Bayer order: texels next to each other get rotations far apart.
        constexpr int kBayer[kAoPatterns] = {0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5};
        AoKernel k{};
        for (int p = 0; p < kAoPatterns; ++p) {
            const double spin = kTwoPi * kBayer[p] / kAoPatterns;
            const double shift = (kBayer[(p * 7 + 3) % kAoPatterns] + 0.5) / kAoPatterns;
            for (int i = 0; i < kAoSamples; ++i) {
                const double a = (i + shift) / kAoSamples;
                const double ang = a * kAoTurns * kTwoPi + spin;
                k.dx[p][i] = float(a * std::cos(ang));
                k.dy[p][i] = float(a * std::sin(ang));
            }
        }
        return k;
    }();
    return kernel;
}

TW_FORCEINLINE float smoothstep(float e0, float e1, float x) {
    const float t = clamp01((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}

} // namespace

void ssao_tile(const AoFrame& f, const TriSetup* const* chunk_setups, u32 tile) {
    const AoKernel& kernel = ao_kernel();
    const AoSettings& s = f.settings;
    const u32 hx0 = tile % f.tiles_x * kAoTileSize, hy0 = tile / f.tiles_x * kAoTileSize;
    const u32 hx1 = std::min(hx0 + kAoTileSize, f.half_width),
              hy1 = std::min(hy0 + kAoTileSize, f.half_height);

    // View space: x along cam_right, y along cam_up, z = distance along cam_forward. Pixel centre
    // (sx, sy) at depth z lies at ((sx * ax + bx) z, (sy * ay + by) z, z).
    const float t = f.tan_half_fovy;
    const float ax = 2.0f * t * f.aspect / float(f.width), bx = -t * f.aspect;
    const float ay = -2.0f * t / float(f.height), by = t;
    const float px_per_unit = float(f.height) / (2.0f * t); // pixels per world unit at depth 1
    const float max_px = s.max_screen_radius * float(f.height);
    const float near = f.near_z;
    const i32 last_x = i32(f.width) - 1, last_y = i32(f.height) - 1;
    const float scale = s.intensity / float(kAoSamples);

    for (u32 hy = hy0; hy < hy1; ++hy) {
        float* TW_RESTRICT raw = f.raw + usize(hy) * f.stride;
        float* TW_RESTRICT vd = f.view_depth + usize(hy) * f.stride;
        const u32 y = hy * 2;
        const u32 row = tiled_row(y, f.tiles_x);
        for (u32 hx = hx0; hx < hx1; ++hx) {
            const u32 x = hx * 2;
            const u32 idx = tiled_col(x) + row;
            const u32 id = f.visibility[idx];
            if (id == kNoTriangle) {
                raw[hx] = 1.0f;
                vd[hx] = kAoSky;
                continue;
            }
            const float z = near / f.depth[idx];
            vd[hx] = z;
            const float r_px = std::min(s.radius * px_per_unit / z, max_px);
            if (r_px < kAoMinRadiusPx) {
                raw[hx] = 1.0f;
                continue;
            }

            // Interpolated normal from the triangle's attribute planes (direction only, so the 1/w
            // factor cancels), into view space.
            const TriSetup& tri = chunk_setups[id >> kTriIdLocalBits][id & ((1u << kTriIdLocalBits) - 1)];
            const float fx = float(x) + 0.5f, fy = float(y) + 0.5f;
            const float ox = fx - tri.ox, oy = fy - tri.oy;
            auto plane = [&](const float p[3]) { return p[0] + p[1] * ox + p[2] * oy; };
            const Vec3 nw = normalize(Vec3{plane(tri.attr[0]), plane(tri.attr[1]), plane(tri.attr[2])});
            const float nx = dot(nw, f.cam_right), ny = dot(nw, f.cam_up), nz = dot(nw, f.cam_forward);
            const float cx = (fx * ax + bx) * z, cy = (fy * ay + by) * z;

            // Occluders count only within the radius the disc actually covers (smaller than the
            // world radius where the screen cap applies).
            const float r = r_px * z / px_per_unit;
            const float inv_r2 = 1.0f / (r * r);
            const float eps = 1e-4f * r * r;

            // Three fixed-trip stages: sample pixels, depth gathers, occlusion terms.
            const u32 pattern = (hy & 3u) * 4u + (hx & 3u);
            const float* TW_RESTRICT kdx = kernel.dx[pattern];
            const float* TW_RESTRICT kdy = kernel.dy[pattern];
            i32 sx[kAoSamples], sy[kAoSamples];
            float inside[kAoSamples], sd[kAoSamples];
            for (int i = 0; i < kAoSamples; ++i) {
                const i32 ix = i32(std::floor(fx + kdx[i] * r_px));
                const i32 iy = i32(std::floor(fy + kdy[i] * r_px));
                inside[i] = (ix >= 0 && ix <= last_x && iy >= 0 && iy <= last_y) ? 1.0f : 0.0f;
                sx[i] = std::clamp(ix, 0, last_x);
                sy[i] = std::clamp(iy, 0, last_y);
            }
            for (int i = 0; i < kAoSamples; ++i)
                sd[i] = f.depth[tiled_col(u32(sx[i])) + tiled_row(u32(sy[i]), f.tiles_x)];
            float sum = 0.0f;
            for (int i = 0; i < kAoSamples; ++i) {
                // Background (depth 0) lands ~1e6 near-planes away: far outside the radius.
                const float qz = near / std::max(sd[i], 1e-6f);
                const float vx = (float(sx[i]) + 0.5f) * ax * qz + bx * qz - cx;
                const float vy = (float(sy[i]) + 0.5f) * ay * qz + by * qz - cy;
                const float vz = qz - z;
                const float vv = vx * vx + vy * vy + vz * vz;
                const float vn = vx * nx + vy * ny + vz * nz;
                const float c = max0(vn / std::sqrt(vv + eps) - s.bias) * max0(1.0f - vv * inv_r2);
                sum += c * inside[i];
            }
            const float ao = clamp01(1.0f - sum * scale);
            raw[hx] = 1.0f + (ao - 1.0f) * smoothstep(kAoMinRadiusPx, 2.0f * kAoMinRadiusPx, r_px);
        }
    }
}

void ssao_blur_tile(const AoFrame& f, u32 tile) {
    const u32 hx0 = tile % f.tiles_x * kAoTileSize, hy0 = tile / f.tiles_x * kAoTileSize;
    const u32 hx1 = std::min(hx0 + kAoTileSize, f.half_width),
              hy1 = std::min(hy0 + kAoTileSize, f.half_height);
    const i32 last_x = i32(f.half_width) - 1, last_y = i32(f.half_height) - 1;
    // 5 taps per axis, the outer two at half weight: every residue mod 4 gets total weight 1.
    constexpr float kTap[5] = {0.5f, 1.0f, 1.0f, 1.0f, 0.5f};

    for (u32 hy = hy0; hy < hy1; ++hy) {
        const float* TW_RESTRICT vd_row = f.view_depth + usize(hy) * f.stride;
        float* TW_RESTRICT out = f.ao + usize(hy) * f.stride;
        usize rows[5];
        for (int j = 0; j < 5; ++j) rows[j] = usize(std::clamp(i32(hy) + j - 2, 0, last_y)) * f.stride;
        for (u32 hx = hx0; hx < hx1; ++hx) {
            const float z = vd_row[hx];
            if (z == kAoSky) {
                out[hx] = 1.0f;
                continue;
            }
            const float inv_tol = 1.0f / (kAoDepthTolerance * z);
            u32 cols[5];
            for (int k = 0; k < 5; ++k) cols[k] = u32(std::clamp(i32(hx) + k - 2, 0, last_x));
            float sum = 0.0f, wsum = 0.0f;
            for (int j = 0; j < 5; ++j)
                for (int k = 0; k < 5; ++k) {
                    const usize o = rows[j] + cols[k];
                    const float w = kTap[j] * kTap[k] * max0(1.0f - std::fabs(f.view_depth[o] - z) * inv_tol);
                    sum += w * f.raw[o];
                    wsum += w;
                }
            out[hx] = sum / wsum; // the centre tap alone has weight 1
        }
    }
}

} // namespace tw
