#include "render/shafts.hpp"

#include "render/framebuffer.hpp"

#include <cmath>

namespace tw {

namespace {

// Bayer order over the 4x4 texel pattern: neighbouring texels get step offsets far apart.
constexpr int kBayer[16] = {0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5};

} // namespace

void shafts_tile(const ShaftFrame& f, u32 tile) {
    const ShadowFrame& s = *f.shadow;
    const ShaftSettings& ss = f.settings;
    const u32 hx0 = tile % f.tiles_x * kAoTileSize, hy0 = tile / f.tiles_x * kAoTileSize;
    const u32 hx1 = std::min(hx0 + kAoTileSize, f.half_width),
              hy1 = std::min(hy0 + kAoTileSize, f.half_height);

    // View rays as in ssao_tile: pixel centre (sx, sy) looks along
    // cam_forward + cam_right (sx ax + bx) + cam_up (sy ay + by), unit length along the view axis.
    const float t = f.tan_half_fovy;
    const float ax = 2.0f * t * f.aspect / float(f.width), bx = -t * f.aspect;
    const float ay = -2.0f * t / float(f.height), by = t;
    const u32 steps = std::max(ss.steps, 1u);
    const float g = ss.anisotropy, g2 = g * g;
    const Vec3 lcam{dot(f.camera_pos, s.right), dot(f.camera_pos, s.up), dot(f.camera_pos, s.fwd)};
    const float half = 0.5f * float(s.resolution);
    const i32 last = i32(s.resolution) - 1;
    const u32 map_tiles_x = s.resolution / kTileSize;

    for (u32 hy = hy0; hy < hy1; ++hy) {
        float* TW_RESTRICT r_out = f.raw[0] + usize(hy) * f.stride;
        float* TW_RESTRICT g_out = f.raw[1] + usize(hy) * f.stride;
        float* TW_RESTRICT b_out = f.raw[2] + usize(hy) * f.stride;
        float* TW_RESTRICT vd = f.view_depth + usize(hy) * f.stride;
        const u32 y = hy * 2;
        const u32 row = tiled_row(y, f.tiles_x);
        for (u32 hx = hx0; hx < hx1; ++hx) {
            const u32 x = hx * 2;
            const float d = f.depth[tiled_col(x) + row];
            const float z = d > 0.0f ? f.near_z / d : kAoSky;
            vd[hx] = z;

            const Vec3 ray = f.cam_forward + f.cam_right * ((float(x) + 0.5f) * ax + bx) +
                             f.cam_up * ((float(y) + 0.5f) * ay + by);
            const float ray_len = length(ray);
            const Vec3 dir = ray * (1.0f / ray_len);
            const float len = d > 0.0f ? std::min(z * ray_len, ss.max_distance) : ss.max_distance;
            const float dt = len / float(steps);
            const float offset = (float(kBayer[(hy & 3u) * 4u + (hx & 3u)]) + 0.5f) * (1.0f / 16.0f);
            const float t0 = offset * dt;
            const float cos_t = dot(dir, f.key_dir);
            const float denom = 1.0f + g2 - 2.0f * g * cos_t;
            const float phase = (1.0f - g2) / (denom * std::sqrt(denom)); // 1 for g = 0
            const Vec3 ldir{dot(dir, s.right), dot(dir, s.up), dot(dir, s.fwd)};
            const Vec3 lo = ss.volume_min, hi = ss.volume_max;

            float ext = std::exp(-f.fog_density * t0);
            const float ext_step = std::exp(-f.fog_density * dt);
            Vec3 sum{};
            for (u32 k = 0; k < steps; ++k) {
                const float tk = t0 + float(k) * dt;
                const Vec3 lp = lcam + ldir * tk;
                const Vec3 wp = f.camera_pos + dir * tk;
                const bool inside = wp.x >= lo.x && wp.x <= hi.x && wp.y >= lo.y && wp.y <= hi.y &&
                                    wp.z >= lo.z && wp.z <= hi.z;
                const float air = inside ? 1.0f : ss.outside;
                // The finest cascade that contains the point: one texel, lit or not.
                Vec3 light{1.0f, 1.0f, 1.0f}; // beyond every cascade: unshadowed
                for (u32 c = 0; c < s.cascades; ++c) {
                    const ShadowCascade& sc = s.cascade[c];
                    const float u = (lp.x - sc.cx) * sc.inv_half_extent;
                    const float v = (lp.y - sc.cy) * sc.inv_half_extent;
                    const float zl = (sc.d_far - lp.z) * sc.inv_range;
                    if (!(std::fabs(u) < 1.0f && std::fabs(v) < 1.0f && zl > 0.0f && zl < 1.0f)) continue;
                    const u32 tx = u32(std::min(i32((u + 1.0f) * half), last));
                    const u32 ty = u32(std::min(i32((1.0f - v) * half), last));
                    const float zr = zl - sc.bias;
                    if (!(zr >= sc.depth[tiled_col(tx) + tiled_row(ty, map_tiles_x)])) {
                        light = {};
                    } else if (s.transmit_slot) {
                        light = transmit_texel(s, c, tx, ty, zr - sc.transmit_bias);
                    }
                    break;
                }
                sum += light * (ext * air);
                ext *= ext_step;
            }
            const Vec3 c = f.key_color * sum * (ss.density * phase * dt);
            r_out[hx] = c.x;
            g_out[hx] = c.y;
            b_out[hx] = c.z;
        }
    }
}

void shafts_blur_tile(const ShaftFrame& f, u32 tile) {
    const u32 hx0 = tile % f.tiles_x * kAoTileSize, hy0 = tile / f.tiles_x * kAoTileSize;
    const u32 hx1 = std::min(hx0 + kAoTileSize, f.half_width),
              hy1 = std::min(hy0 + kAoTileSize, f.half_height);
    const i32 last_x = i32(f.half_width) - 1, last_y = i32(f.half_height) - 1;
    // 5 taps per axis, the outer two at half weight: every residue mod 4 gets total weight 1.
    constexpr float kTap[5] = {0.5f, 1.0f, 1.0f, 1.0f, 0.5f};

    for (u32 hy = hy0; hy < hy1; ++hy) {
        const float* TW_RESTRICT vd_row = f.view_depth + usize(hy) * f.stride;
        usize rows[5];
        for (int j = 0; j < 5; ++j) rows[j] = usize(std::clamp(i32(hy) + j - 2, 0, last_y)) * f.stride;
        for (u32 hx = hx0; hx < hx1; ++hx) {
            const float z = vd_row[hx];
            const float inv_tol = 1.0f / (kShaftDepthTolerance * z);
            u32 cols[5];
            for (int k = 0; k < 5; ++k) cols[k] = u32(std::clamp(i32(hx) + k - 2, 0, last_x));
            float sr = 0.0f, sg = 0.0f, sb = 0.0f, wsum = 0.0f;
            for (int j = 0; j < 5; ++j)
                for (int k = 0; k < 5; ++k) {
                    const usize o = rows[j] + cols[k];
                    const float w = kTap[j] * kTap[k] * max0(1.0f - std::fabs(f.view_depth[o] - z) * inv_tol);
                    sr += w * f.raw[0][o];
                    sg += w * f.raw[1][o];
                    sb += w * f.raw[2][o];
                    wsum += w;
                }
            const float inv = 1.0f / wsum; // the centre tap alone has weight 1
            const usize o = usize(hy) * f.stride + hx;
            f.out[0][o] = sr * inv;
            f.out[1][o] = sg * inv;
            f.out[2][o] = sb * inv;
        }
    }
}

} // namespace tw
