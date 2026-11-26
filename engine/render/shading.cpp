#include "render/shading.hpp"

#include "render/framebuffer.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace tw {

namespace {

constexpr int kSrgbLutBits = 12;
constexpr int kSrgbLutSize = 1 << kSrgbLutBits;

// Linear [0,1] -> 8-bit sRGB. 4096 entries keeps banding below one code value in dark tones.
const std::array<u8, kSrgbLutSize>& srgb_lut() {
    static const std::array<u8, kSrgbLutSize> lut = [] {
        std::array<u8, kSrgbLutSize> t{};
        for (int i = 0; i < kSrgbLutSize; ++i) {
            const double c = double(i) / double(kSrgbLutSize - 1);
            const double s = c <= 0.0031308 ? c * 12.92 : 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
            t[usize(i)] = static_cast<u8>(std::clamp(s * 255.0 + 0.5, 0.0, 255.0));
        }
        return t;
    }();
    return lut;
}

// Narkowicz ACES filmic fit.
TW_FORCEINLINE float tonemap(float x) {
    return clamp01((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f));
}

TW_FORCEINLINE u32 encode(Vec3 c, float exposure, const u8* lut) {
    auto q = [&](float v) {
        return u32(lut[static_cast<int>(tonemap(v * exposure) * float(kSrgbLutSize - 1) + 0.5f)]);
    };
    return pack_rgb(q(c.x), q(c.y), q(c.z));
}

TW_FORCEINLINE float smoothstep(float e0, float e1, float x) {
    const float t = clamp01((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}

// x^64 by repeated squaring: exact, portable and far cheaper than std::pow.
TW_FORCEINLINE float pow64(float x) {
    x *= x; x *= x; x *= x; x *= x; x *= x; x *= x;
    return x;
}

Vec3 sky_color(const ShadeFrame& f, Vec3 dir, Vec3 key_dir) {
    const Lighting& L = f.lighting;
    const float up = dir.y;
    Vec3 c = up > 0.0f ? lerp(L.sky_horizon, L.sky_zenith, std::sqrt(up)) : L.sky_horizon;
    const float sun = max0(dot(dir, key_dir));
    float glow = sun * sun;
    glow *= glow;
    glow *= glow; // ^8: broad halo
    c += L.key_color * (0.08f * glow + 2.0f * pow64(pow64(sun)));
    return c;
}

} // namespace

void shade_tile(const ShadeFrame& f, const TriSetup* const* chunk_setups, const u32* tile_visibility,
                u32* color, u32 stride, i32 tile_x0, i32 tile_y0) {
    const u8* lut = srgb_lut().data();
    const Lighting& L = f.lighting;
    const Vec3 key_dir = normalize(L.key_dir);
    const Vec3 fill_dir = normalize(L.fill_dir);

    const i32 x_end = std::min(tile_x0 + i32(kTileSize), i32(f.width));
    const i32 y_end = std::min(tile_y0 + i32(kTileSize), i32(f.height));
    const float inv_w = 2.0f / float(f.width), inv_h = 2.0f / float(f.height);

    for (i32 py = tile_y0; py < y_end; ++py) {
        u32* out_row = color + usize(py) * stride;
        const float ndc_y = 1.0f - (float(py) + 0.5f) * inv_h;
        for (i32 px = tile_x0; px < x_end; ++px) {
            const u32 id = tile_visibility[tile_local_index(u32(px - tile_x0), u32(py - tile_y0))];
            if (id == kNoTriangle) {
                const float ndc_x = (float(px) + 0.5f) * inv_w - 1.0f;
                const Vec3 dir = normalize(f.cam_forward + f.cam_right * (ndc_x * f.tan_half_fovy * f.aspect) +
                                           f.cam_up * (ndc_y * f.tan_half_fovy));
                out_row[px] = encode(sky_color(f, dir, key_dir), L.exposure, lut);
                continue;
            }

            const TriSetup& t = chunk_setups[id >> kTriIdLocalBits][id & ((1u << kTriIdLocalBits) - 1)];
            const float fx = float(px) + 0.5f - t.ox;
            const float fy = float(py) + 0.5f - t.oy;
            auto plane = [&](const float p[3]) { return p[0] + p[1] * fx + p[2] * fy; };
            const float w = 1.0f / plane(t.inv_w);
            const Vec3 n = normalize(Vec3{plane(t.attr[0]), plane(t.attr[1]), plane(t.attr[2])});
            const Vec3 pos = Vec3{plane(t.attr[3]), plane(t.attr[4]), plane(t.attr[5])} * w;
            const Vec3 to_eye = f.camera_pos - pos;
            const float dist = length(to_eye);
            const Vec3 v = to_eye * (1.0f / dist);

            const float n_dot_l = max0(dot(n, key_dir));
            const float n_dot_f = max0(dot(n, fill_dir));
            const Vec3 h = normalize(key_dir + v);
            const float spec = pow64(max0(dot(n, h)));
            const Vec3 ambient = lerp(L.ground_ambient, L.sky_zenith, n.y * 0.5f + 0.5f);

            Vec3 c;
            if (t.material == kMaterialChecker) {
                const int cx = static_cast<int>(std::floor(pos.x));
                const int cz = static_cast<int>(std::floor(pos.z));
                // Fade pattern contrast with distance to hide minification aliasing (no AA yet).
                const float contrast = 1.0f - smoothstep(6.0f, 28.0f, dist);
                const float tone = ((cx ^ cz) & 1) ? 0.5f + 0.25f * contrast : 0.5f - 0.25f * contrast;
                const Vec3 base = Vec3{0.62f, 0.60f, 0.57f} * tone;
                const float r = std::sqrt(pos.x * pos.x + pos.z * pos.z);
                const float shadow = 0.25f + 0.75f * smoothstep(0.3f, 2.6f, r);
                c = base * (ambient * (0.6f + 0.4f * shadow) + L.key_color * (n_dot_l * shadow) +
                            L.fill_color * n_dot_f) +
                    L.key_color * (0.15f * spec * shadow);
            } else {
                const Vec3 base{0.80f, 0.30f, 0.08f};
                const float rim_base = 1.0f - max0(dot(n, v));
                const float rim = rim_base * rim_base * rim_base;
                c = base * (ambient + L.key_color * n_dot_l + L.fill_color * n_dot_f) +
                    L.key_color * (0.9f * spec) + Vec3{0.3f, 0.6f, 1.0f} * (0.8f * rim);
            }

            const float fog = std::exp(-dist * L.fog_density);
            c = lerp(L.sky_horizon, c, fog);
            out_row[px] = encode(c, L.exposure, lut);
        }
    }
}

} // namespace tw
