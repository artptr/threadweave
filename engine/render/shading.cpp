#include "render/shading.hpp"

#include "core/assert.hpp"
#include "math/hash.hpp"
#include "render/bloom.hpp"
#include "render/framebuffer.hpp"
#include "render/sea.hpp"
#include "render/shafts.hpp"
#include "render/ssao.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

namespace tw {

namespace {

constexpr int kSrgbLutBits = 12;
constexpr int kSrgbLutSize = 1 << kSrgbLutBits;

// Linear [0,1] -> 8-bit sRGB. 4096 entries keeps banding below one code value in dark tones.
const std::array<u8, kSrgbLutSize>& srgb_lut() {
    static const std::array<u8, kSrgbLutSize> lut = [] {
        std::array<u8, kSrgbLutSize> t{};
        graded_srgb_lut(1.0f, t.data()); // contrast 1 adds exactly 0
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

// encode() in two halves, for MSAA resolve: samples are averaged after tonemapping (display-
// referred, so a bright edge next to a dark one blends as it looks), before sRGB quantization.
TW_FORCEINLINE Vec3 tonemap3(Vec3 c, float exposure) {
    return {tonemap(c.x * exposure), tonemap(c.y * exposure), tonemap(c.z * exposure)};
}
TW_FORCEINLINE u32 quantize(Vec3 t, const u8* lut) {
    auto q = [&](float v) { return u32(lut[static_cast<int>(v * float(kSrgbLutSize - 1) + 0.5f)]); };
    return pack_rgb(q(t.x), q(t.y), q(t.z));
}

// Inverse of tonemap() on [0, 1]: the linear value whose tonemap is y. y (2.43 x^2 + 0.59 x + 0.14)
// = 2.51 x^2 + 0.03 x is a quadratic in x with one non-negative root for 0 <= y < 2.51 / 2.43;
// tonemap reaches 1 (clamped) at x ~ 7.24, which y = 1 maps back to.
TW_FORCEINLINE float inverse_tonemap(float y) {
    const float a = 2.43f * y - 2.51f; // < 0
    const float b = 0.59f * y - 0.03f;
    const float c = 0.14f * y;
    return std::max(0.0f, (-b - std::sqrt(b * b - 4.0f * a * c)) / (2.0f * a));
}
TW_FORCEINLINE Vec3 inverse_tonemap3(Vec3 t) {
    return {inverse_tonemap(t.x), inverse_tonemap(t.y), inverse_tonemap(t.z)};
}

// x^64 by repeated squaring: exact, portable and far cheaper than std::pow.
TW_FORCEINLINE float pow64(float x) {
    x *= x; x *= x; x *= x; x *= x; x *= x; x *= x;
    return x;
}

// Smooth value noise in [0, 1].
TW_FORCEINLINE float value_noise2(float x, float y) {
    const float fx = std::floor(x), fy = std::floor(y);
    const i32 ix = i32(fx), iy = i32(fy);
    float tx = x - fx, ty = y - fy;
    tx = tx * tx * (3.0f - 2.0f * tx);
    ty = ty * ty * (3.0f - 2.0f * ty);
    const float a = hash_unit(hash3i(ix, iy, 0)), b = hash_unit(hash3i(ix + 1, iy, 0));
    const float c = hash_unit(hash3i(ix, iy + 1, 0)), d = hash_unit(hash3i(ix + 1, iy + 1, 0));
    const float ab = a + (b - a) * tx, cd = c + (d - c) * tx;
    return ab + (cd - ab) * ty;
}

TW_FORCEINLINE float value_noise3(Vec3 p) {
    const float fx = std::floor(p.x), fy = std::floor(p.y), fz = std::floor(p.z);
    const i32 ix = i32(fx), iy = i32(fy), iz = i32(fz);
    float tx = p.x - fx, ty = p.y - fy, tz = p.z - fz;
    tx = tx * tx * (3.0f - 2.0f * tx);
    ty = ty * ty * (3.0f - 2.0f * ty);
    tz = tz * tz * (3.0f - 2.0f * tz);
    float v[2];
    for (i32 k = 0; k < 2; ++k) {
        const float a = hash_unit(hash3i(ix, iy, iz + k)), b = hash_unit(hash3i(ix + 1, iy, iz + k));
        const float c = hash_unit(hash3i(ix, iy + 1, iz + k)), d = hash_unit(hash3i(ix + 1, iy + 1, iz + k));
        const float ab = a + (b - a) * tx, cd = c + (d - c) * tx;
        v[k] = ab + (cd - ab) * ty;
    }
    return v[0] + (v[1] - v[0]) * tz;
}

// Four octaves of 2D value noise, [0, 1].
TW_FORCEINLINE float fbm2(float x, float y) {
    float sum = 0.0f, amp = 0.5f;
    for (int o = 0; o < 4; ++o) {
        sum += amp * value_noise2(x, y);
        const float rx = 1.6f * x + 1.2f * y, ry = -1.2f * x + 1.6f * y;
        x = rx + 17.0f;
        y = ry;
        amp *= 0.5f;
    }
    return sum * (1.0f / 0.9375f);
}

// Smooth 2D value noise in [0, 1] on lattice `seed`, with its gradient (d/dx, d/dy) in gx, gy.
TW_FORCEINLINE float value_noise2_grad(float x, float y, i32 seed, float& gx, float& gy) {
    const float fx = std::floor(x), fy = std::floor(y);
    const i32 ix = i32(fx), iy = i32(fy);
    const float tx = x - fx, ty = y - fy;
    const float ux = tx * tx * (3.0f - 2.0f * tx), uy = ty * ty * (3.0f - 2.0f * ty);
    const float a = hash_unit(hash3i(ix, iy, seed)), b = hash_unit(hash3i(ix + 1, iy, seed));
    const float c = hash_unit(hash3i(ix, iy + 1, seed)), d = hash_unit(hash3i(ix + 1, iy + 1, seed));
    const float k = a - b - c + d;
    gx = 6.0f * tx * (1.0f - tx) * ((b - a) + k * uy);
    gy = 6.0f * ty * (1.0f - ty) * ((c - a) + k * ux);
    return a + (b - a) * ux + (c - a) * uy + k * ux * uy;
}

// Cumulus layer for sky direction `dir` (dir.y > 0): returns the lit cloud colour and its
// coverage in `alpha`. The layer is a plane above the camera, so clouds shrink and thin towards
// the horizon, where they also fade into the haze.
Vec3 clouds(const Lighting& L, Vec3 dir, Vec3 key_dir, float sun_glow, float& alpha) {
    const float inv = 1.0f / (dir.y + 0.05f);
    const float drift = L.time * 0.006f;
    const float px = dir.x * inv * 1.4f + drift, pz = dir.z * inv * 1.4f + 0.4f * drift;
    const float d = fbm2(px, pz);
    const float thr = 1.0f - L.cloud_cover;
    alpha = smoothstep(thr - 0.06f, thr + 0.22f, d) * smoothstep(0.0f, 0.16f, dir.y);
    if (alpha <= 0.0f) return {};
    // Self-shadowing: density a little way towards the sun. Thinner there -> this side is lit.
    const float d_sun = fbm2(px + key_dir.x * 0.22f, pz + key_dir.z * 0.22f);
    const float lit = clamp01(0.62f + (d - d_sun) * 4.0f - (d - thr) * 0.9f);
    const Vec3 shade = L.sky_zenith * 0.55f + L.sky_horizon * 0.45f;
    const Vec3 bright = L.key_color * 0.55f + L.sky_zenith * 0.35f + Vec3{0.12f, 0.12f, 0.12f};
    Vec3 cc = lerp(shade, bright, lit);
    cc += L.key_color * (sun_glow * 0.6f * (1.0f - alpha)); // silver lining on thin edges near the sun
    return lerp(L.sky_horizon, cc, smoothstep(0.02f, 0.3f, dir.y));
}

// Sky with Lighting::cloud_cover > 0, looking up (dir.y > 0).
TW_NOINLINE Vec3 cloudy_sky(const Lighting& L, Vec3 dir, Vec3 key_dir) {
    Vec3 c = lerp(L.sky_horizon, L.sky_zenith, std::sqrt(dir.y));
    const float sun = max0(dot(dir, key_dir));
    float glow = sun * sun;
    glow *= glow;
    glow *= glow;
    float a;
    const Vec3 cc = clouds(L, dir, key_dir, glow, a);
    c = lerp(c, cc, a);
    // Clouds hide the disc and dim the halo.
    return c + L.key_color * ((1.0f - a) * (0.08f * glow + 2.0f * pow64(pow64(sun))) + a * 0.03f * glow);
}

// Night sky (Lighting::stars > 0): dark gradient, a moon disc with maria and a halo in key_dir,
// a faint Milky Way and stars. Stars sit on a grid over the six faces of a cube around the
// viewer (one candidate per cell, kept away from the cell border so none is cut off).
TW_NOINLINE Vec3 night_sky(const Lighting& L, Vec3 dir, Vec3 key_dir) {
    const float up = dir.y;
    Vec3 c = up > 0.0f ? lerp(L.sky_horizon, L.sky_zenith, std::sqrt(up)) : L.sky_horizon;
    // Angle from the moon's centre (small-angle form of the chord length).
    const float th = std::sqrt(max0(2.0f * (1.0f - dot(dir, key_dir))));
    const float h1 = th * (1.0f / 0.05f), h2 = th * (1.0f / 0.3f);
    c += L.key_color * (0.4f / (1.0f + h1 * h1) + 0.08f / (1.0f + h2 * h2));
    constexpr float kMoonRadius = 0.021f; // radians; larger than life
    if (th < kMoonRadius * 1.1f) {
        const Vec3 ref = std::fabs(key_dir.y) < 0.9f ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
        const Vec3 mr = normalize(cross(key_dir, ref)), mu = cross(mr, key_dir);
        const float mx = dot(dir, mr) * (1.0f / kMoonRadius), my = dot(dir, mu) * (1.0f / kMoonRadius);
        const float r2 = mx * mx + my * my;
        const float disc = 1.0f - smoothstep(0.9f, 1.0f, std::sqrt(r2));
        const float maria = smoothstep(0.42f, 0.72f, value_noise2(mx * 1.7f + 3.1f, my * 1.7f + 1.3f));
        const float grain = value_noise2(mx * 6.0f + 9.0f, my * 6.0f);
        const float limb = 0.72f + 0.28f * std::sqrt(max0(1.0f - r2));
        const float lum = (L.key_color.x + L.key_color.y + L.key_color.z) * (1.0f / 3.0f);
        const Vec3 tint = L.key_color * 0.35f + Vec3{lum, lum, lum} * 0.65f;
        const Vec3 moon = tint * (L.moon_brightness * limb * (1.0f - 0.38f * maria) * (0.9f + 0.2f * grain));
        c = lerp(c, moon, disc);
    }
    if (up <= 0.0f) return c;
    const float above = smoothstep(0.0f, 0.3f, up);
    const float moonlit = smoothstep(0.08f, 0.5f, th); // the moon washes out the stars around it
    // Milky Way: a dusty band along a great circle with a dark rift.
    const Vec3 band_n{0.53f, 0.42f, -0.736f};
    const float b = dot(dir, band_n);
    const float band = std::exp(-b * b * 14.0f);
    const float dust = fbm2(dir.x * 7.0f + dir.y * 2.0f, dir.z * 7.0f - dir.y * 3.0f);
    const float rift = 1.0f - 0.7f * std::exp(-(b - 0.04f) * (b - 0.04f) * 600.0f) * smoothstep(0.4f, 0.6f, dust);
    c += Vec3{0.012f, 0.014f, 0.02f} * (L.stars * band * smoothstep(0.3f, 0.85f, dust) * rift * above * moonlit);

    const float ax = std::fabs(dir.x), ay = std::fabs(dir.y), az = std::fabs(dir.z);
    i32 face;
    float u, v, major;
    if (ax >= ay && ax >= az) {
        face = dir.x > 0.0f ? 0 : 1;
        u = dir.y;
        v = dir.z;
        major = ax;
    } else if (ay >= az) {
        face = 2;
        u = dir.x;
        v = dir.z;
        major = ay;
    } else {
        face = dir.z > 0.0f ? 4 : 5;
        u = dir.x;
        v = dir.y;
        major = az;
    }
    constexpr float kCells = 150.0f; // per unit of the cube face: ~0.4 degree cells
    const float su = u * (kCells / major), sv = v * (kCells / major);
    const float cu = std::floor(su), cv = std::floor(sv);
    const u32 h = hash3i(i32(cu), i32(cv), face + 101);
    if (hash_unit(h) < 0.045f + 0.12f * band) {
        const u32 hp = hash3i(i32(h & 0xFFFFu), i32(h >> 16), 7);
        const float ox = su - cu - (0.3f + 0.4f * hash_unit(hp));
        const float oy = sv - cv - (0.3f + 0.4f * hash_unit(hp >> 8));
        const float fall = max0(1.0f - (ox * ox + oy * oy) * (1.0f / (0.2f * 0.2f)));
        const float mag = hash_unit(hash3i(i32(hp & 0xFFFFu), 3, 11));
        const float m2 = mag * mag;
        const float bright = 0.12f + 3.5f * m2 * m2 * m2;
        const float tw = 0.75f + 0.25f * std::sin(L.time * (2.0f + 3.0f * mag) + 6.2832f * hash_unit(hp >> 4));
        const Vec3 tint = lerp(Vec3{1.0f, 0.78f, 0.6f}, Vec3{0.72f, 0.82f, 1.0f}, hash_unit(hp >> 12));
        c += tint * (L.stars * bright * fall * fall * tw * above * moonlit);
    }
    return c;
}

Vec3 sky_color(const ShadeFrame& f, Vec3 dir, Vec3 key_dir) {
    const Lighting& L = f.lighting;
    const float up = dir.y;
    if (L.stars > 0.0f) return night_sky(L, dir, key_dir);
    if (L.cloud_cover > 0.0f && up > 0.0f) return cloudy_sky(L, dir, key_dir);
    Vec3 c = up > 0.0f ? lerp(L.sky_horizon, L.sky_zenith, std::sqrt(up)) : L.sky_horizon;
    const float sun = max0(dot(dir, key_dir));
    float glow = sun * sun;
    glow *= glow;
    glow *= glow; // ^8: broad halo
    c += L.key_color * (0.08f * glow + 2.0f * pow64(pow64(sun)));
    return c;
}

TW_FORCEINLINE float fract(float x) { return x - std::floor(x); }

float point_visibility_at(const ShadowFrame& s, const float* depth, Vec3 d);
float point_visibility(const ShadowFrame& s, const float* depth, Vec3 d, float dist, Vec3 n);

// Point light `pl` as seen from `pos`, with a smooth windowed inverse-square falloff that reaches
// exactly zero at the light's radius. False (nothing filled in) when `pos` is outside the radius.
struct PointSample {
    Vec3 d, l;      // towards the light, and normalized
    float d2;       // |d|^2
    float inv_dist; // 1 / |d|
    float atten;
};
TW_FORCEINLINE bool sample_point_light(const PointLight& pl, Vec3 pos, PointSample& p) {
    p.d = pl.position - pos;
    p.d2 = dot(p.d, p.d);
    const float r2 = pl.radius * pl.radius;
    if (p.d2 >= r2) return false;
    p.inv_dist = 1.0f / std::sqrt(p.d2);
    p.l = p.d * p.inv_dist;
    const float x = 1.0f - p.d2 / r2;
    p.atten = x * x / (1.0f + p.d2);
    return true;
}

// Diffuse + Blinn specular from the scene's point lights in `mask` (the tile's, see tile_lights).
// A light behind the surface (n.l <= 0) adds neither diffuse nor a highlight; lights with a cube map
// are shadowed where they light it.
TW_FORCEINLINE Vec3 point_lights(const Lighting& L, const ShadowFrame& sf, u32 mask, Vec3 pos, Vec3 n, Vec3 v,
                                 Vec3 albedo, float spec_k) {
    Vec3 sum{};
    for (; mask; mask &= mask - 1) {
        const u32 i = u32(std::countr_zero(mask));
        const PointLight& pl = L.points[i];
        PointSample p;
        if (!sample_point_light(pl, pos, p)) continue;
        const float ndl = dot(n, p.l);
        if (!(ndl > 0.0f)) continue;
        float vis = 1.0f;
        if (sf.point_depth[i]) {
            vis = point_visibility(sf, sf.point_depth[i], pos - pl.position, p.d2 * p.inv_dist, n);
            if (vis == 0.0f) continue;
        }
        const float s = pow64(max0(dot(n, normalize(p.l + v))));
        sum += (pl.color * albedo * (p.atten * ndl) + pl.color * (p.atten * spec_k * s)) * vis;
    }
    return sum;
}

// Slope of three travelling sine waves: returns (dh/dx, dh/dz).
TW_FORCEINLINE void water_slope(float x, float z, float t, float& dx, float& dz) {
    struct Wave { float dx, dz, k, speed, amp; };
    constexpr Wave kWaves[3] = {{0.8f, 0.6f, 0.9f, 1.1f, 0.06f},
                                {-0.53f, 0.85f, 1.7f, 1.6f, 0.035f},
                                {0.1f, -0.995f, 3.1f, 2.3f, 0.015f}};
    dx = dz = 0.0f;
    for (const Wave& w : kWaves) {
        const float s = w.amp * w.k * std::cos((w.dx * x + w.dz * z) * w.k + w.speed * t);
        dx += s * w.dx;
        dz += s * w.dz;
    }
}

// Lit fraction around map NDC (u, v) for receiver depth z (bias included), as kTaps bilinear
// taps per axis one texel apart: per-axis texel weights (1-f, 1, ..., 1, f) / kTaps. kTaps = 3 is
// a 4x4-texel tent (sun), kTaps = 1 a single bilinear 2x2 lookup (point lights).
// Fixed shape, no data-dependent branches; indices are clamped so it never reads outside the map.
template <int kTaps>
TW_FORCEINLINE float shadow_pcf(const float* TW_RESTRICT depth, u32 res, float u, float v, float z) {
    constexpr int kTexels = kTaps + 1;
    const float half = 0.5f * float(res);
    const float sx = u * half + (half - 0.5f); // texel centres at integers, as rasterized
    const float sy = (half - 0.5f) - v * half; // map y points down like the screen
    const float flx = std::floor(sx), fly = std::floor(sy);
    const float fx = sx - flx, fy = sy - fly;
    const i32 x0 = i32(flx) - (kTaps - 1) / 2, y0 = i32(fly) - (kTaps - 1) / 2;
    const i32 last = i32(res) - 1;
    const u32 tiles_x = res / kTileSize;
    u32 col[kTexels], row[kTexels];
    for (i32 k = 0; k < kTexels; ++k) {
        col[k] = tiled_col(u32(std::clamp(x0 + k, 0, last)));
        row[k] = tiled_row(u32(std::clamp(y0 + k, 0, last)), tiles_x);
    }
    // Texel weight k along an axis with fraction f. A select on the constant k, not a weight array:
    // filling an array of ones becomes a memset call plus stack reloads.
    const auto weight = [](int k, float f) { return k == 0 ? 1.0f - f : (k == kTaps ? f : 1.0f); };
    float sum = 0.0f;
    for (int j = 0; j < kTexels; ++j) {
        float rs = 0.0f;
        for (int k = 0; k < kTexels; ++k) rs += z >= depth[row[j] + col[k]] ? weight(k, fx) : 0.0f;
        sum += weight(j, fy) * rs;
    }
    return sum * (1.0f / float(kTaps * kTaps));
}

// Bilinear coloured-shadow transmittance around map NDC (u, v) of cascade i, receiver depth z.
TW_NOINLINE Vec3 transmit_bilinear(const ShadowFrame& s, u32 i, float u, float v, float z) {
    const float half = 0.5f * float(s.resolution);
    const float sx = u * half + (half - 0.5f), sy = (half - 0.5f) - v * half;
    const float flx = std::floor(sx), fly = std::floor(sy);
    const float fx = sx - flx, fy = sy - fly;
    const i32 last = i32(s.resolution) - 1;
    const u32 x0 = u32(std::clamp(i32(flx), 0, last)), x1 = u32(std::clamp(i32(flx) + 1, 0, last));
    const u32 y0 = u32(std::clamp(i32(fly), 0, last)), y1 = u32(std::clamp(i32(fly) + 1, 0, last));
    // Most lookups fall in a tile no transparent caster touched: all four taps would return 1.
    const u32 tiles_x = s.resolution / kTileSize;
    if (x0 / kTileSize == x1 / kTileSize && y0 / kTileSize == y1 / kTileSize &&
        s.transmit_slot[(i * tiles_x + y0 / kTileSize) * tiles_x + x0 / kTileSize] == kNoTransmit)
        return {1.0f, 1.0f, 1.0f};
    const Vec3 top = lerp(transmit_texel(s, i, x0, y0, z), transmit_texel(s, i, x1, y0, z), fx);
    const Vec3 bottom = lerp(transmit_texel(s, i, x0, y1, z), transmit_texel(s, i, x1, y1, z), fx);
    return lerp(top, bottom, fy);
}

// Looks pos up in cascade i. False if it lies outside the cascade (with room for the filter and
// the normal offset); otherwise the lit fraction and how close to the cascade border it is, and
// with kTint (coloured shadows) the transmittance of transparent casters in front of the point.
template <bool kTint>
TW_FORCEINLINE bool shadow_cascade_lookup(const ShadowFrame& s, u32 i, Vec3 lp, Vec3 ln, float limit,
                                          float& vis, float& edge, Vec3& tint) {
    const ShadowCascade& c = s.cascade[i];
    const float u = (lp.x - c.cx) * c.inv_half_extent;
    const float v = (lp.y - c.cy) * c.inv_half_extent;
    const float z = (c.d_far - lp.z) * c.inv_range;
    edge = std::max(std::fabs(u), std::fabs(v));
    if (!(edge < limit && z > 0.0f && z < 1.0f)) return false;
    const float o = c.offset * c.inv_half_extent;
    const float su = u + ln.x * o, sv = v + ln.y * o;
    const float sz = z - ln.z * c.offset * c.inv_range - c.bias;
    vis = shadow_pcf<3>(c.depth, s.resolution, su, sv, sz);
    if constexpr (kTint)
        tint = vis > 0.0f ? transmit_bilinear(s, i, su, sv, sz - c.transmit_bias) : Vec3{1.0f, 1.0f, 1.0f};
    return true;
}

// Fraction of the key light that reaches `pos` (normal `n`): 1 = fully lit. Picks the finest
// cascade containing the point and cross-fades into the next one near its border; the last
// cascade fades out to unshadowed. kTint (coloured shadows: transmit_slot set) also gives the
// per-channel transmittance of the transparent casters in front of the point, cross-faded the
// same way; a separate instantiation, so the plain lookup is unchanged.
template <bool kTint>
TW_FORCEINLINE float sun_visibility_impl(const ShadowFrame& s, Vec3 pos, Vec3 n, Vec3& tint) {
    const Vec3 lp{dot(pos, s.right), dot(pos, s.up), dot(pos, s.fwd)};
    const Vec3 ln{dot(n, s.right), dot(n, s.up), dot(n, s.fwd)};
    const float limit = 1.0f - 10.0f / float(s.resolution); // 5 texels: PCF footprint + normal offset
    const float blend_from = 0.88f * limit;
    for (u32 i = 0; i < s.cascades; ++i) {
        float vis, edge;
        if (!shadow_cascade_lookup<kTint>(s, i, lp, ln, limit, vis, edge, tint)) continue;
        const float t = smoothstep(blend_from, limit, edge);
        if (t > 0.0f) {
            float next = 1.0f, next_edge;
            Vec3 next_tint{1.0f, 1.0f, 1.0f};
            if (i + 1 < s.cascades &&
                !shadow_cascade_lookup<kTint>(s, i + 1, lp, ln, limit, next, next_edge, next_tint)) {
                next = vis;
                next_tint = tint;
            }
            vis += (next - vis) * t;
            if constexpr (kTint) tint = lerp(tint, next_tint, t);
        }
        return vis;
    }
    tint = {1.0f, 1.0f, 1.0f};
    return 1.0f;
}
float sun_visibility(const ShadowFrame& s, Vec3 pos, Vec3 n) {
    Vec3 unused;
    return sun_visibility_impl<false>(s, pos, n, unused);
}
TW_NOINLINE float sun_visibility_tinted(const ShadowFrame& s, Vec3 pos, Vec3 n, Vec3& tint) {
    return sun_visibility_impl<true>(s, pos, n, tint);
}

// Lit fraction of a point light's cube map at light-relative position d: biased away from the
// light by an amount that grows with distance (texel size does), then one bilinear 2x2 lookup on
// the face the point falls on. No normal offset: for points in the air, like the halos'.
float point_visibility_at(const ShadowFrame& s, const float* depth, Vec3 d) {
    const u32 face = cube_face_of(d);
    const CubeFace& cf = kCubeFaces[face];
    const float w = dot(cf.f, d);
    const float wb = w + s.point_bias * w; // away from the light (see ShadowSettings::depth_bias)
    if (!(wb > s.point_near)) return 1.0f;
    const float inv = s.point_scale / w;
    const usize face_texels = usize(s.point_resolution) * s.point_resolution;
    return shadow_pcf<1>(depth + face * face_texels, s.point_resolution, dot(cf.s, d) * inv,
                         dot(cf.u, d) * inv, s.point_near / wb);
}

// The same for a surface point, `dist` = |d|, receiver normal n: first offset along the normal by
// an amount that grows with distance.
float point_visibility(const ShadowFrame& s, const float* depth, Vec3 d, float dist, Vec3 n) {
    return point_visibility_at(s, depth, d + n * (s.point_offset * dist));
}

const MaterialDesc kDefaultMaterials[] = {
    {ShadingModel::kMetal, {0.80f, 0.30f, 0.08f}, 0.9f, {0.3f, 0.6f, 1.0f}, 0.8f, {}},
    {ShadingModel::kChecker, {0.62f, 0.60f, 0.57f}, 0.15f, {}, 0.0f, {}},
};

} // namespace

std::span<const MaterialDesc> default_materials() { return kDefaultMaterials; }

// Linear (pre-exposure) colour of triangle `id` (or the sky for kNoTriangle) seen through screen
// point (sx, sy) of pixel (px, py). Attributes are interpolated at (sx, sy): the pixel centre, or
// with MSAA the centroid of the samples the triangle covers, which lies inside the triangle.
namespace {

// Per-tile constants of shade_point, hoisted out of the pixel loop (stores to the colour plane
// could alias ShadeFrame fields, so the compiler cannot hoist them itself).
struct PointConsts {
    Vec3 key_dir, fill_dir;   // normalized
    Vec3 amb_ground, amb_sky; // hemispheric ambient, Lighting::ambient_scale applied
    float inv_w, inv_h;       // 2 / width, 2 / height: pixel -> NDC
    float fog_at_camera = 1.0f; // height fog: density factor exp(-falloff (camera y - base))
    u32 lit_mask = 0;         // point lights that can light a surface in this tile
    u32 scatter_mask = 0;     // point lights whose halo a view ray in this tile can cross
    // Per light in scatter_mask: camera -> light, squared scattering reach, and the fade as the
    // camera enters the halo (see point_scatter).
    struct Scatter {
        Vec3 to;
        float r2, near;
    } scatter[kMaxPointLights];
};
static_assert(kMaxPointLights <= 32, "light masks are 32-bit");

TW_FORCEINLINE PointConsts point_consts(const ShadeFrame& f) {
    const Lighting& L = f.lighting;
    PointConsts pc;
    pc.key_dir = normalize(L.key_dir);
    pc.fill_dir = normalize(L.fill_dir);
    pc.amb_ground = L.ground_ambient * L.ambient_scale;
    pc.amb_sky = L.sky_zenith * L.ambient_scale;
    pc.inv_w = 2.0f / float(f.width);
    pc.inv_h = 2.0f / float(f.height);
    if (L.fog_height_falloff > 0.0f)
        pc.fog_at_camera = std::exp(-L.fog_height_falloff * (f.camera_pos.y - L.fog_base_height));
    return pc;
}

// What the out-of-line material functions below get from shade_point, and give back.
struct Surface {
    Vec3 pos, n, v;
    float dist;
    Vec3 key;     // key light colour after shadowing
    Vec3 key_dir; // normalized
    Vec3 h;       // key-light half vector, normalize(key_dir + v)
    Vec3 ambient; // hemispheric ambient after AO
    Vec3 fill;    // fill light after AO
    Vec3 light;   // ambient + key * n.l + fill
    float spec;   // key-light Blinn term for n
    float ao;
};
struct Shaded {
    Vec3 c;      // linear colour before point lights and fog
    Vec3 albedo; // for point lights
    Vec3 normal; // for point lights
    float spec_k;
};

// The procedural materials are out of line: they are large, and keeping them out of
// shade_point leaves the code of the other materials as it was.
// kFoliage with any of param[0..2] set (see ShadingModel). `tint`: the texture colour (1, 1, 1
// untextured), which tints the leaves' own colours.
TW_NOINLINE Shaded shade_leaves(const MaterialDesc& m, Vec3 tint, const PointConsts& pc, const Surface& s) {
    const Vec3 pos = s.pos, n = s.n, v = s.v, key = s.key, key_dir = s.key_dir, fill = s.fill;
    const float dist = s.dist, spec = s.spec, ao = s.ao;
    const float var = std::sin(pos.x * 1.7f + pos.z * 1.3f) * std::sin(pos.z * 0.9f - pos.x * 0.4f);
    Vec3 albedo = m.base * tint * (0.8f + 0.4f * var);
    if (m.param[1] > 0.0f) {
        // Blotches of a second leaf colour, then leaf clumps: bright tufts and dark gaps
        // between them, faded out before they would alias in the distance.
        const float blotch = smoothstep(0.3f, 0.75f, value_noise3(pos * 0.23f));
        albedo = lerp(albedo, m.rim_color * (0.8f + 0.4f * var), blotch * m.param[1]);
        const float detail = m.param[2] * (1.0f - smoothstep(35.0f, 120.0f, dist));
        if (detail != 0.0f) { // faded out: the factor below is exactly 1
            const float clump = value_noise3(pos * 1.7f) * 0.65f + value_noise3(pos * 4.1f) * 0.35f;
            albedo = albedo * (1.0f + detail * (0.55f + 0.8f * smoothstep(0.2f, 0.8f, clump) - 1.0f));
        }
    }
    Vec3 nl = n;
    Vec3 amb = s.ambient;
    if (m.param[2] > 0.0f) {
        // Leaves face every which way: jitter the shading normal per leaf clump so crowns
        // break into lit and shaded tufts instead of shading like smooth spheres.
        const float jitter = m.param[2] * (1.0f - smoothstep(40.0f, 130.0f, dist));
        const Vec3 q = pos * 2.3f;
        const Vec3 d{value_noise3(q) - 0.5f, value_noise3(q + Vec3{19.1f, 7.3f, 3.7f}) - 0.5f,
                     value_noise3(q + Vec3{5.9f, 31.7f, 11.3f}) - 0.5f};
        nl = normalize(n + d * (2.2f * jitter));
        amb = lerp(pc.amb_ground, pc.amb_sky, nl.y * 0.5f + 0.5f) * ao;
    }
    const float ndl = dot(nl, key_dir);
    const float wrap = max0((ndl + 0.4f) * (1.0f / 1.4f));
    Vec3 c = albedo * (amb + key * wrap + fill) + key * (m.specular * spec);
    if (m.param[0] > 0.0f) {
        // Translucency: looking towards the sun, leaves around the terminator and silhouette
        // glow with light passing through them. Shadowed through `key` like the diffuse term.
        float toward = max0(-dot(v, key_dir));
        toward *= toward;
        toward *= toward;
        const float edge = 1.0f - max0(dot(n, v));
        const float band = smoothstep(-0.7f, -0.05f, ndl) * (1.0f - smoothstep(0.2f, 0.7f, ndl));
        c += key * albedo * Vec3{1.1f, 1.25f, 0.6f} * (m.param[0] * toward * band * (0.35f + edge));
    }
    return {c, albedo, n, m.specular};
}

TW_NOINLINE Shaded shade_mossy_stone(const MaterialDesc& m, const Surface& s) {
    const Vec3 pos = s.pos, n = s.n, key = s.key, key_dir = s.key_dir, ambient = s.ambient, fill = s.fill;
    const float dist = s.dist, spec = s.spec;
    // Masonry: courses of param[0] along y on walls (blocks of param[1] along the wall's
    // horizontal axis, staggered per course), a paving grid along z and x on top faces.
    const float ch = m.param[0], bl = m.param[1];
    const float ax = std::fabs(n.x), ay = std::fabs(n.y), az = std::fabs(n.z);
    const bool top = ay > 0.7f;
    const i32 axis = top ? 2 : (ax > az ? 0 : 1);
    const float hu = axis == 0 ? pos.z : pos.x;
    const float hv = top ? pos.z : pos.y;
    const float row = std::floor(hv / ch);
    const i32 ri = i32(row);
    const float uu = hu / bl + hash_unit(hash3i(ri, 911, axis));
    const float col = std::floor(uu);
    const float fu = uu - col, fv = hv / ch - row;
    const float gap = std::min(std::min(fv, 1.0f - fv) * ch, std::min(fu, 1.0f - fu) * bl);
    const float fade = 1.0f - smoothstep(25.0f, 85.0f, dist);
    const float joint = (1.0f - smoothstep(0.02f, 0.06f + dist * 0.0012f, gap)) * fade;
    const u32 bh = hash3i(ri, i32(col), axis + 7);
    const u32 bh2 = hash3i(i32(bh & 0xFFFFu), ri, axis);
    const float tone = 1.0f + (0.72f + 0.5f * hash_unit(bh) - 1.0f) * (0.4f + 0.6f * fade);

    // Weathering: broad lichen/dirt blotches, rain streaks running down the walls.
    const float big = value_noise3(pos * 0.17f);
    const float dirt = smoothstep(0.35f, 0.85f, big) * m.param[3];
    const float streak = top ? 0.0f : smoothstep(0.5f, 0.9f, value_noise2(hu * 1.9f, pos.y * 0.16f));
    Vec3 stone = m.base * tone;
    stone = lerp(stone, stone * Vec3{0.62f, 0.6f, 0.52f}, dirt);
    stone = stone * (1.0f - 0.35f * streak) * (1.0f - 0.55f * joint);
    // Warm or cool stone per block.
    stone = stone * lerp(Vec3{1.05f, 0.98f, 0.9f}, Vec3{0.95f, 0.99f, 1.05f}, hash_unit(bh2));

    // Moss: in joints, on ledges and low down, broken up by noise.
    const float fine = value_noise3(pos * 1.3f);
    float wet = 0.62f * value_noise3(pos * 0.45f + Vec3{3.1f, 0.0f, 5.7f}) + 0.38f * fine;
    wet += 0.15f * smoothstep(0.6f, 0.95f, n.y) - 0.3f * smoothstep(-0.3f, -0.8f, n.y);
    wet += 0.12f * (1.0f - smoothstep(m.param[2], m.param[2] + 5.0f, pos.y)) + 0.15f * joint;
    const float thr = 1.0f - m.rim;
    const float moss = smoothstep(thr - 0.07f, thr + 0.07f, wet);
    const Vec3 moss_col = m.rim_color * (0.6f + 0.8f * fine);
    const Vec3 albedo = lerp(stone, moss_col, moss);

    // Each block sits a little crooked: tilt the shading normal per block.
    const float tilt = 0.14f * fade * (1.0f - moss);
    const Vec3 jitter{hash_unit(bh >> 3) - 0.5f, hash_unit(bh2 >> 5) - 0.5f, hash_unit(bh2 >> 9) - 0.5f};
    const Vec3 ns = normalize(n + jitter * tilt);
    const float ndl_s = max0(dot(ns, key_dir));
    const float spec_k = m.specular * (1.0f - moss) * (1.0f - joint);
    const Vec3 c = albedo * (ambient * (1.0f - 0.3f * joint) + key * ndl_s + fill) + key * (spec_k * spec);
    return {c, albedo, ns, spec_k};
}

TW_NOINLINE Shaded shade_jungle_ground(const MaterialDesc& m, const Surface& s) {
    const Vec3 pos = s.pos, n = s.n;
    const float dist = s.dist;
    const float slope_rock = 1.0f - smoothstep(0.28f, 0.5f, n.y + 0.12f * (value_noise3(pos * 0.21f) - 0.5f));
    const float n1 = value_noise3(pos * 0.11f);
    const float fade = 1.0f - smoothstep(30.0f, 110.0f, dist);
    // Faded out (fade == 0) both are exactly 0.5: skip the noise.
    const float n2 = fade > 0.0f ? 0.5f + (value_noise3(pos * 0.9f) - 0.5f) * fade : 0.5f;
    const float n3 = fade > 0.0f ? 0.5f + (value_noise3(pos * 3.1f) - 0.5f) * fade : 0.5f; // tufts
    const Vec3 grass = lerp(Vec3{0.05f, 0.14f, 0.02f}, Vec3{0.17f, 0.29f, 0.04f}, n2 * 0.6f + n3 * 0.4f);
    const Vec3 soil = lerp(Vec3{0.30f, 0.15f, 0.06f}, Vec3{0.16f, 0.10f, 0.05f}, n3); // laterite, litter
    Vec3 a = lerp(grass, soil, smoothstep(0.52f, 0.75f, n1 + 0.25f * n2));
    // Limestone cliffs with dark rain streaks and moss on the ledges.
    const float streak = smoothstep(0.45f, 0.85f, value_noise2(pos.x * 0.7f + pos.z * 0.7f, pos.y * 0.08f));
    Vec3 rock = Vec3{0.46f, 0.44f, 0.40f} * (0.75f + 0.35f * n2) * (1.0f - 0.55f * streak);
    rock = lerp(rock, Vec3{0.07f, 0.17f, 0.03f}, smoothstep(0.55f, 0.8f, n2 + 0.5f * (n.y - 0.15f)));
    a = lerp(a, rock, slope_rock);
    // Far away, flat ground stands for the forest roof: crowns of several greens.
    const float r = std::sqrt(pos.x * pos.x + pos.z * pos.z);
    // Steep but not sheer slopes are overgrown too (forest clinging to the karst).
    const float far = smoothstep(m.param[1], m.param[1] + 12.0f, r);
    const float canopy = std::max(far, 1.0f - smoothstep(0.55f, 0.8f, n.y)) * (1.0f - slope_rock);
    if (canopy > 0.0f) {
        const float crowns = value_noise3(pos * 0.32f);
        const float hue = value_noise3(pos * 0.05f + Vec3{9.0f, 0.0f, 0.0f});
        Vec3 leaf = lerp(Vec3{0.04f, 0.14f, 0.025f}, Vec3{0.12f, 0.28f, 0.04f}, hue);
        leaf = leaf * (0.45f + 1.1f * smoothstep(0.2f, 0.8f, crowns));
        a = lerp(a, leaf, canopy);
    }
    // Dark wet mud along the waterline.
    const float wet = 1.0f - smoothstep(m.param[0] + 0.1f, m.param[0] + 1.2f, pos.y);
    a = lerp(a, a * 0.4f + Vec3{0.05f, 0.04f, 0.02f}, wet);
    const Vec3 albedo = a * m.base;
    const float spec_k = m.specular * wet;
    return {albedo * s.light + s.key * (spec_k * s.spec), albedo, n, spec_k};
}

// Bump-mapped ashlar (ShadingModel::kMasonry). The relief is a height field over the face's
// plane: per block a bevelled, chipped border, a slight dome and tilt, and a rough surface; the
// shading normal follows its analytic gradient, so grazing torchlight picks out every joint.
TW_NOINLINE Shaded shade_masonry(const MaterialDesc& m, const Surface& s) {
    const Vec3 pos = s.pos, n = s.n;
    const float dist = s.dist;
    const float ax = std::fabs(n.x), ay = std::fabs(n.y), az = std::fabs(n.z);
    const bool flat = ay > 0.7f; // floors, ceilings, sills
    const i32 axis = flat ? 2 : (ax > az ? 0 : 1);
    // Directions of increasing u and v in the face's plane.
    const Vec3 tu = axis == 0 ? Vec3{0, 0, 1} : Vec3{1, 0, 0};
    const Vec3 tv = flat ? Vec3{0, 0, 1} : Vec3{0, 1, 0};
    const float u = axis == 0 ? pos.z : pos.x;
    const float v = flat ? pos.z : pos.y;
    const bool pave = flat && m.param[2] > 0.0f;
    const float ch = pave ? 0.75f * m.param[2] : m.param[0];
    const float bl0 = pave ? m.param[2] : m.param[1];

    // Rows of random block length and offset.
    const float row = std::floor(v / ch);
    const i32 ri = i32(row);
    const u32 hr = hash3i(ri, 0x3d1, axis);
    const float bl = bl0 * (0.75f + 0.5f * hash_unit(hr));
    const float uu = u / bl + hash_unit(hr >> 7);
    const float col = std::floor(uu);
    const float fu = uu - col, fv = v / ch - row;
    const u32 bh = hash3i(ri, i32(col), axis + 31);
    const u32 bh2 = hash3i(i32(bh & 0xFFFFu), ri, axis + 57);

    // Distance to the block border (world units) and its gradient in (u, v); chipped arrises.
    const float du = std::min(fu, 1.0f - fu) * bl, dv = std::min(fv, 1.0f - fv) * ch;
    const bool along_u = du < dv;
    float e = along_u ? du : dv;
    float egu = along_u ? (fu < 0.5f ? 1.0f : -1.0f) : 0.0f;
    float egv = along_u ? 0.0f : (fv < 0.5f ? 1.0f : -1.0f);
    float cgx, cgy;
    const float chip = value_noise2_grad(u * 11.0f, v * 11.0f, axis + 3, cgx, cgy) - 0.5f;
    e += 0.024f * chip;
    egu += 0.024f * 11.0f * cgx;
    egv += 0.024f * 11.0f * cgy;

    // Relief and fine texture fade out before they would alias (MSAA does not filter them).
    const float fade = 1.0f - smoothstep(14.0f, 45.0f, dist);
    const float jfade = 1.0f - smoothstep(35.0f, 90.0f, dist);
    const float bev = std::clamp(0.2f * std::min(ch, bl), 0.02f, 0.06f);
    const float t = clamp01((e - 0.012f) / bev);
    const float prof = t * t * (3.0f - 2.0f * t); // 0 in the mortar, 1 on the block face
    const float dprof = t > 0.0f && t < 1.0f ? 6.0f * t * (1.0f - t) / bev : 0.0f;

    const float depth = m.rim;
    float gu = depth * dprof * egu, gv = depth * dprof * egv;
    const float cu = 2.0f * fu - 1.0f, cv = 2.0f * fv - 1.0f;
    const float dome = depth * 0.8f * prof;
    gu += dome * (-4.0f * cu / bl) * (1.0f - cv * cv);
    gv += dome * (-4.0f * cv / ch) * (1.0f - cu * cu);
    gu += prof * (hash_unit(bh >> 3) - 0.5f) * 0.1f;
    gv += prof * (hash_unit(bh2 >> 5) - 0.5f) * 0.1f;
    float rgx, rgy, r2x, r2y;
    const float rough = value_noise2_grad(u * 5.0f + 31.7f * hash_unit(bh), v * 5.0f, axis + 5, rgx, rgy);
    value_noise2_grad(u * 19.0f, v * 19.0f, axis + 9, r2x, r2y);
    const float rk = 0.045f + 0.07f * (1.0f - prof); // mortar is rougher
    gu += rk * (rgx + 0.7f * r2x);
    gv += rk * (rgy + 0.7f * r2y);
    const Vec3 nb = normalize(n - (tu * gu + tv * gv) * fade);

    // Albedo: per-block tone and hue, mottling, recessed mortar, soot and damp.
    const float tone = 0.76f + 0.42f * hash_unit(bh);
    const Vec3 hue = lerp(Vec3{1.06f, 0.99f, 0.9f}, Vec3{0.93f, 0.98f, 1.06f}, hash_unit(bh2));
    const float mott = 0.82f + 0.36f * value_noise3(pos * 1.9f);
    const Vec3 stone = m.base * hue * (tone * mott * (0.92f + 0.16f * rough));
    const Vec3 mortar = m.rim_color * (0.8f + 0.4f * rough);
    const float face = 1.0f - (1.0f - prof) * jfade;
    Vec3 albedo = lerp(mortar, stone, face);
    if (m.param[3] > 0.0f && !flat) {
        const float g = value_noise3(pos * 0.35f + Vec3{7.1f, 0.0f, 3.3f});
        const float soot = m.param[3] * smoothstep(4.0f, 11.0f, pos.y + 2.5f * g);
        const float damp = m.param[3] * (1.0f - smoothstep(0.0f, 1.3f, pos.y + 0.6f * g));
        albedo = albedo * ((1.0f - 0.6f * soot) * (1.0f - 0.3f * damp));
    }

    // The geometric face decides whether the key light reaches it at all (its shadow lookup is
    // skipped for faces turned away), the bumped normal how much.
    const float ndl = dot(n, s.key_dir) > 0.0f ? max0(dot(nb, s.key_dir)) : 0.0f;
    const float spec_b = pow64(max0(dot(nb, s.h)));
    const float spec_k = m.specular * face * (0.4f + 0.9f * hash_unit(bh2 >> 9)) * (pave ? 1.6f : 1.0f);
    const float cavity = 0.65f + 0.35f * (1.0f - (1.0f - prof) * fade);
    const Vec3 c = albedo * (s.ambient * cavity + s.key * ndl + s.fill) + s.key * (spec_k * spec_b);
    return {c, albedo, nb, spec_k};
}

// Bark (ShadingModel::kBark): plates and furrows from ridged value noise stretched along y,
// bumping the shading normal (finite differences); moss on the damp side, lichen patches.
TW_NOINLINE Shaded shade_bark(const MaterialDesc& m, const Surface& s) {
    const Vec3 pos = s.pos, n = s.n;
    const float fade = 1.0f - smoothstep(6.0f, 26.0f, s.dist);   // relief
    const float tfade = 1.0f - smoothstep(18.0f, 70.0f, s.dist); // fine tone
    const float f = m.param[0];
    auto plates = [f](Vec3 p) {
        const Vec3 q{p.x * f, p.y * (0.16f * f), p.z * f};
        const float a = value_noise3(q);
        const float b = value_noise3(q * 2.7f + Vec3{4.1f, 1.7f, 9.3f});
        return 0.78f * smoothstep(0.0f, 0.55f, std::fabs(2.0f * a - 1.0f)) + 0.22f * b;
    };
    const float h = plates(pos);
    Vec3 nb = n;
    if (fade > 0.0f) {
        const float e = 0.2f / f;
        const Vec3 g = Vec3{plates(pos + Vec3{e, 0, 0}) - h, plates(pos + Vec3{0, e, 0}) - h,
                            plates(pos + Vec3{0, 0, e}) - h} *
                       (1.0f / e);
        nb = normalize(n - (g - n * dot(n, g)) * (m.param[1] * fade));
    }
    const float hf = 1.0f + (h - 1.0f) * tfade; // relief as seen at this distance
    const float big = value_noise3(pos * 0.7f);
    Vec3 albedo = m.base * ((0.5f + 0.62f * hf) * (0.82f + 0.36f * big));
    // Moss: upward and -z facing bark, low on the trunk and down in the furrows.
    const float fine = value_noise3(pos * 2.1f + Vec3{2.3f, 0.0f, 7.1f});
    const float damp = 0.5f * value_noise3(pos * 0.9f) + 0.25f * fine + 0.22f * n.y - 0.2f * n.z +
                       0.3f * (1.0f - smoothstep(0.0f, 2.0f, pos.y)) + 0.12f * (1.0f - hf);
    const float thr = 1.0f - m.rim;
    const float moss = m.rim > 0.0f ? smoothstep(thr - 0.08f, thr + 0.08f, damp) : 0.0f;
    albedo = lerp(albedo, m.rim_color * (0.7f + 0.6f * fine), moss);
    const float lichen = m.param[2] * smoothstep(0.7f, 0.8f, value_noise3(pos * 3.3f + Vec3{9.0f, 3.0f, 1.0f}));
    albedo = lerp(albedo, Vec3{0.40f, 0.44f, 0.36f}, lichen * (1.0f - moss));
    const float ndl = dot(n, s.key_dir) > 0.0f ? max0(dot(nb, s.key_dir)) : 0.0f;
    const float spec_b = pow64(max0(dot(nb, normalize(s.key_dir + s.v))));
    const float cavity = 0.5f + 0.5f * hf;
    const float spec_k = m.specular * hf * (1.0f - moss);
    const Vec3 c = albedo * (s.ambient * cavity + s.key * ndl + s.fill * cavity) + s.key * (spec_k * spec_b);
    return {c, albedo, nb, spec_k};
}

// The meadow's grass colour at pos, shared by the ground (kMeadow) and the blades on it (kGrass):
// lush and dry patches at two scales plus `fine` (0..1) detail. `litter` is how far pos lies within
// the leaf litter under the tree (param[0] around (param[1], param[2])).
struct MeadowTone {
    Vec3 a;
    float litter;
};
TW_FORCEINLINE MeadowTone meadow_tone(const MaterialDesc& m, Vec3 pos, float fine) {
    const float big = value_noise3(pos * 0.035f);
    const float mid = value_noise3(pos * 0.31f + Vec3{3.7f, 0.0f, 1.1f});
    Vec3 a =
        lerp(Vec3{0.05f, 0.095f, 0.022f}, Vec3{0.14f, 0.19f, 0.05f}, 0.45f * mid + 0.3f * big + 0.25f * fine);
    a = lerp(a, Vec3{0.27f, 0.24f, 0.10f}, 0.65f * smoothstep(0.55f, 0.85f, big + 0.25f * mid)); // dry grass
    const float dx = pos.x - m.param[1], dz = pos.z - m.param[2];
    const float r = std::sqrt(dx * dx + dz * dz) + 1.8f * (mid - 0.5f);
    return {a, 1.0f - smoothstep(0.25f * m.param[0], m.param[0], r)};
}

// Meadow grass (ShadingModel::kMeadow): lush and dry patches at several scales, wildflowers near
// the eye, leaf litter under the tree.
TW_NOINLINE Shaded shade_meadow(const MaterialDesc& m, const Surface& s) {
    const Vec3 pos = s.pos, n = s.n;
    const float fade = 1.0f - smoothstep(25.0f, 90.0f, s.dist);
    const float fine = 0.5f + (value_noise3(pos * 2.9f) - 0.5f) * fade;
    const MeadowTone t = meadow_tone(m, pos, fine);
    Vec3 a = lerp(t.a, t.a * Vec3{0.8f, 0.72f, 0.6f}, 1.0f - smoothstep(0.75f, 0.9f, n.y)); // banks
    // Under the tree: trampled, shaded grass and last year's leaves.
    const float litter = t.litter;
    a = lerp(a, lerp(Vec3{0.13f, 0.09f, 0.045f}, Vec3{0.07f, 0.1f, 0.03f}, fine), 0.7f * litter);
    // Wildflowers: white and yellow specks.
    const float ffade = m.param[3] * (1.0f - smoothstep(6.0f, 22.0f, s.dist)) * (1.0f - litter);
    if (ffade > 0.0f) {
        const float f = smoothstep(0.86f, 0.9f, value_noise3(pos * 13.0f)) * ffade;
        const Vec3 petal = value_noise3(pos * 0.6f + Vec3{9.0f, 0.0f, 0.0f}) > 0.5f ? Vec3{0.75f, 0.72f, 0.62f}
                                                                               : Vec3{0.7f, 0.55f, 0.08f};
        a = lerp(a, petal, f);
    }
    const Vec3 albedo = a * m.base;
    return {albedo * s.light + s.key * (m.specular * s.spec), albedo, n, m.specular};
}

// Forest floor (ShadingModel::kForestFloor): `mask` = the texture's (trail, bank, unused).
TW_NOINLINE Shaded shade_forest_floor(const MaterialDesc& m, const Surface& s, Vec3 mask) {
    const Vec3 pos = s.pos, n = s.n;
    const float fade = 1.0f - smoothstep(18.0f, 70.0f, s.dist); // fine detail fades before it aliases
    const float fine = value_noise3(pos * 2.3f), mid = value_noise3(pos * 0.45f + Vec3{5.1f, 0.0f, 2.3f});
    const float big = value_noise3(pos * 0.07f);
    const float trail = std::clamp(mask.x, 0.0f, 1.0f), bank = std::clamp(mask.y, 0.0f, 1.0f);
    // Needle litter: rusty brown, darker in hollows, with fallen twigs as fine streaks.
    Vec3 a = lerp(Vec3{0.075f, 0.05f, 0.03f}, Vec3{0.15f, 0.095f, 0.05f},
                  0.35f + 0.4f * mid + 0.25f * (fine - 0.5f) * fade);
    // Moss: patches everywhere, thick on the trail's banks and on steep ground.
    const float steep = 1.0f - smoothstep(0.7f, 0.95f, n.y);
    const float moss = std::clamp(0.85f * smoothstep(0.55f, 0.8f, 0.7f * big + 0.3f * mid) + 0.9f * bank * (0.6f + 0.4f * mid) +
                                      0.5f * steep,
                                  0.0f, 1.0f);
    const Vec3 moss_c = lerp(Vec3{0.035f, 0.075f, 0.015f}, Vec3{0.08f, 0.14f, 0.025f}, 0.5f + 0.5f * (fine - 0.5f) * fade + 0.3f * (mid - 0.5f));
    a = lerp(a, moss_c, moss);
    // The trail: dark, damp soil with stones showing through.
    // Small stones, matte; roots and pebbles fade into the soil with distance.
    const float stone = smoothstep(0.72f, 0.8f, value_noise3(pos * 6.0f + Vec3{1.7f, 0.0f, 8.2f})) * (0.3f + 0.7f * fade);
    const Vec3 soil = lerp(Vec3{0.075f, 0.055f, 0.038f}, Vec3{0.11f, 0.08f, 0.052f}, 0.3f + 0.7f * fine * fade);
    const Vec3 ground = lerp(soil, Vec3{0.12f, 0.105f, 0.085f} * (0.8f + 0.4f * mid), stone);
    a = lerp(a, ground, trail);
    const Vec3 albedo = a * m.base;
    const float spec_k = m.specular * (1.0f + 3.0f * trail * (1.0f - stone)); // damp soil gleams
    return {albedo * s.light + s.key * (spec_k * s.spec), albedo, n, spec_k};
}

// Boulder (ShadingModel::kBoulder).
TW_NOINLINE Shaded shade_boulder(const MaterialDesc& m, const Surface& s) {
    const Vec3 pos = s.pos, n = s.n;
    const float fade = 1.0f - smoothstep(15.0f, 60.0f, s.dist);
    const float fine = value_noise3(pos * 3.1f), mid = value_noise3(pos * 0.9f + Vec3{2.0f, 7.0f, 1.0f});
    Vec3 a = m.base * (0.75f + 0.35f * mid + 0.2f * (fine - 0.5f) * fade);
    // Lichen: broad pale crusts, ragged at the edge, and small spots within and around them.
    const float crust = value_noise3(pos * 0.85f + Vec3{3.0f, 5.0f, 7.0f}) + 0.25f * (fine - 0.5f);
    const float spots = smoothstep(0.7f, 0.78f, value_noise3(pos * 5.3f + Vec3{9.0f, 1.0f, 4.0f})) * fade;
    const float lichen = std::max(smoothstep(0.45f, 0.7f, crust), spots);
    a = lerp(a, Vec3{0.34f, 0.35f, 0.29f} * (0.75f + 0.5f * fine * fade + 0.25f * (1.0f - fade)), 0.6f * lichen);
    // Moss: patches on the flatter tops, ragged, thinning down the flanks.
    const float patch = value_noise3(pos * 0.55f + Vec3{1.0f, 9.0f, 3.0f});
    const float moss = smoothstep(0.45f, 0.75f, n.y + 0.55f * (patch - 0.5f) + 0.2f * (fine - 0.5f)) * m.rim;
    a = lerp(a, m.rim_color * (0.75f + 0.5f * fine), moss);
    const float spec_k = m.specular * (1.0f - moss);
    // Rough, grainy granite: the shading normal tilted by the gradient of a little relief (central
    // differences), fading with distance before it would alias; moss smooths it.
    Vec3 nb = n;
    const float relief = 0.35f * fade * (1.0f - 0.6f * moss);
    if (relief > 0.0f) {
        auto h = [&](Vec3 p) { return 0.65f * value_noise3(p * 2.2f) + 0.35f * value_noise3(p * 7.0f); };
        const float e = 0.04f;
        const Vec3 g{h(pos + Vec3{e, 0, 0}) - h(pos - Vec3{e, 0, 0}), h(pos + Vec3{0, e, 0}) - h(pos - Vec3{0, e, 0}),
                     h(pos + Vec3{0, 0, e}) - h(pos - Vec3{0, 0, e})};
        const Vec3 gt = (g - n * dot(g, n)) * (1.0f / (2.0f * e));
        nb = normalize(n - gt * relief);
    }
    const Vec3 lit = s.ambient + s.key * max0(dot(nb, s.key_dir)) + s.fill;
    return {a * lit + s.key * (spec_k * s.spec), a, nb, spec_k};
}

// Grass blades (ShadingModel::kGrass), two-sided, so n faces the eye: shade with the sky-side
// normal instead, so a blade seen from behind is not lit like the underside of the ground.
TW_NOINLINE Shaded shade_grass(const MaterialDesc& m, const PointConsts& pc, const Surface& s) {
    const Vec3 pos = s.pos, v = s.v, key_dir = s.key_dir;
    const Vec3 n = s.n.y < 0.0f ? -s.n : s.n;
    // Blade-to-blade tone (mostly across, little along a blade), faded before it would alias.
    const float fade = 1.0f - smoothstep(12.0f, 40.0f, s.dist);
    const float blade = 0.5f + (value_noise3(Vec3{pos.x * 9.0f, pos.y * 1.5f, pos.z * 9.0f}) - 0.5f) * fade;
    const MeadowTone t = meadow_tone(m, pos, blade);
    // Clumps: some stands darker and denser-looking, some paler.
    const float clump = value_noise3(pos * 0.75f + Vec3{11.0f, 0.0f, 7.0f});
    Vec3 a = t.a * ((0.8f + 0.45f * blade) * (0.7f + 0.6f * clump));
    a = lerp(a, Vec3{0.2f, 0.16f, 0.07f}, 0.5f * t.litter); // drier, sparser under the tree
    const Vec3 albedo = a * m.base;
    const Vec3 amb = lerp(pc.amb_ground, pc.amb_sky, n.y * 0.5f + 0.5f) * s.ao;
    const float wrap = max0((dot(n, key_dir) + 0.5f) * (1.0f / 1.5f));
    Vec3 c = albedo * (amb + s.key * wrap + s.fill);
    // Looking towards the sun, light comes through the blades: the meadow glows yellow-green.
    float toward = max0(-dot(v, key_dir));
    toward *= toward;
    c += s.key * albedo * Vec3{1.25f, 1.45f, 0.5f} * (m.param[3] * (0.12f + toward * toward));
    const float spec_k = m.specular * (1.0f - t.litter);
    c += s.key * (spec_k * s.spec);
    // Far off only the blades' mean colour counts: turn into the ground's own shading (as
    // kMeadow, facing up), so where the scene shrinks the grass into the ground there is no seam.
    const float far = smoothstep(26.0f, 50.0f, s.dist);
    if (far > 0.0f) {
        const Vec3 ag = lerp(t.a, Vec3{0.1f, 0.095f, 0.038f}, 0.7f * t.litter) * m.base;
        const Vec3 cg = ag * (pc.amb_sky * s.ao + s.key * max0(key_dir.y) + s.fill);
        c = lerp(c, cg, far);
    }
    return {c, albedo, n, spec_k};
}

// Wood grain along a world axis (ShadingModel::kWood), optionally in planks.
TW_NOINLINE Shaded shade_wood(const MaterialDesc& m, const Surface& s) {
    const Vec3 pos = s.pos, n = s.n;
    const i32 axis = i32(m.param[0]);
    const float along = axis == 0 ? pos.x : (axis == 1 ? pos.y : pos.z);
    const float a = axis == 0 ? pos.y : pos.x;
    const float b = axis == 2 ? pos.y : pos.z;
    const float fade = 1.0f - smoothstep(8.0f, 30.0f, s.dist);
    const float f = m.param[1];
    const float g = value_noise2(along * 0.45f, (a + 0.73f * b) * f);
    const float g2 = value_noise2(along * 2.3f + 7.0f, (0.6f * a + b) * f * 3.1f);
    float tone = 0.66f + 0.5f * g + 0.35f * (g2 - 0.5f) * fade;
    float seam = 0.0f;
    if (m.param[2] > 0.0f) {
        // Planks across the in-plane coordinate perpendicular to the grain.
        const float na = axis == 0 ? std::fabs(n.y) : std::fabs(n.x);
        const float nbc = axis == 2 ? std::fabs(n.y) : std::fabs(n.z);
        const float pc = (na < nbc ? a : b) / m.param[2];
        const float pi = std::floor(pc), fp = pc - pi;
        const float gap = std::min(fp, 1.0f - fp) * m.param[2];
        seam = (1.0f - smoothstep(0.004f, 0.012f + s.dist * 0.0012f, gap)) *
               (1.0f - smoothstep(25.0f, 60.0f, s.dist));
        tone *= 0.8f + 0.4f * hash_unit(hash3i(i32(pi), axis, 401));
    }
    const Vec3 albedo = m.base * (tone * (1.0f - 0.75f * seam));
    const float spec_k = m.specular * (1.0f - seam);
    return {albedo * s.light + s.key * (spec_k * s.spec), albedo, n, spec_k};
}

// Polished metal (ShadingModel::kPolished): Schlick fresnel over a mirrored, horizon-weighted
// surround plus sharp highlights of the key and point lights. Includes the point lights.
TW_NOINLINE Vec3 shade_polished(const MaterialDesc& m, const ShadeFrame& f, u32 mask, const Surface& s) {
    const Lighting& L = f.lighting;
    const Vec3 n = s.n, v = s.v;
    const float k = 1.0f - max0(dot(n, v));
    const float k2 = k * k;
    const Vec3 fres = m.base + (Vec3{1.0f, 1.0f, 1.0f} - m.base) * (k2 * k2 * k);
    // The mirrored surroundings: a bright band around the horizon (lit walls) broken into patches
    // by noise over the reflection direction, so features slide across curved plate as it turns;
    // a dim floor below and a dark roof above.
    const Vec3 r = n * (2.0f * dot(n, v)) - v;
    const float horizon = 1.0f - std::fabs(r.y);
    const float h2 = horizon * horizon;
    const float patches = smoothstep(0.3f, 0.75f, value_noise3(r * 2.6f + Vec3{5.0f, 1.0f, 3.0f}));
    const float floor_k = r.y < 0.0f ? 0.12f : 0.02f;
    const Vec3 env = m.rim_color * (m.rim * s.ao * (floor_k + 1.3f * h2 * h2 * patches)) + s.ambient;
    auto lobes = [&](Vec3 h) { // h: half vector
        const float x = max0(dot(n, h));
        const float x64 = pow64(x);
        const float x2 = x * x, x4 = x2 * x2, x8 = x4 * x4, x16 = x8 * x8;
        return (x64 * x64) * (x64 * x64) + 0.12f * (x16 * x16); // ^256 mirror image, ^32 glare
    };
    Vec3 hl = dot(n, s.key_dir) > 0.0f ? s.key * lobes(s.h) : Vec3{};
    for (; mask; mask &= mask - 1) {
        const u32 i = u32(std::countr_zero(mask));
        const PointLight& pl = L.points[i];
        PointSample p;
        if (!sample_point_light(pl, s.pos, p) || !(dot(n, p.l) > 0.0f)) continue;
        float w = p.atten;
        if (f.shadow.point_depth[i])
            w *= point_visibility(f.shadow, f.shadow.point_depth[i], -p.d, p.d2 * p.inv_dist, n);
        hl += pl.color * (w * lobes(normalize(p.l + v)));
    }
    return fres * (env + hl * m.specular) + m.base * (s.light * 0.04f);
}

// Flame (ShadingModel::kFlame): unlit, rising turbulence, hot core facing the eye.
TW_NOINLINE Vec3 shade_flame(const MaterialDesc& m, const Surface& s, float time) {
    const float ndv = max0(dot(s.n, s.v));
    const Vec3 q = s.pos * 9.0f + Vec3{0.0f, -time * 7.0f, 0.0f};
    const float turb = 0.6f * value_noise3(q) + 0.4f * value_noise3(q * 2.3f + Vec3{3.0f, -time * 5.0f, 0.0f});
    const float core = smoothstep(0.25f, 1.0f, ndv) * (0.45f + 0.55f * turb);
    const Vec3 col = lerp(m.rim_color, m.base, core);
    const float c2 = core * core;
    const Vec3 c =
        col * (m.param[0] * (0.3f + 0.9f * turb)) + Vec3{1.0f, 0.9f, 0.7f} * (m.param[1] * c2 * c2);
    // Blended additively, the edges thin out to nothing: a flame without a hard silhouette.
    if (m.blend == Blend::kAdditive) return c * smoothstep(0.0f, 0.55f, ndv * (0.75f + 0.5f * turb));
    return c;
}

// Glass (ShadingModel::kGlass): Schlick fresnel reflection of the sky (or uniform surroundings),
// sharp highlights, light scattered by hazy glass from either side, optional leaded stained-glass
// quarries. `n` faces the eye. Includes the point lights. Returns emitted light and transmittance.
// Stained glass (kGlass with param[1] > 0): diamond quarries in the plane of the dominant normal
// axis, lead between them. The pane's tint and how much lead covers the point, with the cames'
// edges widened to `footprint` (world units) before they would alias. Plain glass: base, no lead.
struct StainedGlass {
    Vec3 tint;
    float lead;
};
TW_FORCEINLINE StainedGlass stained_glass(const MaterialDesc& m, Vec3 pos, Vec3 n, float footprint) {
    if (!(m.param[1] > 0.0f)) return {m.base, 0.0f};
    const float ax = std::fabs(n.x), ay = std::fabs(n.y), az = std::fabs(n.z);
    const float u = ax >= ay && ax >= az ? pos.z : pos.x;
    const float w = ax >= ay && ax >= az ? pos.y : (az >= ay ? pos.y : pos.z);
    const float size = m.param[1];
    const float a = (u + w) / size, b = (u - w) / size;
    const float fa = fract(a), fb = fract(b);
    // World distance to the nearest came centre line (a, b change by sqrt(2) / size per unit).
    const float edge = std::min(std::min(fa, 1.0f - fa), std::min(fb, 1.0f - fb)) * size * 0.70710678f;
    constexpr float kCame = 0.011f; // half width
    const float lead = 1.0f - smoothstep(kCame - footprint, kCame + footprint, edge);
    const u32 h = hash3i(i32(std::floor(a)), i32(std::floor(b)), 9173);
    constexpr Vec3 kJewels[5] = {{0.78f, 0.07f, 0.05f},
                                 {0.08f, 0.2f, 0.82f},
                                 {0.92f, 0.62f, 0.1f},
                                 {0.1f, 0.58f, 0.2f},
                                 {0.5f, 0.12f, 0.62f}};
    return {lerp(m.base, kJewels[h % 5u], m.param[3]) * (0.8f + 0.2f * hash_unit(h >> 8)), lead};
}

struct GlassShaded {
    Vec3 c, transmit;
};
TW_NOINLINE GlassShaded shade_glass(const MaterialDesc& m, const ShadeFrame& f, u32 mask, const Surface& s) {
    const Lighting& L = f.lighting;
    const Vec3 n = s.n, v = s.v, pos = s.pos;
    const float ndv = max0(dot(n, v));
    const float k = 1.0f - ndv;
    const float k2 = k * k;
    const float fres = m.param[0] + (1.0f - m.param[0]) * (k2 * k2 * k);
    Vec3 env;
    if (m.rim > 0.0f) {
        env = m.rim_color * m.rim;
    } else {
        Vec3 r = n * (2.0f * dot(n, v)) - v;
        r.y = std::fabs(r.y);
        env = sky_color(f, normalize(r), s.key_dir);
    }

    const StainedGlass sg = stained_glass(m, pos, n, s.dist * 2.0f * f.tan_half_fovy / float(f.height));
    const Vec3 tint = sg.tint;
    const float lead = sg.lead;

    // Light reaching the surface: from both sides for the scattering glass, the eye's side only
    // for highlights and for the lead.
    const float ndl = dot(n, s.key_dir);
    const Vec3 base_light = s.ambient + s.fill;
    Vec3 both = base_light + s.key * std::fabs(ndl);
    Vec3 front = base_light + s.key * max0(ndl);
    const float s2 = s.spec * s.spec; // ^128
    Vec3 hl = ndl > 0.0f ? s.key * s2 : Vec3{};
    for (; mask; mask &= mask - 1) {
        const u32 i = u32(std::countr_zero(mask));
        const PointLight& pl = L.points[i];
        PointSample p;
        if (!sample_point_light(pl, pos, p)) continue;
        const float nl = dot(n, p.l);
        float atten = p.atten;
        if (f.shadow.point_depth[i])
            atten *= point_visibility(f.shadow, f.shadow.point_depth[i], -p.d, p.d2 * p.inv_dist,
                                      nl >= 0.0f ? n : -n);
        if (atten == 0.0f) continue;
        both += pl.color * (atten * std::fabs(nl));
        if (nl > 0.0f) {
            front += pl.color * (atten * nl);
            const float x64 = pow64(max0(dot(n, normalize(p.l + v))));
            hl += pl.color * (atten * x64 * x64);
        }
    }

    const float haze = m.param[2];
    const Vec3 pane = env * fres + hl * m.specular + tint * both * (haze * (1.0f - fres));
    const Vec3 pane_t = tint * ((1.0f - fres) * (1.0f - haze));
    const Vec3 lead_c = Vec3{0.045f, 0.045f, 0.05f} * front + hl * (0.15f * m.specular);
    return {lerp(pane, lead_c, lead), pane_t * (1.0f - lead)};
}

// What the sea does at an opaque point (Lighting::sea), for the materials that show it.
struct SeaAt {
    float depth = 0.0f;             // water above the point; > 0: under water
    float ox = 0.0f, oz = 0.0f;     // refraction: patterns on the point show from (x + ox, z + oz)
    float wet = 0.0f, shine = 0.0f; // beach: soaked sand, and a film of water draining from it
};

// World size of a pixel at distance `dist` from the eye.
TW_FORCEINLINE float pixel_footprint(const ShadeFrame& f, float dist) {
    return dist * 2.0f * f.tan_half_fovy / float(f.height);
}

// Mirror of the sky in a water surface of normal n seen from v, for reflections off the sea and
// off wet sand (the reflected ray is kept above the horizon).
TW_FORCEINLINE Vec3 sky_mirror(const ShadeFrame& f, Vec3 n, Vec3 v, Vec3 key_dir) {
    Vec3 r = n * (2.0f * dot(n, v)) - v;
    r.y = std::fabs(r.y);
    return sky_color(f, normalize(r), key_dir);
}

// kCoast: sand from the dunes down to the seabed, seagrass meadows under water, scrub and rock
// on the hills. Patterns are looked up where the water's refraction shows them (sea.ox, oz).
TW_NOINLINE Shaded shade_coast(const MaterialDesc& m, const ShadeFrame& f, const Surface& s,
                               const SeaAt& sea) {
    const Vec3 n = s.n;
    const Vec3 p{s.pos.x + sea.ox, s.pos.y, s.pos.z + sea.oz};
    const float fp = pixel_footprint(f, s.dist);
    const bool under = sea.depth > 0.0f;
    const float tone = value_noise2(p.x * 0.045f, p.z * 0.045f);
    const float tone2 = value_noise2(p.x * 0.43f + 7.0f, p.z * 0.43f);
    const float gfade = 1.0f - smoothstep(0.003f, 0.015f, fp); // sand grain, near the eye only
    float grain = 0.0f;
    if (gfade > 0.0f) {
        grain = (value_noise2(p.x * 70.0f, p.z * 70.0f) - 0.5f) * 0.6f +
                (value_noise2(p.x * 23.0f, p.z * 23.0f) - 0.5f) * 0.4f;
        // Specks: dark mineral grains and bits of shell.
        const float sp = value_noise2(p.x * 160.0f, p.z * 160.0f);
        grain += (smoothstep(0.86f, 0.93f, sp) * 0.9f - smoothstep(0.1f, 0.03f, sp) * 0.6f);
        grain *= gfade;
    }
    const Vec3 sand = m.base * (0.84f + 0.2f * tone + 0.08f * tone2 + 0.16f * grain);
    const float wet = under ? 1.0f : sea.wet;
    Vec3 a = lerp(sand, sand * Vec3{0.6f, 0.56f, 0.5f}, wet);
    Vec3 nn = n;
    // Dry sand is trodden and wind-blown: dimples and soft ridges that tilt the normal near the
    // eye; the swash smooths it.
    const float relief =
        (1.0f - wet) * (1.0f - smoothstep(0.004f, 0.02f, fp)) * smoothstep(0.85f, 0.95f, n.y);
    if (!under && relief > 0.0f) {
        float g1x, g1z, g2x, g2z;
        value_noise2_grad(p.x * 2.6f, p.z * 2.6f, 41, g1x, g1z);
        value_noise2_grad(p.x * 7.5f, p.z * 7.5f, 42, g2x, g2z);
        const float bx = (g1x * 2.6f * 0.035f + g2x * 7.5f * 0.008f) * relief;
        const float bz = (g1z * 2.6f * 0.035f + g2z * 7.5f * 0.008f) * relief;
        nn = normalize(Vec3{n.x - bx, n.y, n.z - bz});
    }
    float spec_k = m.specular * (1.0f + 1.5f * wet);

    if (under) {
        // Ripple marks the waves leave in the sand: crests along angle param[3], ~11 cm apart and
        // wandering, a little asymmetric; they tilt the normal and darker grains fill the troughs.
        const float rfade = (1.0f - smoothstep(0.008f, 0.03f, fp)) * smoothstep(0.03f, 0.3f, sea.depth) *
                            (1.0f - smoothstep(3.0f, 7.0f, sea.depth));
        if (rfade > 0.0f) {
            float sa, ca;
            fast_sincos(m.param[3], sa, ca);
            const float along = p.x * ca + p.z * sa, across = -p.x * sa + p.z * ca;
            const float wander = value_noise2(along * 0.6f, across * 0.25f + 3.0f);
            float sn, cs, s2, c2;
            const float ph = across * (kTwoPi / 0.11f) + wander * 9.0f;
            fast_sincos(ph, sn, cs);
            fast_sincos(2.0f * ph, s2, c2);
            const float sl = (0.13f * cs + 0.05f * c2) * rfade * (0.4f + 0.6f * tone2);
            nn = normalize(Vec3{n.x + sl * sa, n.y, n.z - sl * ca});
            a = a * (1.0f - 0.07f * rfade * (0.5f - 0.5f * sn));
        }
        // Seagrass meadows: dark, matted leaves in a meandering bank from depth param[0] about
        // two metres down, broken into patches; clean sand again beyond it.
        const float wander = 1.6f * (fbm2(p.x * 0.004f, p.z * 0.004f + 3.0f) - 0.5f);
        const float d = sea.depth + wander;
        const float deep = smoothstep(m.param[0] - 0.3f, m.param[0] + 0.4f, d) *
                           (1.0f - smoothstep(m.param[0] + 1.6f, m.param[0] + 2.6f, d));
        if (deep > 0.0f) {
            const float patch = fbm2(p.x * 0.011f + 0.3f * tone, p.z * 0.02f - 0.2f * tone2);
            const float thr = 1.0f - m.param[1];
            const float cover = smoothstep(thr - 0.035f, thr + 0.035f, patch) * deep;
            const float blades = 0.7f + 0.6f * value_noise2(p.x * 2.3f, p.z * 2.3f + 11.0f);
            const Vec3 grass = Vec3{0.030f, 0.052f, 0.026f} * blades;
            a = lerp(a, grass, cover);
            spec_k *= 1.0f - cover;
            nn = normalize(lerp(nn, n, cover));
        }
    }
    // Hills: Mediterranean scrub in dark and lighter blotches, rock on the steep parts.
    if (s.pos.y > m.param[2] - 2.0f) {
        const float hill = smoothstep(m.param[2] - 1.0f, m.param[2] + 2.5f, s.pos.y + 4.0f * (tone - 0.5f));
        const float rock = 1.0f - smoothstep(0.55f, 0.82f, n.y + 0.2f * (tone2 - 0.5f));
        const float blot = fbm2(p.x * 0.05f, p.z * 0.05f);
        const Vec3 scrub = m.rim_color * (0.55f + 0.9f * blot) * (0.85f + 0.3f * tone2);
        const Vec3 stone = Vec3{0.40f, 0.35f, 0.29f} * (0.8f + 0.4f * tone2);
        a = lerp(a, lerp(scrub, stone, rock), hill);
        spec_k *= 1.0f - hill;
    }

    const float ndl = max0(dot(nn, s.key_dir));
    const float sp = ndl > 0.0f ? pow64(max0(dot(nn, s.h))) : 0.0f;
    Vec3 c = a * (s.ambient + s.key * ndl + s.fill) + s.key * (spec_k * sp);
    if (!under && sea.shine > 0.0f) {
        // A film of water on the sand mirrors the sky.
        const float k = 1.0f - max0(dot(n, s.v));
        const float fres = (0.02f + 0.98f * (k * k) * (k * k) * k) * sea.shine;
        c = c * (1.0f - fres) + sky_mirror(f, n, s.v, s.key_dir) * fres + s.key * (sea.shine * 2.0f * s.spec);
    }
    return {c, a, nn, spec_k};
}

struct SeaShaded {
    Vec3 c, transmit;
};
// kSea: the surface of Lighting::sea at s.pos (see ShadingModel::kSea).
TW_NOINLINE SeaShaded shade_lip(const MaterialDesc& m, const ShadeFrame& f, const Surface& s, float foam);

// `out`: the evaluated surface, for sharing with the seabed shaded under this water fragment
// (see sea_underwater).
TW_NOINLINE SeaShaded shade_sea(const MaterialDesc& m, const ShadeFrame& f, const Surface& s,
                                float lip_foam, SeaSurface* out = nullptr) {
    if (m.param[0] > 0.0f) return shade_lip(m, f, s, lip_foam);
    const SeaModel& sea = *f.lighting.sea;
    const Vec3 v = s.v;
    // Seen at a grazing angle a pixel spans far more water along the view: filter for that.
    const float fp = pixel_footprint(f, s.dist);
    const float fpe = fp / std::sqrt(std::max(std::fabs(v.y), 0.02f));
    const SeaSurface w = sea_surface(sea, s.pos.x, s.pos.z, f.lighting.time, fpe, true,
                                     std::numeric_limits<float>::quiet_NaN());
    if (out) *out = w;
    Vec3 n = normalize(Vec3{-w.gx, 1.0f, -w.gz});
    float ndv = dot(n, v);
    if (ndv < 0.05f) { // a filtered wave face turned from the eye: bend it back
        n = normalize(n + v * (0.05f - ndv));
        ndv = dot(n, v);
    }
    // Mirror of the sky. Where waves are filtered away, the facets the eye sees lean towards it
    // (it sees more of the faces turned to it): they reflect higher, deeper sky with less
    // fresnel, so the far sea stays darker than the sky above the horizon.
    Vec3 nr = n;
    const float hv2 = v.x * v.x + v.z * v.z;
    if (hv2 > 1e-8f) {
        const float lean = std::sqrt(w.variance) * 1.2f / std::sqrt(hv2);
        nr = normalize(n + Vec3{v.x * lean, 0.0f, v.z * lean});
    }
    const float ndr = max0(dot(nr, v));
    const float k = 1.0f - ndr;
    const float fres = 0.02f + 0.98f * (k * k) * (k * k) * k;
    const Vec3 env = sky_mirror(f, nr, v, s.key_dir);

    // Sun glint: Beckmann lobe whose width holds the slope variance of the ripples filtered away
    // (a glittering path far off, single sparkles near the eye), plus the sun's own size.
    Vec3 glint{};
    const float ndl = dot(n, s.key_dir);
    if (ndl > 0.0f) {
        const Vec3 h = normalize(s.key_dir + v);
        const float ndh = dot(n, h);
        if (ndh > 0.0f) {
            const float m2 = 2.0f * w.variance + 0.0008f;
            const float c2 = ndh * ndh;
            const float d = std::exp(-(1.0f - c2) / (c2 * m2)) / (kPi * m2 * c2 * c2);
            const float kh = 1.0f - max0(dot(h, v));
            const float fh = 0.02f + 0.98f * (kh * kh) * (kh * kh) * kh;
            glint = s.key * std::min(fh * d * kPi / (4.0f * ndv), 60.0f);
        }
    }
    // Light through thin crests: sunlight scattered inside the raised water, tinted by it.
    const Vec3 ext = sea.absorption + sea.scattering;
    const Vec3 water_tint{sea.scattering.x / ext.x, sea.scattering.y / ext.y, sea.scattering.z / ext.z};
    const float through = 0.35f + 0.65f * max0(-dot(v, s.key_dir));
    const Vec3 sss = s.key * water_tint * (w.crest * 0.6f * through);

    Vec3 c = env * fres + glint * m.specular + sss * (1.0f - fres);
    float tr = 1.0f - fres;
    // Water too deep to show its bottom is opaque: the light its column scatters up.
    const float abyss = smoothstep(0.6f * sea.see_depth, sea.see_depth, w.depth);
    if (abyss > 0.0f) {
        const Lighting& L = f.lighting;
        const Vec3 sky = (L.sky_zenith * 0.6f + L.sky_horizon * 0.4f) * L.ambient_scale;
        c += sea_deep_colour(sea, v, s.key_dir, L.key_color, sky) * (tr * abyss);
        tr *= 1.0f - abyss;
    }
    if (w.foam > 0.003f) {
        // Whitewater: a lace of bubbles whose holes close as the cover grows; far off, only the cover.
        // Thin foam is a veil of bubbles that light passes through; only dense foam is opaque.
        const float cover = std::min(w.foam, 1.0f);
        // A pixel wider than the lace's finest cells filters the pattern out: the fade to the plain
        // cover is complete, so the (expensive) cellular noise would only be blended away.
        float alpha = cover * 0.7f;
        if (fp < 0.12f) {
            const float lace = sea_foam_lace(w.fx, w.fz);
            const float sharp = smoothstep(1.0f - cover, 1.0f - cover + 0.4f, lace) * (0.3f + 0.7f * cover);
            alpha = sharp + (cover * 0.7f - sharp) * smoothstep(0.02f, 0.12f, fp);
        }
        const float lit = 0.55f + 0.45f * max0(ndl);
        const Vec3 foam = sea.foam_albedo * (s.ambient * 1.3f + s.key * lit + s.fill);
        c = lerp(c, foam, alpha);
        tr *= 1.0f - alpha;
    }
    return {c, Vec3{tr, tr, tr}};
}

// kSea with param[0] > 0: a breaker's lip (sea_breaker_lips), a thin sheet of water thrown over
// the wave. Its own normal (two-sided, facing the eye); it mirrors the sky, lets light through
// tinted by the water over its thickness, and glows with the sunlight scattered inside it,
// strongly when the sun is behind it (the turquoise of a curling wave); `foam` whitens its edge
// and all of it as it collapses.
TW_NOINLINE SeaShaded shade_lip(const MaterialDesc& m, const ShadeFrame& f, const Surface& s, float foam) {
    const SeaModel& sea = *f.lighting.sea;
    const Lighting& L = f.lighting;
    const Vec3 n = s.n, v = s.v;
    const float ndv = max0(dot(n, v));
    const float k = 1.0f - ndv;
    const float fres = 0.02f + 0.98f * (k * k) * (k * k) * k;
    const Vec3 env = sky_mirror(f, n, v, s.key_dir);
    const float ndl = dot(n, s.key_dir);
    Vec3 glint{};
    if (ndl > 0.0f) {
        const Vec3 h = normalize(s.key_dir + v);
        const float ndh = max0(dot(n, h));
        const float x = pow64(ndh);
        glint = s.key * (x * x * 0.5f);
    }
    // Light through the sheet: tinted by its thickness along the view (~m.param[1] metres thick).
    const Vec3 ext = sea.absorption + sea.scattering;
    const float path = m.param[1] / std::max(ndv, 0.25f);
    const Vec3 through{std::exp(-ext.x * path * 6.0f), std::exp(-ext.y * path * 6.0f),
                       std::exp(-ext.z * path * 6.0f)};
    const Vec3 tint{sea.scattering.x / ext.x, sea.scattering.y / ext.y, sea.scattering.z / ext.z};
    const float back = max0(-dot(v, s.key_dir));
    const Vec3 sky = (L.sky_zenith * 0.6f + L.sky_horizon * 0.4f) * L.ambient_scale;
    const Vec3 glow = (s.key * (0.35f + 1.6f * back * back) + sky * 0.8f) * tint * (1.0f - through.y);
    Vec3 c = env * fres + glint * m.specular + glow * (1.0f - fres);
    Vec3 tr = through * (1.0f - fres);
    if (foam > 0.003f) {
        const float lace = sea_foam_lace(s.pos.x + 0.6f * s.pos.y, s.pos.z - 0.6f * s.pos.y);
        const float alpha = smoothstep(1.0f - foam, 1.0f - foam + 0.35f, lace) * (0.4f + 0.6f * foam);
        const Vec3 white = sea.foam_albedo * (s.ambient * 1.3f + s.key * (0.6f + 0.4f * max0(ndl)) + s.fill);
        c = lerp(c, white, alpha);
        tr = tr * (1.0f - alpha);
    }
    return {c, tr};
}

// atan2 from a minimax polynomial on [0, 1] (error ~1e-5 rad) and octant folding: plain float
// arithmetic, several times cheaper than std::atan2, accurate enough for the halos below.
TW_FORCEINLINE float fast_atan2(float y, float x) {
    const float ax = std::fabs(x), ay = std::fabs(y);
    const bool steep = ay > ax;
    const float z = (steep ? ax : ay) / std::max(steep ? ay : ax, 1e-30f);
    const float z2 = z * z;
    float a = z * (0.99997726f + z2 * (-0.33262347f + z2 * (0.19354346f + z2 * (-0.11643287f +
                                                                              z2 * (0.05265332f - 0.0117212f * z2)))));
    a = steep ? 0.5f * kPi - a : a;
    a = x < 0.0f ? kPi - a : a;
    return y < 0.0f ? -a : a;
}

// Light of the point lights scattered towards the eye by the air along the view ray `dir`, from
// the camera to distance `len` (Lighting::point_scatter). Per light, the integral of 1/d^2 along
// the ray inside the light's scattering sphere in closed form (an arctangent), faded to zero at
// the sphere's edge, and dropped where the ray's closest point to the light is in its shadow.
TW_NOINLINE Vec3 point_scatter(const ShadeFrame& f, const PointConsts& pc, Vec3 dir, float len) {
    const Lighting& L = f.lighting;
    Vec3 sum{};
    for (u32 mask = pc.scatter_mask; mask; mask &= mask - 1) {
        const u32 i = u32(std::countr_zero(mask));
        const PointLight& pl = L.points[i];
        const PointConsts::Scatter& sc = pc.scatter[i];
        const Vec3 to = sc.to;
        const float tc = dot(to, dir);
        const float h2 = max0(dot(to, to) - tc * tc);
        const float r2 = sc.r2;
        if (h2 >= r2) continue;
        const float half = std::sqrt(r2 - h2);
        const float s0 = max0(tc - half), s1 = std::min(len, tc + half);
        if (!(s1 > s0)) continue;
        const float inv_h = 1.0f / std::sqrt(h2 + 0.0025f); // 5 cm core keeps it finite
        const float w = 1.0f - h2 / r2;
        // atan(b) - atan(a) as one arctangent (b > a).
        const float a = (s0 - tc) * inv_h, b = (s1 - tc) * inv_h;
        float in = fast_atan2(b - a, 1.0f + a * b) * inv_h * (w * w * sc.near);
        if (f.shadow.point_depth[i]) {
            const Vec3 d = f.camera_pos + dir * std::clamp(tc, s0, s1) - pl.position;
            const float dl = length(d);
            if (dl > 1e-3f) in *= point_visibility_at(f.shadow, f.shadow.point_depth[i], d);
        }
        sum += pl.color * in;
    }
    return sum * L.point_scatter;
}

// A textured material's texel at a point of triangle `t` (offset fx, fy from its origin, view
// depth factor w = 1 / plane(inv_w)): texture coordinates from the CardSetup's planes, the mip
// level from their exact screen derivatives, and the shading normal from the texture's tangent
// frame normal (x along u, y along v, z along `n`, the face normal turned to the eye).
struct TexturedPoint {
    TexelSample texel;
    Vec3 n;
};
TW_NOINLINE TexturedPoint textured_point(const ShadeFrame& f, const TriSetup& t, u32 id, const MaterialDesc& m,
                                         float fx, float fy, float w, Vec3 n) {
    const CardSetup& cs = card_setup_of(f.chunk_cards, id);
    const float u = (cs.u_w[0] + cs.u_w[1] * fx + cs.u_w[2] * fy) * w;
    const float v = (cs.v_w[0] + cs.v_w[1] * fx + cs.v_w[2] * fy) * w;
    // d(U/Q)/dx = (U_x - (U/Q) Q_x) / Q, with Q = 1/w.
    const float dudx = (cs.u_w[1] - u * t.inv_w[1]) * w, dudy = (cs.u_w[2] - u * t.inv_w[2]) * w;
    const float dvdx = (cs.v_w[1] - v * t.inv_w[1]) * w, dvdy = (cs.v_w[2] - v * t.inv_w[2]) * w;
    const Texture& tex = f.lighting.textures[usize(m.texture)];
    TexturedPoint r;
    r.texel = tex.sample(u, v, tex.lod(dudx, dvdx, dudy, dvdy));
    r.n = n;
    if (tex.has_normals()) {
        // Degenerate on a triangle without a tangent frame (zero-area in texture space): keep n.
        const Vec3 tn = cs.tu * r.texel.normal.x + cs.tv * r.texel.normal.y + n * r.texel.normal.z;
        const float l2 = dot(tn, tn);
        if (l2 > 1e-6f) r.n = tn * (1.0f / std::sqrt(l2));
    }
    return r;
}

// kFragment: a transparent fragment (Blend != kOpaque). It gets no SSAO (that belongs to the
// opaque surface behind it), and instead of a colour it returns what it adds to the pixel, with
// its per-channel transmittance in `transmit`, such that pixel = result + transmit * behind, where
// `behind` is the colour already composited behind it as seen from the camera (fog and halos
// included). See the derivation at the end of the function.
// Colour of the fog seen along -v (v: from the fogged point towards the eye): the horizon's,
// tinted towards the key light when looking towards it.
TW_FORCEINLINE Vec3 fog_colour(const Lighting& L, Vec3 v, Vec3 key_dir) {
    Vec3 fog_color = L.sky_horizon;
    if (L.fog_sun_scatter > 0.0f) {
        float s = max0(-dot(v, key_dir));
        s *= s;
        s *= s;
        s *= s;
        fog_color += L.key_color * (L.fog_sun_scatter * s);
    }
    return fog_color;
}

// kCapture: stop after the material and return nothing; `captured` gets its albedo and shading
// normal (capture mode, see CapturePlanes).
// `sea_hint`: the surface evaluation of the water fragment over this pixel, shared with the
// seabed under it (see sea_underwater); `sea_out`: set to the surface evaluation when this point
// is a water surface.
template <bool kFragment, bool kCapture = false>
TW_FORCEINLINE Vec3 shade_point(const ShadeFrame& f, const TriSetup* const* chunk_setups,
                                const PointConsts& pc, u32 id, float sx, float sy, i32 px, i32 py,
                                Vec3* transmit = nullptr, Shaded* captured = nullptr,
                                const SeaSurface* sea_hint = nullptr, SeaSurface* sea_out = nullptr) {
    const Lighting& L = f.lighting;
    const Vec3 key_dir = pc.key_dir, fill_dir = pc.fill_dir;
    if (id == kNoTriangle) {
        const float ndc_x = sx * pc.inv_w - 1.0f;
        const float ndc_y = 1.0f - sy * pc.inv_h;
        const Vec3 dir = normalize(f.cam_forward + f.cam_right * (ndc_x * f.tan_half_fovy * f.aspect) +
                                   f.cam_up * (ndc_y * f.tan_half_fovy));
        Vec3 sky = sky_color(f, dir, key_dir);
        if (L.fog_sky && L.fog_density > 0.0f) {
            // Optical depth to infinity: unbounded at and below the horizon; with height fog,
            // density d exp(-k (y - base)) integrates along an upward ray to d_cam / (k dir.y).
            float depth = 80.0f;
            if (L.fog_height_falloff > 0.0f && dir.y > 0.0f)
                depth = std::min(depth, L.fog_density * pc.fog_at_camera / (L.fog_height_falloff * dir.y));
            sky = lerp(fog_colour(L, -dir, key_dir), sky, std::exp(-depth));
        }
        if (pc.scatter_mask) return sky + point_scatter(f, pc, dir, 1e4f);
        return sky;
    }

    const TriSetup& t = tri_setup(chunk_setups, id);
    TW_ASSERT(t.material < L.materials.size());
    const MaterialDesc& m = L.materials[t.material];
    const float fx = sx - t.ox;
    const float fy = sy - t.oy;
    auto plane = [&](const float p[3]) { return p[0] + p[1] * fx + p[2] * fy; };
    const float w = 1.0f / plane(t.inv_w);
    const Vec3 n_attr{plane(t.attr[0]), plane(t.attr[1]), plane(t.attr[2])};
    Vec3 n = normalize(n_attr);
    const Vec3 pos = Vec3{plane(t.attr[3]), plane(t.attr[4]), plane(t.attr[5])} * w;
    const Vec3 to_eye = f.camera_pos - pos;
    const float dist = length(to_eye);
    const Vec3 v = to_eye * (1.0f / dist);
    if (m.two_sided && dot(n, v) < 0.0f) n = -n; // back face: shade the side we see

    // Key light after shadowing. The lookup is skipped where the key light cannot contribute
    // anyway: faces turned away from it (foliage's wrapped diffuse reaches a bit further),
    // emissive surfaces. Water shades with its own wave normal, so it always looks up. Glass and
    // thin leaves are lit from both sides: they look up on the side the light comes from.
    float sun = 1.0f;
    const float sun_from = m.model == ShadingModel::kFoliage ? -0.4f : 0.0f;
    const bool lit_through = m.model == ShadingModel::kGlass ||
                             (m.model == ShadingModel::kFoliage && m.param[3] > 0.0f) ||
                             m.model == ShadingModel::kGrass;
    const Vec3 sun_n = lit_through && dot(n, key_dir) < 0.0f ? -n : n;
    Vec3 key = L.key_color;
    if (f.shadow.cascades != 0 && m.model != ShadingModel::kEmissive && m.model != ShadingModel::kFlame &&
        (dot(sun_n, key_dir) > sun_from || m.model == ShadingModel::kWater ||
         m.model == ShadingModel::kSea)) {
        // Coloured shadows for opaque receivers only: a transparent surface would filter itself.
        if (f.shadow.transmit_slot != nullptr && !is_transparent(m)) {
            Vec3 tint;
            sun = sun_visibility_tinted(f.shadow, pos, sun_n, tint);
            key = key * tint;
        } else {
            sun = sun_visibility(f.shadow, pos, sun_n);
        }
    }
    key = key * sun;

    // Textured materials: the shading normal from the texture (the shadow lookup above keeps the
    // geometric one), and its colour, which tints the material's albedo.
    Vec3 tex_color{1.0f, 1.0f, 1.0f};
    if (m.texture >= 0) {
        const TexturedPoint tp = textured_point(f, t, id, m, fx, fy, w, n);
        n = tp.n;
        tex_color = tp.texel.color;
    }

    const float n_dot_l = max0(dot(n, key_dir));
    const float n_dot_f = max0(dot(n, fill_dir));
    const Vec3 h = normalize(key_dir + v);
    // No highlight with the key light behind the surface: the Blinn lobe can be nonzero there, and
    // the shadow lookup above is skipped, so it would light silhouettes turned away from the sun.
    const float spec = n_dot_l > 0.0f ? pow64(max0(dot(n, h))) : 0.0f;
    // Ambient occlusion darkens the light standing in for indirect bounce: the sky
    // hemisphere and the fill. Water reflects the sky instead; emissive is unlit.
    float ao = 1.0f;
    if (!kFragment && f.ao.ao && m.model != ShadingModel::kWater && m.model != ShadingModel::kEmissive &&
        m.model != ShadingModel::kFlame)
        ao = ssao_at(f.ao, px, py, w);
    Vec3 ambient = lerp(pc.amb_ground, pc.amb_sky, n.y * 0.5f + 0.5f) * ao;
    Vec3 fill = L.fill_color * (n_dot_f * ao);

    // Under the sea (Lighting::sea): the water dims and tints the light reaching an opaque point
    // (sunlight through caustics) and the view of it, and scatters light of its own into that view.
    SeaAt sea_at;
    bool under = false;
    Vec3 sea_view{}, sea_inscatter{};
    if constexpr (!kFragment && !kCapture) {
        if (L.sea != nullptr && m.model != ShadingModel::kSea && m.model != ShadingModel::kEmissive &&
            m.model != ShadingModel::kFlame && pos.y < L.sea->level + L.sea->max_rise) {
            const Vec3 sky = (L.sky_zenith * 0.6f + L.sky_horizon * 0.4f) * L.ambient_scale;
            const Underwater uw = sea_underwater(*L.sea, pos, v, key_dir, L.key_color, sky, L.time,
                                                 pixel_footprint(f, dist), sea_hint);
            sea_at.depth = uw.depth;
            sea_at.wet = uw.wet;
            sea_at.shine = uw.shine;
            if (uw.depth > 0.0f) {
                under = true;
                sea_at.ox = uw.ox;
                sea_at.oz = uw.oz;
                key = key * uw.key;
                ambient = ambient * uw.diffuse;
                fill = fill * uw.diffuse;
                sea_view = uw.view;
                sea_inscatter = uw.inscatter;
            }
        }
    }
    const Vec3 light = ambient + key * n_dot_l + fill;
    const Surface surf{pos, n, v, dist, key, key_dir, h, ambient, fill, light, spec, ao};

    Vec3 c;
    Vec3 albedo = m.base; // for point lights
    Vec3 pl_normal = n;
    float spec_k = m.specular;
    bool point_lit = true; // false: the material added the point lights itself (or is unlit)
    Vec3 glass_t{};        // kGlass: per-channel transmittance
    switch (m.model) {
    case ShadingModel::kChecker: {
        const int cx = static_cast<int>(std::floor(pos.x));
        const int cz = static_cast<int>(std::floor(pos.z));
        // Fade pattern contrast with distance to hide minification aliasing (MSAA does not filter
        // patterns inside a triangle).
        const float contrast = 1.0f - smoothstep(6.0f, 28.0f, dist);
        const float tone = ((cx ^ cz) & 1) ? 0.5f + 0.25f * contrast : 0.5f - 0.25f * contrast;
        const Vec3 base = m.base * tone;
        const float r = std::sqrt(pos.x * pos.x + pos.z * pos.z);
        // Fake soft shadow under the origin; with real shadows it only darkens the ambient.
        const float contact = 0.25f + 0.75f * smoothstep(0.3f, 2.6f, r);
        const float direct = f.shadow.cascades != 0 ? 1.0f : contact;
        c = base * (ambient * (0.6f + 0.4f * contact) + key * (n_dot_l * direct) + fill) +
            key * (m.specular * spec * direct);
        albedo = base;
        break;
    }
    case ShadingModel::kTerrain: {
        const float var = 0.5f + 0.5f * std::sin(pos.x * 0.43f + 2.0f * std::sin(pos.z * 0.31f));
        const Vec3 grass = lerp(Vec3{0.10f, 0.20f, 0.05f}, Vec3{0.24f, 0.30f, 0.08f}, var);
        const Vec3 rock{0.30f, 0.27f, 0.25f};
        const Vec3 sand{0.60f, 0.51f, 0.36f};
        const Vec3 snow{0.86f, 0.89f, 0.93f};
        Vec3 a = lerp(grass, rock, 1.0f - smoothstep(0.70f, 0.86f, n.y));
        a = lerp(a, sand, 1.0f - smoothstep(m.param[0] - 0.35f, m.param[0] + 0.35f, pos.y));
        const float snowy =
            smoothstep(m.param[1], m.param[1] + 2.5f, pos.y + 3.0f * var) * smoothstep(0.55f, 0.75f, n.y);
        a = lerp(a, snow, snowy);
        albedo = a * m.base;
        spec_k = m.specular * snowy;
        c = albedo * light + key * (spec_k * spec);
        break;
    }
    case ShadingModel::kWater: {
        const float calm = 1.0f - smoothstep(12.0f, 45.0f, dist); // fade ripples before they alias
        float slope_x, slope_z;
        water_slope(pos.x, pos.z, L.time, slope_x, slope_z);
        const Vec3 wn = normalize(Vec3{-slope_x * calm, 1.0f, -slope_z * calm});
        const float ndv = max0(dot(wn, v));
        Vec3 r = wn * (2.0f * dot(wn, v)) - v;
        r.y = std::fabs(r.y);
        const Vec3 refl = sky_color(f, normalize(r), key_dir);
        const float k = 1.0f - ndv;
        const float k2 = k * k;
        const float fresnel = m.param[0] + (1.0f - m.param[0]) * k2 * k2 * k;
        const Vec3 deep = m.base * (L.sky_zenith + ambient * 0.5f + key * (0.15f * max0(dot(wn, key_dir))));
        const float glint = pow64(pow64(max0(dot(wn, h))));
        c = lerp(deep, refl, fresnel) + key * (m.specular * glint);
        albedo = m.base * 0.5f;
        pl_normal = wn;
        break;
    }
    case ShadingModel::kStone: {
        const float vein = std::sin(pos.x * 2.1f + 3.0f * std::sin(pos.y * 1.3f + pos.z * 1.7f));
        Vec3 a = m.base * (0.92f + 0.08f * vein);
        if (m.param[2] > 0.0f && n.y > 0.9f) {
            const float dx = pos.x - m.param[0], dz = pos.z - m.param[1];
            const float r = std::sqrt(dx * dx + dz * dz);
            const float ring = r / m.param[2];
            const float ring_i = std::floor(ring);
            const float fr = fract(ring);
            const float tiles = m.param[3] * std::max(1.0f, ring_i);
            const float ang = (std::atan2(dz, dx) * (0.5f / kPi) + 0.5f) * tiles;
            const float fa = fract(ang);
            const float g_r = std::min(fr, 1.0f - fr) * m.param[2];
            const float g_a = std::min(fa, 1.0f - fa) * (2.0f * kPi * r / tiles);
            const float g = ring_i < 1.0f ? g_r : std::min(g_r, g_a);
            const float fade = 1.0f - smoothstep(8.0f, 30.0f, dist);
            const float line = 1.0f - smoothstep(0.015f, 0.04f + dist * 0.002f, g);
            // Per-tile tone from a cheap integer hash of (ring, sector).
            u32 hsh = u32(ring_i) * 0x9E3779B1u ^ u32(std::floor(ang)) * 0x85EBCA77u;
            hsh ^= hsh >> 15;
            hsh *= 0x2C1B3C6Du;
            hsh ^= hsh >> 12;
            const float tone = 0.9f + 0.2f * float(hsh & 1023u) / 1023.0f;
            a = a * (1.0f + (tone - 1.0f) * fade) * (1.0f - 0.5f * line * fade);
        }
        albedo = a;
        c = a * light + key * (m.specular * spec);
        break;
    }
    case ShadingModel::kFoliage: {
        if (m.param[0] > 0.0f || m.param[1] > 0.0f || m.param[2] > 0.0f || m.param[3] > 0.0f) {
            const Shaded r = shade_leaves(m, tex_color, pc, surf);
            c = r.c;
            albedo = r.albedo;
            if (m.param[3] > 0.0f) {
                // Thin blades: light falling on the far side passes through, diffused and tinted
                // towards yellow-green (`key` was looked up on that side).
                c += key * albedo * Vec3{1.3f, 1.5f, 0.45f} * (m.param[3] * max0(-dot(n, key_dir)));
            }
            break;
        }
        const float var = std::sin(pos.x * 1.7f + pos.z * 1.3f) * std::sin(pos.z * 0.9f - pos.x * 0.4f);
        albedo = m.base * tex_color * (0.8f + 0.4f * var);
        const float wrap = max0((dot(n, key_dir) + 0.4f) * (1.0f / 1.4f));
        c = albedo * (ambient + key * wrap + fill) + key * (m.specular * spec);
        break;
    }
    case ShadingModel::kMossyStone:
    case ShadingModel::kJungleGround:
    case ShadingModel::kMasonry:
    case ShadingModel::kWood:
    case ShadingModel::kBark:
    case ShadingModel::kMeadow: {
        const Shaded r = m.model == ShadingModel::kMossyStone     ? shade_mossy_stone(m, surf)
                         : m.model == ShadingModel::kJungleGround ? shade_jungle_ground(m, surf)
                         : m.model == ShadingModel::kMasonry      ? shade_masonry(m, surf)
                         : m.model == ShadingModel::kWood         ? shade_wood(m, surf)
                         : m.model == ShadingModel::kBark         ? shade_bark(m, surf)
                                                                  : shade_meadow(m, surf);
        c = r.c;
        albedo = r.albedo;
        pl_normal = r.normal;
        spec_k = r.spec_k;
        break;
    }
    case ShadingModel::kBoulder: {
        const Shaded r = shade_boulder(m, surf);
        c = r.c;
        albedo = r.albedo;
        spec_k = r.spec_k;
        break;
    }
    case ShadingModel::kForestFloor: {
        const Shaded r = shade_forest_floor(m, surf, tex_color);
        c = r.c;
        albedo = r.albedo;
        spec_k = r.spec_k;
        break;
    }
    case ShadingModel::kCoast: {
        const Shaded r = shade_coast(m, f, surf, sea_at);
        c = r.c;
        albedo = r.albedo;
        pl_normal = r.normal;
        spec_k = r.spec_k;
        break;
    }
    case ShadingModel::kSea: {
        // A breaker lip's whitewater rides in its vertex normals' length (attr/w: times w).
        const float lip_foam = m.param[0] > 0.0f ? clamp01(length(n_attr) * w - 1.0f) : 0.0f;
        const SeaShaded r = shade_sea(m, f, surf, lip_foam, sea_out);
        c = r.c;
        glass_t = r.transmit;
        point_lit = false;
        break;
    }
    case ShadingModel::kTextured: {
        albedo = m.base * tex_color;
        c = albedo * light + key * (m.specular * spec);
        break;
    }
    case ShadingModel::kGrass: {
        const Shaded r = shade_grass(m, pc, surf);
        c = r.c;
        albedo = r.albedo;
        pl_normal = r.normal;
        spec_k = r.spec_k;
        break;
    }
    case ShadingModel::kPolished:
    case ShadingModel::kFlame: {
        c = m.model == ShadingModel::kPolished ? shade_polished(m, f, pc.lit_mask, surf)
                                               : shade_flame(m, surf, L.time);
        point_lit = false;
        break;
    }
    case ShadingModel::kGlass: {
        const GlassShaded g = shade_glass(m, f, pc.lit_mask, surf);
        c = g.c;
        glass_t = g.transmit;
        point_lit = false;
        break;
    }
    case ShadingModel::kCrystal: {
        const float rb = 1.0f - max0(dot(n, v));
        c = m.base * (light * 0.6f + Vec3{m.param[0], m.param[0], m.param[0]}) + key * (m.specular * spec) +
            m.rim_color * (m.rim * rb * rb);
        break;
    }
    case ShadingModel::kEmissive: {
        const float ndv = max0(dot(n, v));
        const float core = (ndv * ndv) * (ndv * ndv);
        c = m.base * (m.param[0] * (0.55f + 0.45f * ndv)) + Vec3{1.0f, 1.0f, 1.0f} * (m.param[1] * core);
        albedo = Vec3{};
        spec_k = 0.0f;
        break;
    }
    case ShadingModel::kMatte:
        c = m.base * light + key * (m.specular * spec);
        break;
    case ShadingModel::kMetal:
    default: {
        const float rim_base = 1.0f - max0(dot(n, v));
        const float rim = rim_base * rim_base * rim_base;
        c = m.base * light + key * (m.specular * spec) + m.rim_color * (m.rim * rim);
        break;
    }
    }

    if constexpr (kCapture) {
        captured->albedo = albedo;
        captured->normal = pl_normal;
        return c;
    }
    if (pc.lit_mask && point_lit) c += point_lights(L, f.shadow, pc.lit_mask, pos, pl_normal, v, albedo, spec_k);
    if (under) c = c * sea_view + sea_inscatter;

    float fog;
    if (L.fog_height_falloff > 0.0f) {
        // Optical depth through density d * exp(-k (y - base)) along the view ray, in closed form.
        const float k = L.fog_height_falloff;
        const float kd = k * (pos.y - f.camera_pos.y);
        const float along = std::fabs(kd) > 1e-4f ? (1.0f - std::exp(-kd)) / kd : 1.0f;
        fog = std::exp(-L.fog_density * dist * pc.fog_at_camera * along);
    } else {
        fog = std::exp(-dist * L.fog_density);
    }
    const Vec3 fog_color = fog_colour(L, v, key_dir);
    if constexpr (kFragment) {
        // The surface emits E (its colour times opacity, or glass's reflection and glow) and
        // transmits T of what lies behind it. Seen from the camera through fog transmittance
        // `fog` and halo light S in front of it, the pixel is
        //     fog * (E + T * X) + (1 - fog) * F + S
        // with X the background as seen at the surface. The background as composited so far
        // (B, seen from the camera) is fog * X + (1 - fog) * F + S, so the pixel equals
        //     fog * E + (1 - T) * ((1 - fog) * F + S) + T * B:
        // the fragment adds the fog and halo in front of it in proportion to what it hides.
        // Additive surfaces hide nothing (T = 1) and only their fogged light adds.
        const Vec3 one{1.0f, 1.0f, 1.0f};
        Vec3 tr;
        if (m.model == ShadingModel::kGlass || m.model == ShadingModel::kSea) {
            tr = glass_t;
        } else {
            // Coverage: opacity, shaped per model. Emissive bodies are thicker through the middle
            // than at the rim; crystal turns opaque towards grazing angles (fresnel-like) and
            // filters what it transmits through its own colour.
            float a = m.opacity;
            Vec3 tint = one;
            const float ndv = max0(dot(n, v));
            if (m.model == ShadingModel::kEmissive) {
                a *= 0.3f + 0.7f * ndv;
            } else if (m.model == ShadingModel::kCrystal) {
                const float rb = 1.0f - ndv;
                a += (1.0f - a) * (rb * rb);
                tint = m.base * (1.0f / std::max({m.base.x, m.base.y, m.base.z, 1e-6f}));
            }
            c = c * a;
            tr = m.blend == Blend::kAdditive ? one : tint * (1.0f - a);
        }
        *transmit = tr;
        if (m.model != ShadingModel::kGlass && m.model != ShadingModel::kSea && m.blend == Blend::kAdditive)
            return c * fog;
        Vec3 front = fog_color * (1.0f - fog);
        if (pc.scatter_mask) front += point_scatter(f, pc, -v, dist);
        return c * fog + (one - tr) * front;
    } else {
        c = lerp(fog_color, c, fog);
        if (pc.scatter_mask) c += point_scatter(f, pc, -v, dist);
        return c;
    }
}
} // namespace

namespace {

// A pixel's samples grouped by the triangle (or sky) they see, groups in order of first sample.
template <u32 kSamples>
struct SampleGroups {
    u32 id[kSamples], mask[kSamples], group_of[kSamples];
    u32 count = 0;
};
template <u32 kSamples>
TW_FORCEINLINE SampleGroups<kSamples> group_samples(const u32 (&ids)[kMaxSamples]) {
    SampleGroups<kSamples> g;
    for (u32 s = 0; s < kSamples; ++s) {
        u32 k = 0;
        while (k < g.count && g.id[k] != ids[s]) ++k;
        if (k == g.count) {
            g.id[k] = ids[s];
            g.mask[k] = 0;
            ++g.count;
        }
        g.mask[k] |= 1u << s;
        g.group_of[s] = k;
    }
    return g;
}

// Screen position of the centroid of the samples in `mask` of pixel (px, py). It lies inside any
// triangle that covers all of them.
template <u32 kSamples>
TW_FORCEINLINE void sample_centroid(u32 mask, i32 px, i32 py, float& sx, float& sy) {
    const i32(*offs)[2] = sample_offsets(kSamples);
    i32 ox = 0, oy = 0, n = 0;
    for (u32 s = 0; s < kSamples; ++s)
        if (mask >> s & 1u) {
            ox += offs[s][0];
            oy += offs[s][1];
            ++n;
        }
    const float inv = 1.0f / float(n * kSubpixel);
    sx = float(px) + (0.5f + float(ox) * inv);
    sy = float(py) + (0.5f + float(oy) * inv);
}

// Whether two triangles continue one surface at screen point (sx, sy): the same material, one
// with MaterialDesc::merge_edges, the same depth (to kSameSurfaceDepth, relative) and normals
// within ~8 degrees. Adjacent triangles of one mesh pass; crossing blades, leaves or a blade
// against the ground it stands on do not. Compares
// the screen-linear depth planes and the unnormalized normal planes (attr/w: every component of
// one triangle's is scaled by the same 1/w), so no divide or square root.
inline constexpr float kSameSurfaceDepth = 0.002f;
inline constexpr float kSameSurfaceCos2 = 0.98f; // cos^2 of the largest normal angle (~8 degrees)
TW_FORCEINLINE bool same_surface(const ShadeFrame& f, const TriSetup& a, const TriSetup& b, float sx,
                                 float sy) {
    if (a.material != b.material || !f.lighting.materials[a.material].merge_edges) return false;
    const float ax = sx - a.ox, ay = sy - a.oy, bx = sx - b.ox, by = sy - b.oy;
    auto plane = [](const float p[3], float x, float y) { return p[0] + p[1] * x + p[2] * y; };
    const float za = plane(a.z, ax, ay), zb = plane(b.z, bx, by);
    if (!(std::fabs(za - zb) <= kSameSurfaceDepth * std::max(za, zb))) return false;
    const Vec3 na{plane(a.attr[0], ax, ay), plane(a.attr[1], ax, ay), plane(a.attr[2], ax, ay)};
    const Vec3 nb{plane(b.attr[0], bx, by), plane(b.attr[1], bx, by), plane(b.attr[2], bx, by)};
    const float d = dot(na, nb);
    return d > 0.0f && d * d > kSameSurfaceCos2 * dot(na, na) * dot(nb, nb);
}

// Pixel whose kMaxSamples samples see more than one triangle (or triangle and sky). Groups the
// samples by triangle, shades each group once at the centroid of its samples (inside its
// triangle), and averages the tonemapped results by coverage. Fixed sample order keeps it
// deterministic. Every triangle edge is resolved this way, including edges inside one smooth mesh:
// shading is then supersampled where it changes fastest (rim light at silhouettes, the snow line
// on ridges) and colour edges that follow triangle edges (the checker floor) are smoothed too.
// Except for materials with MaterialDesc::merge_edges: a group whose triangle continues the
// surface of an earlier group's (same_surface at the pixel centre) is shaded with it, weighted by
// both coverages. In the tree scene's grass, leaves and ground that saves ~15% of all evaluations;
// silhouettes, crossings and material boundaries there stay supersampled.
// Returns the colour and adds the number of shading evaluations to `shaded`.
TW_NOINLINE Vec3 resolve_edge_pixel(const ShadeFrame& f, const TriSetup* const* chunk_setups,
                                    const PointConsts& pc, const u32 (&ids)[kMaxSamples], i32 px, i32 py,
                                    const Vec3* shaft, u32& shaded) {
    const SampleGroups<kMaxSamples> g = group_samples<kMaxSamples>(ids);
    u32 cover[kMaxSamples]; // samples of group k and of the groups merged into it (0: merged away)
    for (u32 k = 0; k < g.count; ++k) cover[k] = g.mask[k];
    const float cx = float(px) + 0.5f, cy = float(py) + 0.5f;
    for (u32 k = 1; k < g.count; ++k) {
        if (g.id[k] == kNoTriangle) continue;
        const TriSetup& tk = tri_setup(chunk_setups, g.id[k]);
        for (u32 j = 0; j < k; ++j) {
            if (cover[j] == 0 || g.id[j] == kNoTriangle) continue;
            if (same_surface(f, tri_setup(chunk_setups, g.id[j]), tk, cx, cy)) {
                cover[j] |= cover[k];
                cover[k] = 0;
                break;
            }
        }
    }
    const float exposure = f.lighting.exposure;
    Vec3 acc{};
    for (u32 k = 0; k < g.count; ++k) {
        if (cover[k] == 0) continue;
        float sx, sy;
        sample_centroid<kMaxSamples>(g.mask[k], px, py, sx, sy);
        Vec3 c = shade_point<false>(f, chunk_setups, pc, g.id[k], sx, sy, px, py);
        if (shaft) c += *shaft;
        acc += tonemap3(c, exposure) * float(std::popcount(cover[k]));
        ++shaded;
    }
    return acc * (1.0f / float(kMaxSamples)); // tonemapped: quantize, or invert for the HDR planes
}

// Pixel with transparent fragments (any sample count). Shades the opaque surfaces of its samples
// once per distinct triangle and each fragment once at the centroid of the samples it covers, then
// composites every sample back to front in linear HDR (pixel = emitted + transmittance * behind),
// tonemaps it and averages the samples. Samples that see the same opaque surface through the same
// fragments composite once. Adds the number of shading evaluations to `shaded`.
template <u32 kSamples>
TW_NOINLINE Vec3 resolve_transparent_pixel(const ShadeFrame& f, const TriSetup* const* chunk_setups,
                                           const PointConsts& pc, const u32 (&ids)[kMaxSamples],
                                           const FragmentTile& ft, usize li, i32 px, i32 py,
                                           const Vec3* shaft, u32& shaded) {
    const SampleGroups<kSamples> g = group_samples<kSamples>(ids);
    const float cx = float(px) + 0.5f, cy = float(py) + 0.5f;

    // Fragments, nearest first. Adjacent triangles of one merge_edges surface (they cover
    // different samples) are one layer: shaded once, at the centroid of the first one's samples.
    // A water surface among them evaluates the surface it is made of; the seabed shaded below
    // reuses that evaluation instead of evaluating the surface again.
    const u32 count = ft.count[li];
    Vec3 emit[kMaxFragments], trans[kMaxFragments];
    u32 fmask[kMaxFragments];
    SeaSurface sea_hint;
    bool have_sea_hint = false;
    for (u32 l = 0; l < count; ++l) {
        fmask[l] = ft.mask[l * kTilePixels + li];
        const u32 id = ft.id[l * kTilePixels + li];
        u32 same = l;
        if (l > 0) {
            const TriSetup& tl = tri_setup(chunk_setups, id);
            for (u32 j = 0; j < l && same == l; ++j)
                if ((fmask[j] & fmask[l]) == 0 &&
                    same_surface(f, tri_setup(chunk_setups, ft.id[j * kTilePixels + li]), tl, cx, cy))
                    same = j;
        }
        if (same < l) {
            emit[l] = emit[same];
            trans[l] = trans[same];
            continue;
        }
        // The water surface (not a breaker lip) is the only fragment whose evaluation the opaque
        // surfaces behind it can use; the nearest one wins.
        const MaterialDesc& m = f.lighting.materials[tri_setup(chunk_setups, id).material];
        SeaSurface* out =
            (!have_sea_hint && m.model == ShadingModel::kSea && m.param[0] <= 0.0f) ? &sea_hint : nullptr;
        float sx, sy;
        sample_centroid<kSamples>(fmask[l], px, py, sx, sy);
        emit[l] = shade_point<true>(f, chunk_setups, pc, id, sx, sy, px, py, &trans[l], nullptr, nullptr, out);
        have_sea_hint |= out != nullptr;
        ++shaded;
    }

    // Opaque surfaces, grouped by triangle as in resolve_edge_pixel, merge_edges included: a group
    // continuing an earlier group's surface takes its colour.
    Vec3 opaque[kSamples];
    const SeaSurface* hint = have_sea_hint ? &sea_hint : nullptr;
    for (u32 k = 0; k < g.count; ++k) {
        u32 same = k;
        if (k > 0 && g.id[k] != kNoTriangle) {
            const TriSetup& tk = tri_setup(chunk_setups, g.id[k]);
            for (u32 j = 0; j < k && same == k; ++j)
                if (g.id[j] != kNoTriangle && same_surface(f, tri_setup(chunk_setups, g.id[j]), tk, cx, cy))
                    same = j;
        }
        if (same < k) {
            opaque[k] = opaque[same];
            continue;
        }
        float sx, sy;
        sample_centroid<kSamples>(g.mask[k], px, py, sx, sy);
        opaque[k] = shade_point<false>(f, chunk_setups, pc, g.id[k], sx, sy, px, py, nullptr, nullptr, hint);
        ++shaded;
    }

    const float exposure = f.lighting.exposure;
    u32 key[kSamples];
    Vec3 mapped[kSamples];
    Vec3 acc{};
    for (u32 s = 0; s < kSamples; ++s) {
        u32 through = 0; // fragments in front of this sample
        for (u32 l = 0; l < count; ++l) through |= (fmask[l] >> s & 1u) << l;
        key[s] = g.group_of[s] | through << 8;
        u32 prev = 0;
        while (prev < s && key[prev] != key[s]) ++prev;
        if (prev < s) {
            mapped[s] = mapped[prev];
        } else {
            Vec3 c = opaque[g.group_of[s]];
            for (u32 l = count; l-- > 0;)
                if (through >> l & 1u) c = emit[l] + trans[l] * c;
            // Light shafts along the whole ray, not dimmed by the fragments (an approximation:
            // the shafts are only known up to the opaque surface).
            if (shaft) c += *shaft;
            mapped[s] = tonemap3(c, exposure);
        }
        acc += mapped[s];
    }
    return acc * (1.0f / float(kSamples)); // tonemapped, as resolve_edge_pixel
}

// Point lights that can reach a surface (lit) or a view ray (scatter) in the tile at (x0, y0), as
// bit masks. Each light's sphere (its radius, or its scattering reach) is tested against the
// tile's sub-frustum, widened by a pixel for the MSAA samples, and against the view-depth range of
// the tile's samples: shading positions lie inside both. The tests are conservative and carry
// margins, so a culled light is one every pixel would have skipped (d >= radius, or no part of the
// view ray inside the reach): the result is bit-identical to looping over all lights.
// With transparent fragments in the tile (`fragments`), surfaces may also lie anywhere in front of
// the opaque ones, so the near end of the depth range is the camera.
void tile_lights(const ShadeFrame& f, const float* const* tile_depth, u32 samples, bool fragments, i32 x0,
                 i32 y0, PointConsts& pc) {
    const Lighting& L = f.lighting;
    pc.lit_mask = pc.scatter_mask = 0;
    if (L.point_count == 0) return;
    // Nearest and farthest sample (reverse-Z: larger is nearer, 0 is the sky). Depths are never
    // negative, so their bit patterns order like the values: an integer min/max reduction, which
    // vectorizes (a float one does not without fast-math).
    auto bits = [](float x) {
        u32 b;
        std::memcpy(&b, &x, sizeof b);
        return b;
    };
    u32 hi = 0u, lo = bits(1.0f);
    for (u32 s = 0; s < samples; ++s) {
        const float* TW_RESTRICT d = tile_depth[s];
        for (u32 i = 0; i < kTilePixels; ++i) {
            const u32 b = bits(d[i]);
            hi = std::max(hi, b);
            lo = std::min(lo, b);
        }
    }
    float dnear, dfar;
    std::memcpy(&dnear, &hi, sizeof dnear);
    std::memcpy(&dfar, &lo, sizeof dfar);
    constexpr float kInf = std::numeric_limits<float>::infinity();
    const float z_min = fragments ? 0.0f : dnear > 0.0f ? f.near_z / dnear : kInf;
    const float z_max = dfar > 0.0f ? f.near_z / dfar : kInf;

    const float sx = f.tan_half_fovy * f.aspect * pc.inv_w, sy = f.tan_half_fovy * pc.inv_h;
    auto ray = [&](float px, float py) {
        return f.cam_forward + f.cam_right * (px * sx - f.tan_half_fovy * f.aspect) +
               f.cam_up * (f.tan_half_fovy - py * sy);
    };
    const float xa = float(x0 - 1), xb = float(x0 + i32(kTileSize) + 1);
    const float ya = float(y0 - 1), yb = float(y0 + i32(kTileSize) + 1);
    const Vec3 c00 = ray(xa, ya), c10 = ray(xb, ya), c11 = ray(xb, yb), c01 = ray(xa, yb);
    const Vec3 mid = ray(0.5f * (xa + xb), 0.5f * (ya + yb));
    Vec3 planes[4] = {cross(c00, c10), cross(c10, c11), cross(c11, c01), cross(c01, c00)};
    for (Vec3& p : planes) {
        p = normalize(p);
        if (dot(p, mid) < 0.0f) p = -p;
    }
    for (u32 i = 0; i < L.point_count; ++i) {
        const PointLight& pl = L.points[i];
        const Vec3 c = pl.position - f.camera_pos;
        const float zc = dot(c, f.cam_forward);
        auto in_frustum = [&](float r) {
            return dot(planes[0], c) >= -r && dot(planes[1], c) >= -r && dot(planes[2], c) >= -r &&
                   dot(planes[3], c) >= -r;
        };
        const float r = pl.radius * 1.01f + 0.05f;
        if ((dnear > 0.0f || fragments) && zc + r >= z_min * 0.98f && zc - r <= z_max * 1.02f &&
            in_frustum(r))
            pc.lit_mask |= 1u << i;
        if (L.point_scatter > 0.0f) {
            const float rs = pl.radius * L.point_scatter_reach * 1.01f + 0.05f;
            if (zc + rs >= 0.0f && zc - rs <= z_max * 1.02f && in_frustum(rs)) {
                pc.scatter_mask |= 1u << i;
                const float reach = pl.radius * L.point_scatter_reach;
                // Fades out as the camera itself enters the halo: there the integral is large in
                // every direction and would wash the whole view out like fog.
                pc.scatter[i] = {c, reach * reach, smoothstep(0.2f, 0.7f, length(c) / reach)};
            }
        }
    }
}

// kShafts: add Lighting::shafts per pixel. kHdr: write the full-precision planes instead of sRGB.
// Each its own instantiation, so the plain loop is unchanged.
template <u32 kSamples, bool kShafts, bool kHdr>
u32 shade_tile_impl(const ShadeFrame& f, const TriSetup* const* chunk_setups,
                    const u32* const* tile_visibility, const float* const* tile_depth,
                    const FragmentTile* fragments, u32* color, float* const* hdr, u32 stride, i32 tile_x0,
                    i32 tile_y0) {
    const u8* lut = srgb_lut().data();
    const float exposure = f.lighting.exposure;
    PointConsts pc = point_consts(f);
    tile_lights(f, tile_depth, kSamples, fragments != nullptr, tile_x0, tile_y0, pc);
    const u8* frag_count = fragments ? fragments->count : nullptr;

    const i32 x_end = std::min(tile_x0 + i32(kTileSize), i32(f.width));
    const i32 y_end = std::min(tile_y0 + i32(kTileSize), i32(f.height));
    u32 shaded = 0;

    for (i32 py = tile_y0; py < y_end; ++py) {
        u32* out_row = color + usize(py) * stride;
        float* hdr_row[3] = {};
        if constexpr (kHdr)
            for (int c = 0; c < 3; ++c) hdr_row[c] = hdr[c] + usize(py) * stride;
        // Linear colour (times exposure) into the HDR planes.
        auto store = [&](i32 x, Vec3 v) {
            hdr_row[0][x] = v.x;
            hdr_row[1][x] = v.y;
            hdr_row[2][x] = v.z;
        };
        for (i32 px = tile_x0; px < x_end; ++px) {
            const usize li = tile_local_index(u32(px - tile_x0), u32(py - tile_y0));
            u32 ids[kMaxSamples];
            bool uniform = true;
            for (u32 s = 0; s < kSamples; ++s) {
                ids[s] = tile_visibility[s][li];
                uniform &= ids[s] == ids[0];
            }
            // Light shafts, upsampled at the depth of sample 0 (one value for the whole pixel).
            Vec3 shaft{};
            if constexpr (kShafts) {
                const float d = tile_depth[0][li];
                shaft = shafts_at(f.shafts, px, py, d > 0.0f ? f.near_z / d : kAoSky);
            }
            const Vec3* shaft_p = kShafts ? &shaft : nullptr;
            // Multi-surface pixels resolve after the tonemap; the HDR planes get the linear colour
            // that tonemaps to the resolved one.
            if (frag_count && frag_count[li]) {
                const Vec3 t = resolve_transparent_pixel<kSamples>(f, chunk_setups, pc, ids, *fragments, li,
                                                                   px, py, shaft_p, shaded);
                if constexpr (kHdr)
                    store(px, inverse_tonemap3(t));
                else
                    out_row[px] = quantize(t, lut);
                continue;
            }
            if constexpr (kSamples > 1) {
                if (!uniform) {
                    const Vec3 t = resolve_edge_pixel(f, chunk_setups, pc, ids, px, py, shaft_p, shaded);
                    if constexpr (kHdr)
                        store(px, inverse_tonemap3(t));
                    else
                        out_row[px] = quantize(t, lut);
                    continue;
                }
            }
            // Interior pixel (always, without MSAA): one evaluation at the centre.
            Vec3 c =
                shade_point<false>(f, chunk_setups, pc, ids[0], float(px) + 0.5f, float(py) + 0.5f, px, py);
            if constexpr (kShafts) c += shaft;
            if constexpr (kHdr)
                store(px, c * exposure);
            else
                out_row[px] = encode(c, exposure, lut);
            ++shaded;
        }
    }
    return shaded;
}

} // namespace

// Capture mode: per pixel, every sample that sees a surface is evaluated at its own position.
TW_NOINLINE u32 capture_tile(const ShadeFrame& f, const TriSetup* const* chunk_setups,
                             const u32* const* tile_visibility, u32 samples, i32 tile_x0, i32 tile_y0) {
    const PointConsts pc = point_consts(f); // no point lights in capture mode
    const CapturePlanes& cp = *f.capture;
    const i32(*offs)[2] = sample_offsets(samples);
    const i32 x_end = std::min(tile_x0 + i32(kTileSize), i32(f.width));
    const i32 y_end = std::min(tile_y0 + i32(kTileSize), i32(f.height));
    u32 shaded = 0;
    for (i32 py = tile_y0; py < y_end; ++py)
        for (i32 px = tile_x0; px < x_end; ++px) {
            const usize li = tile_local_index(u32(px - tile_x0), u32(py - tile_y0));
            Vec3 albedo{}, normal{};
            u32 covered = 0;
            for (u32 s = 0; s < samples; ++s) {
                const u32 id = tile_visibility[s][li];
                if (id == kNoTriangle) continue;
                Shaded sh{};
                shade_point<false, true>(f, chunk_setups, pc, id, float(px) + 0.5f + float(offs[s][0]) / 16.0f,
                                         float(py) + 0.5f + float(offs[s][1]) / 16.0f, px, py, nullptr, &sh);
                albedo += sh.albedo;
                normal += sh.normal;
                ++covered;
                ++shaded;
            }
            const usize o = usize(py) * cp.stride + usize(px);
            const float inv = covered ? 1.0f / float(covered) : 0.0f;
            const Vec3 a = albedo * inv, n = normalize(normal);
            cp.albedo[0][o] = a.x;
            cp.albedo[1][o] = a.y;
            cp.albedo[2][o] = a.z;
            cp.normal[0][o] = n.x;
            cp.normal[1][o] = n.y;
            cp.normal[2][o] = n.z;
            cp.coverage[o] = float(covered) / float(samples);
        }
    return shaded;
}

u32 shade_tile(const ShadeFrame& f, const TriSetup* const* chunk_setups, const u32* const* tile_visibility,
               const float* const* tile_depth, u32 samples, const FragmentTile* fragments, u32* color,
               float* const* hdr, u32 stride, i32 tile_x0, i32 tile_y0) {
    TW_ASSERT(samples == 1 || samples == kMaxSamples);
    if (f.capture) return capture_tile(f, chunk_setups, tile_visibility, samples, tile_x0, tile_y0);
    const bool shafts = f.shafts.rgb[0] != nullptr;
    auto run = [&]<u32 kSamples, bool kShafts, bool kHdr>() {
        return shade_tile_impl<kSamples, kShafts, kHdr>(f, chunk_setups, tile_visibility, tile_depth,
                                                        fragments, color, hdr, stride, tile_x0, tile_y0);
    };
    auto with_hdr = [&]<u32 kSamples, bool kShafts>() {
        return hdr ? run.operator()<kSamples, kShafts, true>() : run.operator()<kSamples, kShafts, false>();
    };
    if (samples == 1) return shafts ? with_hdr.operator()<1, true>() : with_hdr.operator()<1, false>();
    return shafts ? with_hdr.operator()<kMaxSamples, true>() : with_hdr.operator()<kMaxSamples, false>();
}

void graded_srgb_lut(float contrast, u8* out) {
    static_assert(kGradedLutSize == u32(kSrgbLutSize));
    for (int i = 0; i < kSrgbLutSize; ++i) {
        const double c = double(i) / double(kSrgbLutSize - 1);
        double s = c <= 0.0031308 ? c * 12.92 : 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
        s += double(contrast - 1.0f) * (s * s * (3.0 - 2.0 * s) - s); // towards a smoothstep
        out[i] = static_cast<u8>(std::clamp(s * 255.0 + 0.5, 0.0, 255.0));
    }
}

void compose_rows(const float* const hdr[3], const BloomView& bloom, u32* color, u32 stride, u32 width,
                  u32 y0, u32 y1, const ColorGrade* grade, const u8* graded_lut) {
    const u8* lut = graded_lut ? graded_lut : srgb_lut().data();
    // Pixels in chunks: bloom expanded to full resolution, then tonemapped (both vectorize), then
    // the sRGB table lookup.
    constexpr u32 kChunk = 256;
    alignas(64) float v[3][kMaxBloomWidth]; // bloom row, interpolated vertically
    alignas(64) float add[3][kChunk + 2];   // ... and horizontally, for one chunk (whole pairs)
    alignas(64) float t[3][kChunk];         // tonemapped
    const bool with_bloom = bloom.rgb[0] != nullptr;
    const float scale = bloom.scale;
    const i32 last_by = i32(bloom.height) - 1;
    for (u32 y = y0; y < y1; ++y) {
        const usize row = usize(y) * stride;
        if (with_bloom) {
            // Pixel centre y + 0.5 is half-resolution y / 2 - 0.25 in texel-centre coordinates.
            const float sy = 0.5f * float(y) - 0.25f;
            const float fly = std::floor(sy), fy = sy - fly;
            const usize b0 = usize(std::clamp(i32(fly), 0, last_by)) * bloom.stride;
            const usize b1 = usize(std::clamp(i32(fly) + 1, 0, last_by)) * bloom.stride;
            for (int c = 0; c < 3; ++c)
                lerp_rows(bloom.rgb[c] + b0, bloom.rgb[c] + b1, fy, bloom.width, v[c]);
        }
        for (u32 xa = 0; xa < width; xa += kChunk) {
            const u32 n = std::min(kChunk, width - xa);
            for (int c = 0; c < 3; ++c) {
                const float* TW_RESTRICT h = hdr[c] + row + xa;
                float* TW_RESTRICT tc = t[c];
                if (with_bloom) {
                    expand_pairs(v[c], bloom.width, xa / 2, (xa + n + 1) / 2, add[c]);
                    const float* TW_RESTRICT a = add[c];
                    for (u32 i = 0; i < n; ++i) tc[i] = tonemap(h[i] + scale * a[i]);
                } else {
                    for (u32 i = 0; i < n; ++i) tc[i] = tonemap(h[i]);
                }
            }
            if (grade) { // saturation about the luminance, then the tint (vectorizes)
                const float sat = grade->saturation, tr = grade->tint.x, tg = grade->tint.y, tb = grade->tint.z;
                float* TW_RESTRICT r = t[0];
                float* TW_RESTRICT g = t[1];
                float* TW_RESTRICT b = t[2];
                for (u32 i = 0; i < n; ++i) {
                    const float l = luminance(r[i], g[i], b[i]);
                    r[i] = clamp01((l + (r[i] - l) * sat) * tr);
                    g[i] = clamp01((l + (g[i] - l) * sat) * tg);
                    b[i] = clamp01((l + (b[i] - l) * sat) * tb);
                }
            }
            u32* TW_RESTRICT out = color + row + xa;
            for (u32 i = 0; i < n; ++i) out[i] = quantize({t[0][i], t[1][i], t[2][i]}, lut);
        }
    }
}

Vec3 shadow_transmittance(const MaterialDesc& m, Vec3 pos, Vec3 n, Vec3 key_dir, float footprint) {
    const Vec3 one{1.0f, 1.0f, 1.0f};
    if (m.blend == Blend::kAdditive) return one;
    const float ndl = std::fabs(dot(n, key_dir)); // either side: the light passes through
    if (m.model == ShadingModel::kGlass) {
        // What shade_glass transmits, seen from the light: fresnel at the light's angle, the
        // pane's tint, nothing through the lead. Haze scatters light out of the beam, but about
        // half of it still lands nearby (softly), so it dims the pool by half as much.
        const float k = 1.0f - ndl;
        const float k2 = k * k;
        const float fres = m.param[0] + (1.0f - m.param[0]) * (k2 * k2 * k);
        const StainedGlass sg = stained_glass(m, pos, n, footprint);
        return sg.tint * ((1.0f - fres) * (1.0f - 0.5f * m.param[2]) * (1.0f - sg.lead));
    }
    // As the fragment coverage in shade_point, at the light's angle instead of the eye's.
    float a = m.opacity;
    Vec3 tint = one;
    if (m.model == ShadingModel::kEmissive) {
        a *= 0.3f + 0.7f * ndl;
    } else if (m.model == ShadingModel::kCrystal) {
        const float rb = 1.0f - ndl;
        a += (1.0f - a) * (rb * rb);
        tint = m.base * (1.0f / std::max({m.base.x, m.base.y, m.base.z, 1e-6f}));
    }
    return tint * (1.0f - a);
}

} // namespace tw
