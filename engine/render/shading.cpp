#include "render/shading.hpp"

#include "core/assert.hpp"
#include "render/framebuffer.hpp"
#include "render/ssao.hpp"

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

// encode() in two halves, for MSAA resolve: samples are averaged after tonemapping (display-
// referred, so a bright edge next to a dark one blends as it looks), before sRGB quantization.
TW_FORCEINLINE Vec3 tonemap3(Vec3 c, float exposure) {
    return {tonemap(c.x * exposure), tonemap(c.y * exposure), tonemap(c.z * exposure)};
}
TW_FORCEINLINE u32 quantize(Vec3 t, const u8* lut) {
    auto q = [&](float v) { return u32(lut[static_cast<int>(v * float(kSrgbLutSize - 1) + 0.5f)]); };
    return pack_rgb(q(t.x), q(t.y), q(t.z));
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

TW_FORCEINLINE float fract(float x) { return x - std::floor(x); }

float point_visibility(const ShadowFrame& s, const float* depth, Vec3 d, float dist, Vec3 n);

// Diffuse + Blinn specular from the scene's point lights, with a smooth windowed inverse-square
// falloff that reaches exactly zero at the light's radius. Lights with a cube map are shadowed
// where they light the surface (n.l > 0).
TW_FORCEINLINE Vec3 point_lights(const Lighting& L, const ShadowFrame& sf, Vec3 pos, Vec3 n, Vec3 v,
                                 Vec3 albedo, float spec_k) {
    Vec3 sum{};
    for (u32 i = 0; i < L.point_count; ++i) {
        const PointLight& pl = L.points[i];
        const Vec3 d = pl.position - pos;
        const float d2 = dot(d, d);
        const float r2 = pl.radius * pl.radius;
        if (d2 >= r2) continue;
        const float inv_dist = 1.0f / std::sqrt(d2);
        const Vec3 l = d * inv_dist;
        const float x = 1.0f - d2 / r2;
        const float atten = x * x / (1.0f + d2);
        const float ndl = max0(dot(n, l));
        float vis = 1.0f;
        if (sf.point_depth[i] && ndl > 0.0f) {
            vis = point_visibility(sf, sf.point_depth[i], pos - pl.position, d2 * inv_dist, n);
            if (vis == 0.0f) continue;
        }
        const float s = pow64(max0(dot(n, normalize(l + v))));
        sum += (pl.color * albedo * (atten * ndl) + pl.color * (atten * spec_k * s)) * vis;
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
    float wx[kTexels], wy[kTexels];
    for (i32 k = 0; k < kTexels; ++k) {
        col[k] = tiled_col(u32(std::clamp(x0 + k, 0, last)));
        row[k] = tiled_row(u32(std::clamp(y0 + k, 0, last)), tiles_x);
        wx[k] = wy[k] = 1.0f;
    }
    wx[0] = 1.0f - fx;
    wx[kTaps] = fx;
    wy[0] = 1.0f - fy;
    wy[kTaps] = fy;
    float sum = 0.0f;
    for (int j = 0; j < kTexels; ++j) {
        float rs = 0.0f;
        for (int k = 0; k < kTexels; ++k) rs += z >= depth[row[j] + col[k]] ? wx[k] : 0.0f;
        sum += wy[j] * rs;
    }
    return sum * (1.0f / float(kTaps * kTaps));
}

// Looks pos up in cascade i. False if it lies outside the cascade (with room for the filter and
// the normal offset); otherwise the lit fraction and how close to the cascade border it is.
TW_FORCEINLINE bool shadow_cascade_lookup(const ShadowFrame& s, u32 i, Vec3 lp, Vec3 ln, float limit,
                                          float& vis, float& edge) {
    const ShadowCascade& c = s.cascade[i];
    const float u = (lp.x - c.cx) * c.inv_half_extent;
    const float v = (lp.y - c.cy) * c.inv_half_extent;
    const float z = (c.d_far - lp.z) * c.inv_range;
    edge = std::max(std::fabs(u), std::fabs(v));
    if (!(edge < limit && z > 0.0f && z < 1.0f)) return false;
    const float o = c.offset * c.inv_half_extent;
    vis = shadow_pcf<3>(c.depth, s.resolution, u + ln.x * o, v + ln.y * o,
                        z - ln.z * c.offset * c.inv_range - c.bias);
    return true;
}

// Fraction of the key light that reaches `pos` (normal `n`): 1 = fully lit. Picks the finest
// cascade containing the point and cross-fades into the next one near its border; the last
// cascade fades out to unshadowed.
float sun_visibility(const ShadowFrame& s, Vec3 pos, Vec3 n) {
    const Vec3 lp{dot(pos, s.right), dot(pos, s.up), dot(pos, s.fwd)};
    const Vec3 ln{dot(n, s.right), dot(n, s.up), dot(n, s.fwd)};
    const float limit = 1.0f - 10.0f / float(s.resolution); // 5 texels: PCF footprint + normal offset
    const float blend_from = 0.88f * limit;
    for (u32 i = 0; i < s.cascades; ++i) {
        float vis, edge;
        if (!shadow_cascade_lookup(s, i, lp, ln, limit, vis, edge)) continue;
        const float t = smoothstep(blend_from, limit, edge);
        if (t > 0.0f) {
            float next = 1.0f, next_edge;
            if (i + 1 < s.cascades && !shadow_cascade_lookup(s, i + 1, lp, ln, limit, next, next_edge))
                next = vis;
            vis += (next - vis) * t;
        }
        return vis;
    }
    return 1.0f;
}

// Lit fraction of a point light's cube map at light-relative position d, `dist` = |d| (receiver
// normal n): offset along the normal and biased away from the light by amounts that grow with
// distance (texel size does), then one bilinear 2x2 lookup on the face the point falls on.
float point_visibility(const ShadowFrame& s, const float* depth, Vec3 d, float dist, Vec3 n) {
    d += n * (s.point_offset * dist);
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
    Vec3 key_dir, fill_dir; // normalized
    float inv_w, inv_h;     // 2 / width, 2 / height: pixel -> NDC
};

TW_FORCEINLINE PointConsts point_consts(const ShadeFrame& f) {
    return {normalize(f.lighting.key_dir), normalize(f.lighting.fill_dir), 2.0f / float(f.width),
            2.0f / float(f.height)};
}

TW_FORCEINLINE Vec3 shade_point(const ShadeFrame& f, const TriSetup* const* chunk_setups,
                                const PointConsts& pc, u32 id, float sx, float sy, i32 px, i32 py) {
    const Lighting& L = f.lighting;
    const Vec3 key_dir = pc.key_dir, fill_dir = pc.fill_dir;
    if (id == kNoTriangle) {
        const float ndc_x = sx * pc.inv_w - 1.0f;
        const float ndc_y = 1.0f - sy * pc.inv_h;
        const Vec3 dir = normalize(f.cam_forward + f.cam_right * (ndc_x * f.tan_half_fovy * f.aspect) +
                                   f.cam_up * (ndc_y * f.tan_half_fovy));
        return sky_color(f, dir, key_dir);
    }

    const TriSetup& t = chunk_setups[id >> kTriIdLocalBits][id & ((1u << kTriIdLocalBits) - 1)];
    TW_ASSERT(t.material < L.materials.size());
    const MaterialDesc& m = L.materials[t.material];
    const float fx = sx - t.ox;
    const float fy = sy - t.oy;
    auto plane = [&](const float p[3]) { return p[0] + p[1] * fx + p[2] * fy; };
    const float w = 1.0f / plane(t.inv_w);
    const Vec3 n = normalize(Vec3{plane(t.attr[0]), plane(t.attr[1]), plane(t.attr[2])});
    const Vec3 pos = Vec3{plane(t.attr[3]), plane(t.attr[4]), plane(t.attr[5])} * w;
    const Vec3 to_eye = f.camera_pos - pos;
    const float dist = length(to_eye);
    const Vec3 v = to_eye * (1.0f / dist);

    // Key light after shadowing. The lookup is skipped where the key light cannot contribute
    // anyway: faces turned away from it (foliage's wrapped diffuse reaches a bit further),
    // emissive surfaces. Water shades with its own wave normal, so it always looks up.
    float sun = 1.0f;
    const float sun_from = m.model == ShadingModel::kFoliage ? -0.4f : 0.0f;
    if (f.shadow.cascades != 0 && m.model != ShadingModel::kEmissive &&
        (dot(n, key_dir) > sun_from || m.model == ShadingModel::kWater))
        sun = sun_visibility(f.shadow, pos, n);
    const Vec3 key = L.key_color * sun;

    const float n_dot_l = max0(dot(n, key_dir));
    const float n_dot_f = max0(dot(n, fill_dir));
    const Vec3 h = normalize(key_dir + v);
    const float spec = pow64(max0(dot(n, h)));
    // Ambient occlusion darkens the light standing in for indirect bounce: the sky
    // hemisphere and the fill. Water reflects the sky instead; emissive is unlit.
    float ao = 1.0f;
    if (f.ao.ao && m.model != ShadingModel::kWater && m.model != ShadingModel::kEmissive)
        ao = ssao_at(f.ao, px, py, w);
    const Vec3 ambient = lerp(L.ground_ambient, L.sky_zenith, n.y * 0.5f + 0.5f) * ao;
    const Vec3 fill = L.fill_color * (n_dot_f * ao);
    const Vec3 light = ambient + key * n_dot_l + fill;

    Vec3 c;
    Vec3 albedo = m.base; // for point lights
    Vec3 pl_normal = n;
    float spec_k = m.specular;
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
        const float glint = pow64(pow64(max0(dot(wn, normalize(key_dir + v)))));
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
        const float var = std::sin(pos.x * 1.7f + pos.z * 1.3f) * std::sin(pos.z * 0.9f - pos.x * 0.4f);
        albedo = m.base * (0.8f + 0.4f * var);
        const float wrap = max0((dot(n, key_dir) + 0.4f) * (1.0f / 1.4f));
        c = albedo * (ambient + key * wrap + fill) + key * (m.specular * spec);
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

    if (L.point_count) c += point_lights(L, f.shadow, pos, pl_normal, v, albedo, spec_k);

    float fog;
    if (L.fog_height_falloff > 0.0f) {
        // Optical depth through density d * exp(-k (y - base)) along the view ray, in closed form.
        const float k = L.fog_height_falloff;
        const float kd = k * (pos.y - f.camera_pos.y);
        const float along = std::fabs(kd) > 1e-4f ? (1.0f - std::exp(-kd)) / kd : 1.0f;
        fog = std::exp(-L.fog_density * dist * std::exp(-k * (f.camera_pos.y - L.fog_base_height)) * along);
    } else {
        fog = std::exp(-dist * L.fog_density);
    }
    Vec3 fog_color = L.sky_horizon;
    if (L.fog_sun_scatter > 0.0f) {
        float s = max0(-dot(v, key_dir));
        s *= s;
        s *= s;
        s *= s;
        fog_color += L.key_color * (L.fog_sun_scatter * s);
    }
    c = lerp(fog_color, c, fog);
    return c;
}
} // namespace

namespace {

// Pixel whose kMaxSamples samples see more than one triangle (or triangle and sky). Groups the
// samples by triangle, shades each group once at the centroid of its samples (inside its
// triangle), and averages the tonemapped results by coverage. Fixed sample order keeps it
// deterministic. Every triangle edge is resolved this way, including edges inside one smooth mesh:
// shading is then supersampled where it changes fastest (rim light at silhouettes, the snow line
// on ridges) and colour edges that follow triangle edges (the checker floor) are smoothed too.
// Returns the colour and adds the number of shading evaluations to `shaded`.
TW_NOINLINE u32 resolve_edge_pixel(const ShadeFrame& f, const TriSetup* const* chunk_setups,
                                   const PointConsts& pc, const u32 (&ids)[kMaxSamples], i32 px, i32 py,
                                   const u8* lut, u32& shaded) {
    u32 gid[kMaxSamples], gn[kMaxSamples];
    i32 gox[kMaxSamples], goy[kMaxSamples];
    u32 groups = 0;
    for (u32 s = 0; s < kMaxSamples; ++s) {
        u32 g = 0;
        while (g < groups && gid[g] != ids[s]) ++g;
        if (g == groups) {
            gid[g] = ids[s];
            gn[g] = 0;
            gox[g] = goy[g] = 0;
            ++groups;
        }
        ++gn[g];
        gox[g] += kSampleOffsets4[s][0];
        goy[g] += kSampleOffsets4[s][1];
    }
    const float exposure = f.lighting.exposure;
    Vec3 acc{};
    for (u32 g = 0; g < groups; ++g) {
        const float inv = 1.0f / float(gn[g] * u32(kSubpixel));
        const Vec3 c = shade_point(f, chunk_setups, pc, gid[g], float(px) + (0.5f + float(gox[g]) * inv),
                                   float(py) + (0.5f + float(goy[g]) * inv), px, py);
        acc += tonemap3(c, exposure) * float(gn[g]);
        ++shaded;
    }
    return quantize(acc * (1.0f / float(kMaxSamples)), lut);
}

template <u32 kSamples>
u32 shade_tile_impl(const ShadeFrame& f, const TriSetup* const* chunk_setups,
                    const u32* const* tile_visibility, u32* color, u32 stride, i32 tile_x0, i32 tile_y0) {
    const u8* lut = srgb_lut().data();
    const float exposure = f.lighting.exposure;
    const PointConsts pc = point_consts(f);

    const i32 x_end = std::min(tile_x0 + i32(kTileSize), i32(f.width));
    const i32 y_end = std::min(tile_y0 + i32(kTileSize), i32(f.height));
    u32 shaded = 0;

    for (i32 py = tile_y0; py < y_end; ++py) {
        u32* out_row = color + usize(py) * stride;
        for (i32 px = tile_x0; px < x_end; ++px) {
            const usize li = tile_local_index(u32(px - tile_x0), u32(py - tile_y0));
            u32 ids[kMaxSamples];
            bool uniform = true;
            for (u32 s = 0; s < kSamples; ++s) {
                ids[s] = tile_visibility[s][li];
                uniform &= ids[s] == ids[0];
            }
            if constexpr (kSamples > 1) {
                if (!uniform) {
                    out_row[px] = resolve_edge_pixel(f, chunk_setups, pc, ids, px, py, lut, shaded);
                    continue;
                }
            }
            // Interior pixel (always, without MSAA): one evaluation at the centre.
            const Vec3 c =
                shade_point(f, chunk_setups, pc, ids[0], float(px) + 0.5f, float(py) + 0.5f, px, py);
            out_row[px] = encode(c, exposure, lut);
            ++shaded;
        }
    }
    return shaded;
}

} // namespace

u32 shade_tile(const ShadeFrame& f, const TriSetup* const* chunk_setups, const u32* const* tile_visibility,
               u32 samples, u32* color, u32 stride, i32 tile_x0, i32 tile_y0) {
    TW_ASSERT(samples == 1 || samples == kMaxSamples);
    return samples == 1
               ? shade_tile_impl<1>(f, chunk_setups, tile_visibility, color, stride, tile_x0, tile_y0)
               : shade_tile_impl<kMaxSamples>(f, chunk_setups, tile_visibility, color, stride, tile_x0,
                                              tile_y0);
}

} // namespace tw
