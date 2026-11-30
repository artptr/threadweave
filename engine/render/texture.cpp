#include "render/texture.hpp"

#include "core/assert.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace tw {

namespace {

std::array<float, 256> make_srgb_table() {
    std::array<float, 256> t{};
    for (u32 i = 0; i < 256; ++i) {
        const float c = float(i) / 255.0f;
        t[i] = c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
    }
    return t;
}
const std::array<float, 256> kSrgbToLinear = make_srgb_table();

u8 encode_srgb(float linear) {
    const float c = std::clamp(linear, 0.0f, 1.0f);
    const float s = c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
    return u8(std::lround(s * 255.0f));
}
u8 encode_unit(float x) { return u8(std::lround(std::clamp(x, 0.0f, 1.0f) * 255.0f)); }
u8 encode_signed(float x) { return encode_unit(x * 0.5f + 0.5f); }

bool is_pow2(u32 x) { return x != 0 && (x & (x - 1)) == 0; }

// Float planes of one level while building.
struct Planes {
    u32 w = 0, h = 0;
    std::vector<float> r, g, b, a, nx, ny, nz;
    bool normals = false;
};

// Fills the colour and normal of empty texels (alpha 0) from visible neighbours, `passes` texels
// deep. Each pass reads the previous one, so the result does not depend on traversal order.
void dilate(Planes& p, u32 passes) {
    std::vector<u8> filled(usize(p.w) * p.h);
    for (usize i = 0; i < filled.size(); ++i) filled[i] = p.a[i] > 0.0f;
    std::vector<u8> next = filled;
    for (u32 pass = 0; pass < passes; ++pass) {
        bool any = false;
        for (u32 y = 0; y < p.h; ++y)
            for (u32 x = 0; x < p.w; ++x) {
                const usize i = usize(y) * p.w + x;
                if (filled[i]) continue;
                float r = 0, g = 0, b = 0, nx = 0, ny = 0, nz = 0;
                u32 n = 0;
                const i32 dx[4] = {-1, 1, 0, 0}, dy[4] = {0, 0, -1, 1};
                for (int k = 0; k < 4; ++k) {
                    const i32 xx = i32(x) + dx[k], yy = i32(y) + dy[k];
                    if (xx < 0 || yy < 0 || xx >= i32(p.w) || yy >= i32(p.h)) continue;
                    const usize j = usize(yy) * p.w + usize(xx);
                    if (!filled[j]) continue;
                    r += p.r[j];
                    g += p.g[j];
                    b += p.b[j];
                    if (p.normals) {
                        nx += p.nx[j];
                        ny += p.ny[j];
                        nz += p.nz[j];
                    }
                    ++n;
                }
                if (n == 0) continue;
                const float s = 1.0f / float(n);
                p.r[i] = r * s;
                p.g[i] = g * s;
                p.b[i] = b * s;
                if (p.normals) {
                    const Vec3 v = normalize(Vec3{nx, ny, nz});
                    p.nx[i] = v.x;
                    p.ny[i] = v.y;
                    p.nz[i] = v.z;
                }
                next[i] = 1;
                any = true;
            }
        filled = next;
        if (!any) break;
    }
}

float coverage(const std::vector<float>& a, float cutoff) {
    usize n = 0;
    for (const float x : a) n += x >= cutoff;
    return float(n) / float(a.size());
}

// Half-size level: colour and normal averaged weighted by alpha, alpha averaged, then scaled so
// that the fraction of texels passing the cutoff matches `target`.
Planes downsample(const Planes& s, float cutoff, float target) {
    Planes d;
    d.w = std::max(1u, s.w / 2);
    d.h = std::max(1u, s.h / 2);
    d.normals = s.normals;
    const usize n = usize(d.w) * d.h;
    for (std::vector<float>* v : {&d.r, &d.g, &d.b, &d.a}) v->resize(n);
    if (d.normals)
        for (std::vector<float>* v : {&d.nx, &d.ny, &d.nz}) v->resize(n);
    for (u32 y = 0; y < d.h; ++y)
        for (u32 x = 0; x < d.w; ++x) {
            float r = 0, g = 0, b = 0, a = 0, wsum = 0, nx = 0, ny = 0, nz = 0;
            for (u32 k = 0; k < 4; ++k) {
                const u32 sx = std::min(s.w - 1, 2 * x + (k & 1u)), sy = std::min(s.h - 1, 2 * y + (k >> 1));
                const usize j = usize(sy) * s.w + sx;
                const float wgt = s.a[j] + 1e-4f; // all-transparent blocks still average
                r += s.r[j] * wgt;
                g += s.g[j] * wgt;
                b += s.b[j] * wgt;
                if (s.normals) {
                    nx += s.nx[j] * wgt;
                    ny += s.ny[j] * wgt;
                    nz += s.nz[j] * wgt;
                }
                a += s.a[j];
                wsum += wgt;
            }
            const usize i = usize(y) * d.w + x;
            d.r[i] = r / wsum;
            d.g[i] = g / wsum;
            d.b[i] = b / wsum;
            d.a[i] = a * 0.25f;
            if (d.normals) {
                const Vec3 v = normalize(Vec3{nx, ny, nz});
                d.nx[i] = v.x;
                d.ny[i] = v.y;
                d.nz[i] = v.z;
            }
        }
    // Coverage-preserving alpha: bisect the scale (fixed iteration count: deterministic).
    if (target > 0.0f && target < 1.0f) {
        float lo = 0.0f, hi = 16.0f;
        std::vector<float> scaled(n);
        for (int it = 0; it < 24; ++it) {
            const float k = 0.5f * (lo + hi);
            for (usize i = 0; i < n; ++i) scaled[i] = std::min(1.0f, d.a[i] * k);
            (coverage(scaled, cutoff) < target ? lo : hi) = k;
        }
        const float k = 0.5f * (lo + hi);
        for (usize i = 0; i < n; ++i) d.a[i] = std::min(1.0f, d.a[i] * k);
    }
    return d;
}

void store(const Planes& p, TextureLevel& l) {
    l.width = p.w;
    l.height = p.h;
    const usize n = usize(p.w) * p.h;
    for (AlignedArray<u8>* v : {&l.r, &l.g, &l.b, &l.a}) v->resize(n);
    if (p.normals)
        for (AlignedArray<u8>* v : {&l.nx, &l.ny, &l.nz}) v->resize(n);
    for (usize i = 0; i < n; ++i) {
        l.r[i] = encode_srgb(p.r[i]);
        l.g[i] = encode_srgb(p.g[i]);
        l.b[i] = encode_srgb(p.b[i]);
        l.a[i] = encode_unit(p.a[i]);
        if (p.normals) {
            l.nx[i] = encode_signed(p.nx[i]);
            l.ny[i] = encode_signed(p.ny[i]);
            l.nz[i] = encode_signed(p.nz[i]);
        }
    }
}

} // namespace

float srgb_to_linear(u8 c) {
    return kSrgbToLinear[c];
}

Texture Texture::build(const TextureSource& src, float alpha_cutoff, u32 dilate_passes) {
    TW_CHECK(is_pow2(src.width) && is_pow2(src.height));
    TW_CHECK(src.r && src.g && src.b);
    Texture t;
    t.alpha_cutoff_ = alpha_cutoff;
    Planes p;
    p.w = src.width;
    p.h = src.height;
    p.normals = src.nx != nullptr;
    const usize n = usize(p.w) * p.h;
    p.r.assign(src.r, src.r + n);
    p.g.assign(src.g, src.g + n);
    p.b.assign(src.b, src.b + n);
    if (src.a)
        p.a.assign(src.a, src.a + n);
    else
        p.a.assign(n, 1.0f);
    if (p.normals) {
        p.nx.assign(src.nx, src.nx + n);
        p.ny.assign(src.ny, src.ny + n);
        p.nz.assign(src.nz, src.nz + n);
    }
    if (src.a && dilate_passes > 0) dilate(p, dilate_passes);
    const float target = coverage(p.a, alpha_cutoff);
    store(p, t.levels_[0]);
    t.level_count_ = 1;
    while ((p.w > 1 || p.h > 1) && t.level_count_ < kMaxLevels) {
        p = downsample(p, alpha_cutoff, target);
        store(p, t.levels_[t.level_count_++]);
    }
    return t;
}

float Texture::lod(float dudx, float dvdx, float dudy, float dvdy) const {
    const float w = float(width()), h = float(height());
    const float x2 = dudx * dudx * w * w + dvdx * dvdx * h * h;
    const float y2 = dudy * dudy * w * w + dvdy * dvdy * h * h;
    // Up to 4:1 anisotropy: the level of the shorter footprint axis, unless the longer one is
    // over 4 times longer (cards seen nearly edge-on keep detail across them).
    const float r2 = std::max(std::min(x2, y2), std::max(x2, y2) * (1.0f / 16.0f));
    return r2 > 1.0f ? 0.5f * std::log2(r2) : 0.0f;
}

namespace {

struct Bilinear {
    usize i00, i10, i01, i11;
    float fx, fy;
};

Bilinear bilinear(const TextureLevel& l, float u, float v) {
    const float x = std::clamp(u * float(l.width) - 0.5f, 0.0f, float(l.width - 1));
    const float y = std::clamp(v * float(l.height) - 0.5f, 0.0f, float(l.height - 1));
    const u32 x0 = u32(x), y0 = u32(y);
    const u32 x1 = std::min(x0 + 1, l.width - 1), y1 = std::min(y0 + 1, l.height - 1);
    return {usize(y0) * l.width + x0, usize(y0) * l.width + x1, usize(y1) * l.width + x0,
            usize(y1) * l.width + x1, x - float(x0), y - float(y0)};
}

float mix4(const Bilinear& b, float a00, float a10, float a01, float a11) {
    const float top = a00 + (a10 - a00) * b.fx, bottom = a01 + (a11 - a01) * b.fx;
    return top + (bottom - top) * b.fy;
}

TexelSample sample_level(const TextureLevel& l, float u, float v) {
    const Bilinear b = bilinear(l, u, v);
    auto lin = [&](const AlignedArray<u8>& p) {
        return mix4(b, kSrgbToLinear[p[b.i00]], kSrgbToLinear[p[b.i10]], kSrgbToLinear[p[b.i01]],
                    kSrgbToLinear[p[b.i11]]);
    };
    auto raw = [&](const AlignedArray<u8>& p) {
        return mix4(b, float(p[b.i00]), float(p[b.i10]), float(p[b.i01]), float(p[b.i11]));
    };
    TexelSample s;
    s.color = {lin(l.r), lin(l.g), lin(l.b)};
    s.alpha = raw(l.a) * (1.0f / 255.0f);
    if (!l.nx.empty())
        s.normal = {raw(l.nx) * (2.0f / 255.0f) - 1.0f, raw(l.ny) * (2.0f / 255.0f) - 1.0f,
                    raw(l.nz) * (2.0f / 255.0f) - 1.0f};
    else
        s.normal = {0.0f, 0.0f, 1.0f};
    return s;
}

} // namespace

TexelSample Texture::sample(float u, float v, float lod) const {
    const float l = std::clamp(lod, 0.0f, float(level_count_ - 1));
    const u32 l0 = u32(l);
    const float f = l - float(l0);
    TexelSample s = sample_level(levels_[l0], u, v);
    if (f > 0.0f && l0 + 1 < level_count_) {
        const TexelSample t = sample_level(levels_[l0 + 1], u, v);
        s.color = s.color + (t.color - s.color) * f;
        s.alpha = s.alpha + (t.alpha - s.alpha) * f;
        s.normal = s.normal + (t.normal - s.normal) * f;
    }
    // Filtering can cancel opposite normals (needles turned both ways); then face out.
    const float l2 = dot(s.normal, s.normal);
    s.normal = l2 > 1e-6f ? s.normal * (1.0f / std::sqrt(l2)) : Vec3{0.0f, 0.0f, 1.0f};
    return s;
}

u8 Texture::alpha_texel(u32 level, float u, float v) const {
    const TextureLevel& l = levels_[std::min(level, level_count_ - 1)];
    const i32 x = std::clamp(i32(std::floor(u * float(l.width))), 0, i32(l.width) - 1);
    const i32 y = std::clamp(i32(std::floor(v * float(l.height))), 0, i32(l.height) - 1);
    return l.a[usize(y) * l.width + usize(x)];
}

} // namespace tw
