#pragma once

#include "core/aligned_array.hpp"
#include "core/types.hpp"
#include "math/vec.hpp"

namespace tw {

// One level of a Texture: 8-bit planes of `width` x `height` texels, row-major (y down).
// Colour is sRGB-encoded (decoded to linear when sampled), alpha linear; the optional normal
// planes hold n * 0.5 + 0.5 in the texture's tangent frame (x along +u, y along +v, z out of the
// front face of the surface it lies on).
struct TextureLevel {
    u32 width = 0, height = 0;
    AlignedArray<u8> r, g, b, a;
    AlignedArray<u8> nx, ny, nz; // empty without normals
};

// Linear float planes a Texture is built from (row-major, `width` x `height`, powers of two).
// `a` nullptr: opaque. `nx` nullptr: no normals (then ny, nz are ignored).
struct TextureSource {
    u32 width = 0, height = 0;
    const float* r = nullptr;
    const float* g = nullptr;
    const float* b = nullptr;
    const float* a = nullptr;
    const float* nx = nullptr;
    const float* ny = nullptr;
    const float* nz = nullptr;
};

struct TexelSample {
    Vec3 color;   // linear
    float alpha;  // 0..1
    Vec3 normal;  // unit, tangent frame; (0, 0, 1) without normals or where filtering cancels them
};

// A mip-mapped texture, built once at scene construction (never in the frame loop). Sampling is
// pure float math in a fixed order, so it is deterministic. Addressing clamps to the edge.
//
// Mip levels average 2x2 texels weighted by alpha, so the colour and normal of cut-out texels do
// not bleed into the visible ones; colour under fully transparent level-0 texels is first filled
// in from their visible neighbours (dilation), so bilinear filtering at a cutout edge does not
// darken it. Alpha mips preserve coverage: each level's alpha is scaled so the fraction of texels
// passing `alpha_cutoff` matches level 0 (Castano 2010), or cut-out foliage thins out with
// distance.
class Texture {
public:
    Texture() = default;

    static Texture build(const TextureSource& src, float alpha_cutoff = 0.5f, u32 dilate_passes = 8);

    u32 width() const { return levels_[0].width; }
    u32 height() const { return levels_[0].height; }
    u32 level_count() const { return level_count_; }
    bool has_normals() const { return !levels_[0].nx.empty(); }
    float alpha_cutoff() const { return alpha_cutoff_; }
    const TextureLevel& level(u32 i) const { return levels_[i]; }

    // Fractional mip level for a pixel footprint given by the screen derivatives of (u, v): that
    // of the footprint's shorter axis, or of a quarter of its longer one if that is larger (up
    // to 4:1 anisotropy, so surfaces seen at a grazing angle do not blur across).
    float lod(float dudx, float dvdx, float dudy, float dvdy) const;
    // Trilinear sample (bilinear on the two nearest levels) at fractional level `lod`.
    TexelSample sample(float u, float v, float lod) const;
    // Alpha of the nearest texel of a level, 0..255 (the cutout test).
    u8 alpha_texel(u32 level, float u, float v) const;

    static constexpr u32 kMaxLevels = 14;

private:
    TextureLevel levels_[kMaxLevels];
    u32 level_count_ = 0;
    float alpha_cutoff_ = 0.5f;
};

// sRGB-encoded byte to linear (table).
float srgb_to_linear(u8 c);

} // namespace tw
