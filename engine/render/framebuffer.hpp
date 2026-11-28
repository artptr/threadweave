#pragma once

#include "core/aligned_array.hpp"
#include "core/types.hpp"
#include "math/vec.hpp"

namespace tw {

inline constexpr u32 kTileSize = 64;  // screen tile owned by one job; 64x64 depth+id = 32 KiB
inline constexpr u32 kBlockSize = 8;  // raster block for hierarchical reject/accept
inline constexpr u32 kTilePixels = kTileSize * kTileSize;
inline constexpr u32 kBlockPixels = kBlockSize * kBlockSize;
inline constexpr u32 kBlocksPerTileRow = kTileSize / kBlockSize;
inline constexpr u32 kNoTriangle = 0xFFFFFFFFu;

// Multisample anti-aliasing: coverage and depth are resolved per sample, shading once per distinct
// triangle per pixel. 4x uses the rotated-grid pattern below; 1 = no MSAA (sample at the centre).
inline constexpr u32 kMaxSamples = 4;
// Offsets from the pixel centre in 1/16 pixel (the snapping grid, so per-sample edge functions
// stay exact integers). Rotated grid: every row and column of the 4x4 sub-grid holds one sample.
inline constexpr i32 kSampleOffsets4[kMaxSamples][2] = {{-2, -6}, {6, -2}, {-6, 2}, {2, 6}};
inline constexpr i32 kSampleOffsets1[1][2] = {{0, 0}};
inline constexpr i32 kSampleMargin4 = 6; // largest |offset| of the 4x pattern, in 1/16 pixel
inline constexpr const i32 (*sample_offsets(u32 samples))[2] {
    return samples == 1 ? kSampleOffsets1 : kSampleOffsets4;
}

// Offset of pixel (lx, ly) inside one block-linear tile (0 <= lx, ly < kTileSize):
// 8x8 blocks stored contiguously in row-major block order, pixels row-major inside a block.
// An 8x8 raster block is therefore 64 consecutive elements: one flat, vectorizable loop.
constexpr u32 tile_local_index(u32 lx, u32 ly) {
    return ((ly / kBlockSize) * kBlocksPerTileRow + lx / kBlockSize) * kBlockPixels + (ly % kBlockSize) * kBlockSize +
           lx % kBlockSize;
}

// Offset of texel (x, y) in a tiled block-linear plane `tiles_x` tiles wide splits into a column
// part and a row part: index = tiled_col(x) + tiled_row(y, tiles_x). A filter footprint then needs
// one index computation per column and per row instead of one per texel.
constexpr u32 tiled_col(u32 x) {
    return (x / kTileSize) * kTilePixels + tile_local_index(x % kTileSize, 0);
}
constexpr u32 tiled_row(u32 y, u32 tiles_x) {
    return (y / kTileSize) * tiles_x * kTilePixels + tile_local_index(0, y % kTileSize);
}

// Render target, padded up to whole tiles so the rasterizer always processes full 8x8 blocks
// without edge-of-screen branches. Pixels in the padding are scratch and never presented.
//
// color:      linear rows (`stride` pixels per row), packed 0x00RRGGBB
//             (matches SDL_PIXELFORMAT_XRGB8888 on little-endian)
// depth:      tiled block-linear (see tile_local_index); reverse-Z (1 = near, 0 = infinity),
//             depth test is GREATER
// visibility: tiled block-linear; id of the triangle covering the pixel, kNoTriangle if none
//
// With samples() == 4 depth and visibility above hold sample 0 (so depth_at / visibility_at and
// SSAO read one representative sample per pixel), samples 1..3 live in extra planes of the same
// tiled layout, [tile][sample - 1][kTilePixels]; see tile_sample_depth / tile_sample_visibility.
//
// hdr (optional, enable_hdr): full-precision linear colour, three float planes (r, g, b) in
//             linear rows like color; what the tonemap takes (scene colour times
//             Lighting::exposure). When enabled, shading writes it and a post pass (bloom, then
//             tonemap and sRGB) fills color from it. MSAA edge pixels hold the inverse tonemap of
//             their resolved colour, so the tonemap of hdr is the antialiased display colour.
//
// Tiles are stored contiguously in row-major tile order, kTilePixels elements each.
class Framebuffer {
public:
    Framebuffer() = default;
    Framebuffer(u32 width, u32 height, u32 samples = 1) { resize(width, height, samples); }

    void resize(u32 width, u32 height, u32 samples = 1); // samples: 1 or 4

    u32 width() const { return width_; }
    u32 height() const { return height_; }
    u32 stride() const { return stride_; }           // colour pixels per row, multiple of kTileSize
    u32 padded_height() const { return padded_h_; }  // multiple of kTileSize
    u32 tiles_x() const { return stride_ / kTileSize; }
    u32 tiles_y() const { return padded_h_ / kTileSize; }
    u32 tile_count() const { return tiles_x() * tiles_y(); }
    u32 samples() const { return samples_; }

    // Index of pixel (x, y) in the tiled depth / visibility planes.
    usize tiled_index(u32 x, u32 y) const {
        const usize tile = usize(y / kTileSize) * tiles_x() + x / kTileSize;
        return tile * kTilePixels + tile_local_index(x % kTileSize, y % kTileSize);
    }

    u32* color() { return color_.data(); }
    const u32* color() const { return color_.data(); }

    float* tile_depth(u32 tile) { return depth_.data() + usize(tile) * kTilePixels; }
    u32* tile_visibility(u32 tile) { return visibility_.data() + usize(tile) * kTilePixels; }
    const u32* tile_visibility(u32 tile) const { return visibility_.data() + usize(tile) * kTilePixels; }

    // Sample s (< samples()) of a tile; sample 0 is tile_depth / tile_visibility.
    float* tile_sample_depth(u32 tile, u32 s) {
        return s == 0 ? tile_depth(tile) : sample_depth_.data() + extra_offset(tile, s);
    }
    u32* tile_sample_visibility(u32 tile, u32 s) {
        return s == 0 ? tile_visibility(tile) : sample_visibility_.data() + extra_offset(tile, s);
    }
    const u32* tile_sample_visibility(u32 tile, u32 s) const {
        return s == 0 ? tile_visibility(tile) : sample_visibility_.data() + extra_offset(tile, s);
    }

    const float* depth() const { return depth_.data(); }         // whole plane, tile after tile
    const u32* visibility() const { return visibility_.data(); } // whole plane, tile after tile

    // Full-precision colour planes (see above). Off until enabled; the pipeline enables them when a
    // frame needs them (Lighting::bloom). Survives resize.
    void enable_hdr();
    bool hdr_enabled() const { return hdr_enabled_; }
    float* hdr(u32 channel) { return hdr_[channel].data(); }
    const float* hdr(u32 channel) const { return hdr_[channel].data(); }
    Vec3 hdr_at(u32 x, u32 y) const {
        const usize i = usize(y) * stride_ + x;
        return {hdr_[0][i], hdr_[1][i], hdr_[2][i]};
    }

    float depth_at(u32 x, u32 y) const { return depth_[tiled_index(x, y)]; }
    u32 visibility_at(u32 x, u32 y) const { return visibility_[tiled_index(x, y)]; }

private:
    usize extra_offset(u32 tile, u32 s) const {
        return (usize(tile) * (samples_ - 1) + (s - 1)) * kTilePixels;
    }

    u32 width_ = 0, height_ = 0, stride_ = 0, padded_h_ = 0, samples_ = 1;
    AlignedArray<u32> color_;
    AlignedArray<float> depth_;
    AlignedArray<u32> visibility_;
    AlignedArray<float> sample_depth_;    // samples 1..samples_-1
    AlignedArray<u32> sample_visibility_; // samples 1..samples_-1
    bool hdr_enabled_ = false;
    AlignedArray<float> hdr_[3]; // r, g, b
};

inline constexpr u32 pack_rgb(u32 r, u32 g, u32 b) { return (r << 16) | (g << 8) | b; }

} // namespace tw
