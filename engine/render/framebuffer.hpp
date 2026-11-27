#pragma once

#include "core/aligned_array.hpp"
#include "core/types.hpp"

namespace tw {

inline constexpr u32 kTileSize = 64;  // screen tile owned by one job; 64x64 depth+id = 32 KiB
inline constexpr u32 kBlockSize = 8;  // raster block for hierarchical reject/accept
inline constexpr u32 kTilePixels = kTileSize * kTileSize;
inline constexpr u32 kBlockPixels = kBlockSize * kBlockSize;
inline constexpr u32 kBlocksPerTileRow = kTileSize / kBlockSize;
inline constexpr u32 kNoTriangle = 0xFFFFFFFFu;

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
// Tiles are stored contiguously in row-major tile order, kTilePixels elements each.
class Framebuffer {
public:
    Framebuffer() = default;
    Framebuffer(u32 width, u32 height) { resize(width, height); }

    void resize(u32 width, u32 height);

    u32 width() const { return width_; }
    u32 height() const { return height_; }
    u32 stride() const { return stride_; }           // colour pixels per row, multiple of kTileSize
    u32 padded_height() const { return padded_h_; }  // multiple of kTileSize
    u32 tiles_x() const { return stride_ / kTileSize; }
    u32 tiles_y() const { return padded_h_ / kTileSize; }
    u32 tile_count() const { return tiles_x() * tiles_y(); }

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

    const float* depth() const { return depth_.data(); }         // whole plane, tile after tile
    const u32* visibility() const { return visibility_.data(); } // whole plane, tile after tile

    float depth_at(u32 x, u32 y) const { return depth_[tiled_index(x, y)]; }
    u32 visibility_at(u32 x, u32 y) const { return visibility_[tiled_index(x, y)]; }

private:
    u32 width_ = 0, height_ = 0, stride_ = 0, padded_h_ = 0;
    AlignedArray<u32> color_;
    AlignedArray<float> depth_;
    AlignedArray<u32> visibility_;
};

inline constexpr u32 pack_rgb(u32 r, u32 g, u32 b) { return (r << 16) | (g << 8) | b; }

} // namespace tw
