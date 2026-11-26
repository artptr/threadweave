#pragma once

#include "core/aligned_array.hpp"
#include "core/types.hpp"

namespace tw {

inline constexpr u32 kTileSize = 64;  // screen tile owned by one job; 64x64 depth+id = 32 KiB
inline constexpr u32 kBlockSize = 8;  // raster block for hierarchical reject/accept
inline constexpr u32 kNoTriangle = 0xFFFFFFFFu;

// Render target. All planes share one row stride and are padded up to whole tiles, so the
// rasterizer can always process full 8x8 blocks without edge-of-screen branches. Pixels in the
// padding are scratch and never presented.
//
// color:      packed 0x00RRGGBB (matches SDL_PIXELFORMAT_XRGB8888 on little-endian)
// depth:      reverse-Z (1 = near plane, 0 = infinity), test is GREATER
// visibility: id of the triangle covering the pixel (visibility buffer), kNoTriangle if none
class Framebuffer {
public:
    Framebuffer() = default;
    Framebuffer(u32 width, u32 height) { resize(width, height); }

    void resize(u32 width, u32 height);

    u32 width() const { return width_; }
    u32 height() const { return height_; }
    u32 stride() const { return stride_; }           // pixels per row, multiple of kTileSize
    u32 padded_height() const { return padded_h_; }  // multiple of kTileSize
    u32 tiles_x() const { return stride_ / kTileSize; }
    u32 tiles_y() const { return padded_h_ / kTileSize; }
    u32 tile_count() const { return tiles_x() * tiles_y(); }

    u32* color() { return color_.data(); }
    const u32* color() const { return color_.data(); }
    float* depth() { return depth_.data(); }
    const float* depth() const { return depth_.data(); }
    u32* visibility() { return visibility_.data(); }
    const u32* visibility() const { return visibility_.data(); }

private:
    u32 width_ = 0, height_ = 0, stride_ = 0, padded_h_ = 0;
    AlignedArray<u32> color_;
    AlignedArray<float> depth_;
    AlignedArray<u32> visibility_;
};

inline constexpr u32 pack_rgb(u32 r, u32 g, u32 b) { return (r << 16) | (g << 8) | b; }

} // namespace tw
