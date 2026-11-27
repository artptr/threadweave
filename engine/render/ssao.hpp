#pragma once

#include "core/types.hpp"
#include "math/vec.hpp"
#include "render/framebuffer.hpp"
#include "render/raster.hpp"
#include "render/shading.hpp"

#include <algorithm>
#include <cmath>

namespace tw {

// Screen-space ambient occlusion, two passes over screen tiles after the whole frame is
// rasterized (both read depth across tile borders), then a depth-aware upsample while shading:
//
//   ssao_tile       half resolution: for the pixel (2 hx, 2 hy), kAoSamples depth samples on a
//                   spiral disc of world radius AoSettings::radius around it, each occluding by
//                   how far above the tangent plane it lies (normal from the visibility buffer),
//                   fading out with distance. The spiral's rotation and radial offset cycle over a
//                   4x4 pattern of texels, so neighbouring texels sample different directions.
//   ssao_blur_tile  5x5 depth-aware box (end taps half weight), which spans exactly one period of
//                   the 4x4 pattern in each axis and so averages all 16 rotations (16 x kAoSamples
//                   directions) while keeping depth edges.
//   ssao_at         in shading: bilinear between the pixel's half-resolution neighbours, weighted
//                   by depth similarity.
//
// Each tile writes only its own texels (kAoTileSize^2 per screen tile) and the passes read
// earlier passes' complete planes, so the result does not depend on the thread count.
inline constexpr int kAoSamples = 12;
inline constexpr u32 kAoTileSize = kTileSize / 2; // half-resolution texels per screen tile side

struct AoFrame {
    AoSettings settings;
    Vec3 cam_right, cam_up, cam_forward; // camera basis, world space
    float near_z = 0.05f;
    float tan_half_fovy = 0.5f, aspect = 1.0f;
    u32 width = 0, height = 0;       // full-resolution frame
    u32 tiles_x = 0;                 // screen tiles per row
    const float* depth = nullptr;    // Framebuffer::depth(), tiled block-linear
    const u32* visibility = nullptr; // Framebuffer::visibility(), tiled block-linear
    // Half-resolution planes, linear rows of `stride` floats (see AoView).
    float* raw = nullptr;        // ssao_tile output
    float* ao = nullptr;         // ssao_blur_tile output
    float* view_depth = nullptr; // ssao_tile output
    u32 stride = 0, half_width = 0, half_height = 0;
};

// Unfiltered AO and view depth for the half-resolution texels of one screen tile.
void ssao_tile(const AoFrame& f, const TriSetup* const* chunk_setups, u32 tile);
// Filtered AO for the half-resolution texels of one screen tile; reads `raw` around them.
void ssao_blur_tile(const AoFrame& f, u32 tile);

// Relative depth difference at which neighbours stop contributing to the blur and upsample.
inline constexpr float kAoDepthTolerance = 0.06f;

// Ambient occlusion at pixel (px, py) whose view depth is d. Bilinear over the half-resolution
// texels around it (pixel 2 hx sits exactly on texel hx), each tap weighted down as its depth
// departs from d. The small floor keeps the sum positive where every tap is across an edge.
TW_FORCEINLINE float ssao_at(const AoView& v, i32 px, i32 py, float d) {
    const u32 hx = u32(px) >> 1, hy = u32(py) >> 1;
    const u32 hx1 = std::min(hx + 1, v.width - 1), hy1 = std::min(hy + 1, v.height - 1);
    const float fx = (px & 1) ? 0.5f : 0.0f, fy = (py & 1) ? 0.5f : 0.0f;
    const u32 xs[2] = {hx, hx1}, ys[2] = {hy, hy1};
    const float wx[2] = {1.0f - fx, fx}, wy[2] = {1.0f - fy, fy};
    const float inv_tol = 1.0f / (kAoDepthTolerance * d);
    float sum = 0.0f, wsum = 0.0f;
    for (int j = 0; j < 2; ++j)
        for (int k = 0; k < 2; ++k) {
            const usize o = usize(ys[j]) * v.stride + xs[k];
            const float w = wy[j] * wx[k] * std::max(1e-3f, 1.0f - std::fabs(v.view_depth[o] - d) * inv_tol);
            sum += w * v.ao[o];
            wsum += w;
        }
    return sum / wsum;
}

} // namespace tw
