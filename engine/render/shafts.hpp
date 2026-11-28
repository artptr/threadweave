#pragma once

#include "core/types.hpp"
#include "math/vec.hpp"
#include "render/framebuffer.hpp"
#include "render/shading.hpp"
#include "render/ssao.hpp"

#include <algorithm>
#include <cmath>

namespace tw {

// Volumetric light shafts (Lighting::shafts): the key light scattered towards the eye by the air
// along each view ray, with the air in the sun's shadow left dark, so light through windows and
// between columns shows as beams. Two passes over screen tiles after the whole frame is
// rasterized, then a depth-aware upsample while shading, laid out like SSAO (ssao.hpp):
//
//   shafts_tile       half resolution: for the pixel (2 hx, 2 hy), ShaftSettings::steps points
//                     along its view ray from the camera to the visible surface (at most
//                     max_distance), each looked up in the finest sun cascade that contains it
//                     (one texel, lit or not, times the coloured transmittance of transparent
//                     casters in front of it), weighted by the Henyey-Greenstein phase and the
//                     fog's extinction. The steps' offset along the ray cycles over a 4x4 pattern
//                     of texels, so neighbours sample between each other's steps.
//   shafts_blur_tile  5x5 depth-aware box with half-weight end taps, as ssao_blur_tile: spans one
//                     period of the pattern per axis, so every texel averages all 16 offsets
//                     (16 x steps points along the ray) without noise.
//   shafts_at         in shading: bilinear between the half-resolution neighbours, weighted by
//                     depth similarity; added to the shaded colour before the tonemap.
//
// Each tile writes only its own texels and the passes read earlier passes' complete planes, so
// the result does not depend on the thread count.
struct ShaftFrame {
    ShaftSettings settings;
    const ShadowFrame* shadow = nullptr; // sun cascades (and coloured transmittance) of the frame
    Vec3 key_dir;                        // towards the light, normalized
    Vec3 key_color;
    float fog_density = 0.0f; // extinction along the ray
    Vec3 camera_pos, cam_right, cam_up, cam_forward;
    float near_z = 0.05f;
    float tan_half_fovy = 0.5f, aspect = 1.0f;
    u32 width = 0, height = 0;    // full-resolution frame
    u32 tiles_x = 0;              // screen tiles per row
    const float* depth = nullptr; // Framebuffer::depth(), tiled block-linear
    // Half-resolution planes, linear rows of `stride` floats (see ShaftView).
    float* raw[3] = {};          // shafts_tile output, r, g, b
    float* out[3] = {};          // shafts_blur_tile output
    float* view_depth = nullptr; // shafts_tile output (kAoSky for background)
    u32 stride = 0, half_width = 0, half_height = 0;
};

// Unfiltered in-scattered light and view depth for the half-resolution texels of one screen tile.
void shafts_tile(const ShaftFrame& f, u32 tile);
// Filtered light for the half-resolution texels of one screen tile; reads `raw` around them.
void shafts_blur_tile(const ShaftFrame& f, u32 tile);

// Relative depth difference at which neighbours stop contributing to the blur and upsample. Much
// looser than AO's: the in-scattered light changes slowly with distance, and a tight tolerance
// would leave the step pattern on floors seen at grazing angles.
inline constexpr float kShaftDepthTolerance = 0.25f;

// Light shafts at pixel (px, py) whose view depth is d (kAoSky for background), as ssao_at.
TW_FORCEINLINE Vec3 shafts_at(const ShaftView& v, i32 px, i32 py, float d) {
    const u32 hx = u32(px) >> 1, hy = u32(py) >> 1;
    const u32 hx1 = std::min(hx + 1, v.width - 1), hy1 = std::min(hy + 1, v.height - 1);
    const float fx = (px & 1) ? 0.5f : 0.0f, fy = (py & 1) ? 0.5f : 0.0f;
    const u32 xs[2] = {hx, hx1}, ys[2] = {hy, hy1};
    const float wx[2] = {1.0f - fx, fx}, wy[2] = {1.0f - fy, fy};
    const float inv_tol = 1.0f / (kShaftDepthTolerance * d);
    Vec3 sum{};
    float wsum = 0.0f;
    for (int j = 0; j < 2; ++j)
        for (int k = 0; k < 2; ++k) {
            const usize o = usize(ys[j]) * v.stride + xs[k];
            const float w = wy[j] * wx[k] * std::max(1e-3f, 1.0f - std::fabs(v.view_depth[o] - d) * inv_tol);
            sum += Vec3{v.rgb[0][o], v.rgb[1][o], v.rgb[2][o]} * w;
            wsum += w;
        }
    return sum * (1.0f / wsum);
}

} // namespace tw
