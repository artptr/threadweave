#pragma once

#include "core/types.hpp"
#include "math/vec.hpp"
#include "render/raster.hpp"

namespace tw {

enum Material : u32 {
    kMaterialMetal = 0,   // glossy coloured metal with rim light
    kMaterialChecker = 1, // ground: checker pattern with contact shadow under the origin
};

struct Lighting {
    Vec3 key_dir{0.4f, 0.8f, 0.35f}; // towards the light, normalized by the pipeline
    Vec3 key_color{1.6f, 1.45f, 1.25f};
    Vec3 fill_dir{-0.6f, 0.3f, -0.5f};
    Vec3 fill_color{0.25f, 0.35f, 0.6f};
    Vec3 sky_zenith{0.08f, 0.18f, 0.45f};
    Vec3 sky_horizon{0.55f, 0.52f, 0.56f};
    Vec3 ground_ambient{0.12f, 0.10f, 0.09f};
    float fog_density = 0.035f;
    float exposure = 1.0f;
};

// Per-frame constants the deferred shading pass needs to reconstruct view rays and positions.
struct ShadeFrame {
    Lighting lighting;
    Vec3 camera_pos;
    Vec3 cam_forward, cam_right, cam_up; // camera basis, world space
    float tan_half_fovy = 0.5f;
    float aspect = 1.0f;
    u32 width = 0, height = 0;
};

// Two-level triangle id stored in the visibility buffer: (setup chunk, index within chunk).
inline constexpr u32 kTriIdLocalBits = 22;
inline constexpr u32 kTriIdMaxChunks = 1u << (32 - kTriIdLocalBits);
inline constexpr u32 make_tri_id(u32 chunk, u32 local) { return (chunk << kTriIdLocalBits) | local; }

// Resolves the visibility buffer of one tile into final sRGB colour.
// `chunk_setups[chunk]` points at that chunk's TriSetup array. `tile_visibility` is the tile's
// block-linear visibility (Framebuffer::tile_visibility); `color` is the linear colour plane.
void shade_tile(const ShadeFrame& frame, const TriSetup* const* chunk_setups, const u32* tile_visibility,
                u32* color, u32 stride, i32 tile_x0, i32 tile_y0);

} // namespace tw
