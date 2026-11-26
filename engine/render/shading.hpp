#pragma once

#include "core/types.hpp"
#include "math/vec.hpp"
#include "render/raster.hpp"

#include <span>

namespace tw {

// How a material is shaded. Each model reads the MaterialDesc fields noted next to it.
enum class ShadingModel : u32 {
    kMetal,    // base, specular, rim_color * rim (fresnel-ish rim)
    kChecker,  // base * checker tone, specular; contact shadow under the origin
    kTerrain,  // base tints grass/rock/sand/snow; param[0] beach top height, param[1] snow line
    kWater,    // base = deep colour, specular; param[0] reflectance at normal incidence;
               // animated waves (Lighting::time) reflecting the sky
    kStone,    // base, specular, marble veins; param[2] > 0 adds polar floor tiles around
               // (param[0], param[1]) with ring spacing param[2] and param[3] tiles in the first ring
    kFoliage,  // base, specular; wrapped diffuse and low-frequency colour variation
    kMatte,    // base, specular
    kCrystal,  // base, specular, rim_color * rim; param[0] self-illumination
    kEmissive, // base * param[0] glow plus a white-hot core of strength param[1]; unlit
};

struct MaterialDesc {
    ShadingModel model = ShadingModel::kMatte;
    Vec3 base{0.5f, 0.5f, 0.5f};
    float specular = 0.0f; // key-light Blinn highlight strength
    Vec3 rim_color{};
    float rim = 0.0f;
    float param[4] = {};   // model-specific, see ShadingModel
};

// Indices into default_materials(), used when Lighting::materials is empty.
enum Material : u32 {
    kMaterialMetal = 0,   // glossy coloured metal with rim light
    kMaterialChecker = 1, // ground: checker pattern with contact shadow under the origin
};
std::span<const MaterialDesc> default_materials();

inline constexpr u32 kMaxPointLights = 8;

struct PointLight {
    Vec3 position{};
    Vec3 color{};          // intensity at distance ~1
    float radius = 1.0f;   // influence ends smoothly here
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
    // > 0: fog density falls off as exp(-falloff * (y - fog_base_height)) (analytic height fog).
    float fog_height_falloff = 0.0f;
    float fog_base_height = 0.0f;
    float fog_sun_scatter = 0.0f; // tints fog towards key_color when looking at the sun
    float exposure = 1.0f;
    float time = 0.0f;            // seconds; animates procedural materials (water)

    PointLight points[kMaxPointLights];
    u32 point_count = 0;

    // Material table indexed by MeshInstance::material. Empty -> default_materials().
    // The scene owns the storage; it must outlive the render call.
    std::span<const MaterialDesc> materials;
};

// Per-frame constants the deferred shading pass needs to reconstruct view rays and positions.
struct ShadeFrame {
    Lighting lighting;                // materials resolved (never empty)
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
