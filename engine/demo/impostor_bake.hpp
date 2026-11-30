#pragma once

#include "render/pipeline.hpp"
#include "render/texture.hpp"

#include <span>

// Impostor baking: pictures of geometry rendered by the engine itself (Pipeline::capture) into
// a texture atlas, at scene construction, for cards that stand in for that geometry.
namespace tw::demo {

// One picture: the geometry seen along `forward` (unit, from the eye towards it), image up
// along `up` (made perpendicular to forward), centred on `centre`, `half_height` world units
// from the centre to the top edge (the width follows from the frame's aspect).
struct BakeView {
    Vec3 centre;
    Vec3 forward{0, 0, -1};
    Vec3 up{0, 1, 0};
    float half_height = 1.0f;
};

struct BakeSettings {
    u32 frame_width = 128, frame_height = 128; // texels per picture
    u32 columns = 1;                           // pictures per atlas row (atlas: power-of-two sides)
    u32 supersample = 2;                       // rendered at this many times the texel size, 4x MSAA
    float alpha_cutoff = 0.5f;
    unsigned threads = 0; // 0: all hardware threads
};

// Where picture `index` lies in the atlas, in texture coordinates.
struct FrameRect {
    float u0, v0, u1, v1;
};
FrameRect bake_frame_rect(u32 index, u32 atlas_width, u32 atlas_height, const BakeSettings& s);

// Renders one picture per view into an atlas of atlas_width x atlas_height texels (powers of
// two, room for every frame) and builds a mip-mapped Texture: colour = albedo, alpha = coverage,
// normals in each picture's tangent frame (x right, y down the image, z towards the eye), so a
// card facing the eye with u to the right and v down shades like the geometry did. The camera is
// far away with a narrow field (all but orthographic). Deterministic for any thread count.
Texture bake_atlas(std::span<const MeshInstance> instances, std::span<const MaterialDesc> materials,
                   std::span<const Texture> textures, std::span<const BakeView> views, u32 atlas_width,
                   u32 atlas_height, const BakeSettings& settings);

} // namespace tw::demo
