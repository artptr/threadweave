#pragma once

#include "core/types.hpp"
#include "render/mesh.hpp"

#include <array>

// Construction-time generator for tufted meadow grass, in square tiles that a scene lays out as
// instances (one tile mesh serves many patches of a field, turned and scaled per patch).
namespace tw::demo {

// A tile's tufts in layers of 1/8, 1/8, 1/4 and 1/2 of them: layers 0..l together hold 2^l / 8 of
// the tufts (all of them for the last), spread evenly over the tile.
inline constexpr u32 kGrassLayers = 4;
constexpr u32 grass_layer_first(u32 tufts, u32 layer) { // first tuft of a layer; layer 4 = end
    return layer == 0 ? 0u : tufts >> (kGrassLayers - layer);
}

struct GrassParams {
    u64 seed = 1;
    float size = 4.0f;     // tile edge; tufts are rooted in [-size/2, size/2]^2 around the origin
    float density = 16.0f; // tufts per square metre
    u32 blades_min = 5, blades_max = 10;
    float height = 0.45f;     // mean blade height
    float height_var = 0.45f; // relative spread of tuft heights
    float width = 0.014f;     // blade width at the base
    float spread = 0.06f;     // radius of a tuft's base
    float lean = 0.32f;       // mean lean of a blade from vertical, radians
    float droop = 0.45f;      // how far blades arch over towards their tips
    float normal_up = 0.6f;   // shading normals drawn towards +y by this much (0..1)
    float layer_width = 0.3f; // layer 0's blades are this much wider, tapering to 0 for the last
    u32 coarse_layers = 3;    // the first layers (seen furthest off) have blades of 3 triangles, not 5
    // Flowering stalks: this fraction of the tufts sends up a thin stalk, stalk_height times the
    // tuft's height, ending in a seed head of the top head_length of it.
    float stalks = 0.22f;
    float stalk_height = 1.7f;
    float stalk_width = 0.009f;
    float head_width = 0.032f;
    float head_length = 0.16f;
};

// A square tile of grass standing on y = 0, in layers (kGrassLayers): blades[l] holds the blades
// of layer l's tufts, stalks[l] their flowering stalks (drawn in a material of their own). A scene
// thins the grass with distance by shrinking the layers into the ground one after another, from
// the last: smoothly, where dropping tufts would pop. The tufts are in random order, so every
// layer covers the tile evenly. Blades start a little below y = 0 so they stay rooted on uneven
// ground.
struct GrassTile {
    std::array<Mesh, kGrassLayers> blades, stalks;
    u32 tufts = 0, blade_count = 0, stalk_count = 0;
};

GrassTile make_grass_tile(const GrassParams& p);

} // namespace tw::demo
