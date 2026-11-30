#pragma once

#include "core/types.hpp"
#include "render/mesh.hpp"

#include <array>

// Procedural firs, built at scene construction. Unlike the broadleaf generator (tree_gen.hpp) a
// fir needs no growth simulation: its form is a rule. A straight trunk runs to a spire; branches
// leave it in whorls, one per year of growth, longer the older the whorl (a narrow cone), rising
// near the top and sagging below with their tips turned up. Each branch carries side shoots in
// pairs, each side shoot pairs of smaller shoots spread like the barbs of a feather, and every
// shoot carries needles all around it, turned up off the underside (bottlebrush, as on a spruce).
// Low in a dense stand only bare dead twigs remain on the trunk.
//
// Levels of detail on the same skeleton (`detail`): every needle; a baked picture of each side
// shoot on a cutout card; a flat card per side shoot.
namespace tw::demo {

inline constexpr u32 kFirNeedleKinds = 3; // spray meshes (one material each): shade, mid, new growth

// Baked pictures of side shoots (detail 1): each card shows one, seen from above. A picture spans
// along the shoot from -kCardBack to kCardFront times its length (u, left to right) and across it
// +-kCardHalfWidth times its length (v, from the shoot's left to its right as seen from above).
inline constexpr float kCardBack = 0.05f, kCardFront = 1.05f, kCardHalfWidth = 0.275f;
struct ShootPictures {
    static constexpr u32 kVariants = 8;
    float length[kVariants] = {}; // shoot length in each picture, increasing
    float rect[kVariants][4] = {}; // texture rectangle u0, v0, u1, v1 of each picture
    float plain_rect[4] = {};      // a shoot with needles only (branch axes, the spire)
};

struct FirParams {
    u64 seed = 1;
    float height = 22.0f;
    float crown_base = 3.0f;   // lowest living whorl
    float crown_radius = 3.4f; // longest branch
    float trunk_radius = 0.32f;
    float whorl_step = 0.5f; // vertical distance between whorls
    u32 whorl_branches = 6;
    float shoot_step = 0.24f; // side shoot pairs along a branch
    float sub_step = 0.1f;    // third-order shoot pairs along a side shoot
    float droop = 0.55f;       // sag of the lowest branches
    u32 trunk_sides = 10;
    u32 branch_sides = 4; // 0: branches carry no bark (they are hidden by the sprays)
    // 0: every needle; 1: a textured cutout card per side shoot showing it with everything on it
    // (`pictures`, the nearest length), and per needled shoot of a branch axis; 2: a flat card per
    // side shoot, as wide as its third-order shoots reach, times card_scale.
    u32 detail = 0;
    const ShootPictures* pictures = nullptr; // detail 1
    float needle_length = 0.045f;
    float needle_step = 0.04f; // along a shoot
    u32 needles_per_step = 4;
    float needle_width = 0.005f; // at the twig (a real needle is ~1.5 mm: wider reads at a distance)
    float card_scale = 1.0f;
    bool dead_twigs = true;  // bare twigs on the trunk below the crown
    float normal_bend = 0.55f; // shading normals bent towards the crown's outward direction
};

struct Fir {
    Mesh bark;
    std::array<Mesh, kFirNeedleKinds> needles;
    // Shadow proxies of the sprays: one inscribed triangle each, with both windings.
    std::array<Mesh, kFirNeedleKinds> needle_shadow;
    u32 branches = 0, sprays = 0; // sprays: shoots (or cards) carrying needles
};

Fir grow_fir(const FirParams& params);

// One side shoot of `length` (with its third-order shoots unless `plain`) as needles, the way
// grow_fir draws it at detail 0: from the origin along +x, upper side +y. For baking pictures.
Mesh side_shoot_needles(const FirParams& params, float length, u64 seed, bool plain);

} // namespace tw::demo
