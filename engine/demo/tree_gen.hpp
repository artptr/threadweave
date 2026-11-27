#pragma once

#include "core/types.hpp"
#include "math/vec.hpp"
#include "render/mesh.hpp"

#include <array>
#include <vector>

// Procedural broadleaf trees, built at scene construction.
//
// The branching skeleton grows by space colonization (Runions et al. 2007): attraction points
// fill the crown envelope, denser towards its surface, and shoots grow from the trunk towards the
// points near them, one internode per round, until every point is reached. Branches therefore
// fork where the free space around them splits, compete for room and thin out in the shaded
// interior, like real crowns. Branch radii follow the pipe model (r^n of a branch = the sum over
// what it carries, Leonardo's rule), so limbs taper from a flared, buttressed trunk down to twigs.
// Leaves are individual folded blades on short petioles, in clusters at the twig tips and along
// the last internodes, turned outwards and upwards towards the light.
namespace tw::demo {

inline constexpr u32 kTreeLeafKinds = 3; // leaf meshes per group (one material each)

struct TreeParams {
    u64 seed = 1;
    // Crown envelope: from crown_base up to height, widest (crown_radius) at crown_bulge of the
    // way up; lobes makes the outline irregular. Leaning shifts the crown sideways (x, z).
    float height = 15.0f;
    float crown_base = 4.0f;
    float crown_radius = 8.0f;
    float crown_bulge = 0.45f;
    float lobes = 0.22f;
    Vec3 crown_offset{};
    u32 attractors = 6000;
    float shell = 0.5f; // attraction points concentrate in the outer part of the crown (0..1)
    // Growth.
    float step = 0.3f;      // internode length
    float influence = 2.4f; // reach of an attraction point
    float kill = 0.65f;     // attraction points closer than this to a node are consumed
    float tropism = 0.06f;  // > 0 bends shoots upwards, < 0 makes them droop
    float trunk_wander = 0.08f;
    // The trunk grows straight up to this height (ignoring the crown's pull), so limbs leave it
    // at different heights; 0: up to the crown base.
    float trunk_height = 0.0f;
    float straightness = 0.35f; // apical control: how much of its heading a shoot keeps
    float wobble = 0.0f;        // random kinks per internode (gnarled limbs)
    // Radii.
    float tip_radius = 0.011f;
    float pipe_exponent = 2.35f;
    float flare = 0.9f; // root flare at the foot of the trunk
    u32 roots = 6;      // surface roots
    // Leaves.
    float leaf_length = 0.17f;
    float leaf_width = 0.085f;
    u32 tip_leaves = 9;  // per twig tip
    u32 side_leaves = 2; // per internode near the tips
    u32 leaf_depth = 3;  // internodes from a tip that carry side leaves
    float leaf_fold = 0.35f;
    float normal_bend = 0.45f; // shading normals bent towards the crown's outward direction
    // Wind groups: the trunk is group 0, the largest limbs get their own groups.
    u32 max_groups = 16;
    // Coarser bark tessellation for distant trees.
    float sides_scale = 1.0f;
};

// A limb with everything it carries (or the trunk with its roots): it sways as one.
struct TreeGroup {
    Vec3 pivot{};       // where the limb leaves the trunk
    Vec3 dir{0, 1, 0};  // limb direction at its base
    float reach = 0.0f; // distance from the pivot to the limb's farthest node
    Mesh bark;
    std::array<Mesh, kTreeLeafKinds> leaves;
    // Shadow proxies of the leaves: one triangle per leaf, inscribed in the blade, with both
    // windings (the shadow pass keeps only faces turned away from the light; blades are one-sided).
    std::array<Mesh, kTreeLeafKinds> leaf_shadow;
};

struct Tree {
    std::vector<TreeGroup> groups;
    u32 nodes = 0, tips = 0, leaves = 0;
    float trunk_radius = 0.0f;
};

Tree grow_tree(const TreeParams& params);

// Appends every group of `tree`, translated by `at` and turned by `yaw`, into the merged meshes
// (for trees that do not sway).
void merge_tree(const Tree& tree, Vec3 at, float yaw, Mesh& bark, std::array<Mesh, kTreeLeafKinds>& leaves,
                std::array<Mesh, kTreeLeafKinds>& leaf_shadow);

} // namespace tw::demo
