#pragma once

#include "demo/grass.hpp"
#include "demo/scene.hpp"
#include "demo/tree_gen.hpp"
#include "render/mesh.hpp"

#include <array>
#include <vector>

namespace tw {

// "tree": a lone old oak on a meadow knoll in late-afternoon sun. The tree is grown procedurally
// (demo/tree_gen.hpp): a space-colonization skeleton with pipe-model radii, a flared and
// buttressed trunk with surface roots, bump-mapped bark with moss and lichen (kBark), and tens of
// thousands of individual folded leaves, two-sided and lit through from behind. Its large limbs
// sway in a gusting breeze, each about where it leaves the trunk. The knoll is a meadow of tufted
// grass (demo/grass.hpp) that ripples as the gusts roll across it, short and dry in the shade under
// the crown. Smaller trees of the same generator stand at a distance on rolling hills under
// drifting clouds.
class TreeScene final : public Scene {
public:
    TreeScene();

    void update(double t) override;

    std::span<const MeshInstance> instances() const override { return instances_; }
    const Camera& camera() const override { return camera_; }
    const Lighting& lighting() const override { return lighting_; }

    const demo::Tree& tree() const { return tree_; }

private:
    static constexpr u32 kLeafKinds = demo::kTreeLeafKinds;
    enum MaterialId : u32 {
        kMatGround,
        kMatBark,
        kMatLeaf0,
        kMatFarLeaf0 = kMatLeaf0 + kLeafKinds,
        kMatGrass = kMatFarLeaf0 + kLeafKinds,
        kMatGrassStalk,
        kMatCount,
    };
    // Static instances first, then (bark, leaves...) per wind group of the hero tree, then one per
    // grass patch (blades and flowering stalks of each tuft layer).
    enum InstanceId : u32 {
        kInstTerrain,
        kInstFarBark,
        kInstFarLeaf0,
        kInstGroup0 = kInstFarLeaf0 + kLeafKinds,
    };
    static constexpr u32 kPerGroup = 1 + kLeafKinds;
    static constexpr u32 kGrassVariants = 4;
    static constexpr u32 kGrassPerPatch = 2 * demo::kGrassLayers; // (blades, stalks) per layer

    // A square of the meadow, drawn with one of the grass tiles: turned by `turn` quarter turns,
    // its blades `height` times the tile's, tilted to the ground's slope (gx, gz) at `centre`.
    struct GrassPatch {
        Vec3 centre;
        float gx, gz, height, phase;
        u32 variant, turn;
    };

    void update_grass(float t, float gust);

    demo::Tree tree_;
    Mesh terrain_, terrain_shadow_, far_bark_;
    std::array<Mesh, kLeafKinds> far_leaves_, far_leaf_shadow_;
    std::vector<float> phase_; // per group
    std::array<demo::GrassTile, kGrassVariants> grass_tiles_;
    std::vector<GrassPatch> grass_;
    u32 grass_first_ = 0; // instance index of the first patch's first layer
    Mesh no_mesh_;        // patches out of view or out of range draw this
    std::array<MaterialDesc, kMatCount> materials_{};
    std::vector<MeshInstance> instances_;
    Camera camera_;
    Lighting lighting_;
};

} // namespace tw
