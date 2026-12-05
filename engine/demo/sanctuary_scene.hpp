#pragma once

#include "demo/scene.hpp"
#include "render/mesh.hpp"

#include <array>
#include <vector>

namespace tw {

// "sanctuary": a ruined ring of columns on an island plateau at golden hour. A gold torus knot
// floats over the altar inside a rotating ring of crystal shards, while six glowing orbs circle
// it as coloured point lights. Crystals and orbs are semi-transparent (Blend::kAlpha). Around it: procedural terrain (beaches, grass, rock, snowy
// mountain ring), animated water reflecting the sky, a forest of ~500 trees and crystal clusters,
// all under height fog with sun in-scattering. About 260k triangles.
//
// Static geometry is merged into one mesh per material at construction, so the frame submits a
// handful of large instances plus the animated ones.
class SanctuaryScene final : public Scene {
public:
    SanctuaryScene();

    void update(double t) override;

    std::span<const MeshInstance> instances() const override { return instances_; }
    std::span<const MeshInstance> static_casters() const override { return static_; }
    const Camera& camera() const override { return camera_; }
    const Lighting& lighting() const override { return lighting_; }

    static constexpr u32 kOrbs = 6;

private:
    enum MaterialId : u32 {
        kMatTerrain,
        kMatWater,
        kMatFloor,
        kMatStone,
        kMatFoliage,
        kMatBark,
        kMatCrystalViolet,
        kMatCrystalCyan,
        kMatGold,
        kMatOrb0,
        kMatCount = kMatOrb0 + kOrbs,
    };
    enum InstanceId : u32 {
        kInstTerrain,
        kInstWater,
        kInstFloor,
        kInstStone,
        kInstFoliage,
        kInstBark,
        kInstCrystalViolet,
        kInstCrystalCyan,
        kInstKnot,
        kInstShards,
        kInstOrb0,
        kInstCount = kInstOrb0 + kOrbs,
    };

    Mesh terrain_, water_, floor_, stone_, foliage_, bark_, crystal_violet_, crystal_cyan_;
    Mesh knot_, knot_shadow_, shards_, orb_;
    std::array<MaterialDesc, kMatCount> materials_{};
    std::array<MeshInstance, kInstCount> instances_{};
    // Casters that never move, cached in the sun cascades (ShadowSettings::cache_static). The
    // animated knot, shards and orbs still cast every frame.
    std::vector<MeshInstance> static_;
    Camera camera_;
    Lighting lighting_;
};

} // namespace tw
