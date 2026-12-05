#pragma once

#include "demo/scene.hpp"
#include "render/mesh.hpp"

#include <array>
#include <vector>

namespace tw {

// "jungle": a lost Maya-style city swallowed by rainforest, on a bright humid morning. A
// nine-tier pyramid with a red-stuccoed temple and roof comb rises above the canopy over an
// overgrown plaza with stelae, flanked by two smaller temples, a half-collapsed palace and a
// ball court. Around it: a turquoise river gorge and cenote, a dense forest of broadleaf,
// flowering, emergent and palm trees, vines and undergrowth, and limestone karst towers in the
// haze, under drifting cumulus. Scarlet macaws circle the temple. Masonry, moss, soil and leaf
// detail are procedural in the shading pass (kMossyStone, kJungleGround, kFoliage).
//
// Static geometry is merged into one mesh per material; foliage casts through low-detail
// shadow proxies.
class JungleScene final : public Scene {
public:
    JungleScene();

    void update(double t) override;

    std::span<const MeshInstance> instances() const override { return instances_; }
    std::span<const MeshInstance> static_casters() const override { return static_; }
    const Camera& camera() const override { return camera_; }
    const Lighting& lighting() const override { return lighting_; }

    static constexpr u32 kBirds = 7;

    // Leaf materials, one merged mesh each.
    enum Leaf : u32 {
        kLeafDark,
        kLeafMid,
        kLeafLime,
        kLeafPalm,
        kLeafPink,
        kLeafGold,
        kLeafFlame,
        kLeafKinds
    };

private:
    enum MaterialId : u32 {
        kMatGround,
        kMatWater,
        kMatStone,
        kMatPlaza,
        kMatStucco,
        kMatBark,
        kMatVine,
        kMatMacawRed,
        kMatMacawBlue,
        kMatLeaf0,
        kMatCount = kMatLeaf0 + kLeafKinds,
    };
    enum InstanceId : u32 {
        kInstTerrain,
        kInstWater,
        kInstStone,
        kInstPlaza,
        kInstStucco,
        kInstBark,
        kInstVine,
        kInstLeaf0,
        kInstBird0 = kInstLeaf0 + kLeafKinds, // per bird: body, left wing, right wing
        kInstCount = kInstBird0 + 3 * kBirds,
    };

    Mesh terrain_, terrain_shadow_, water_, stone_, plaza_, stucco_, bark_, vine_;
    std::array<Mesh, kLeafKinds> leaves_, leaves_shadow_;
    Mesh bird_body_, bird_wing_l_, bird_wing_r_;
    std::array<MaterialDesc, kMatCount> materials_{};
    std::array<MeshInstance, kInstCount> instances_{};
    // Everything but the circling macaws never moves: its sun shadows are cached
    // (ShadowSettings::cache_static) and left out of the per-frame cascades
    // (MeshInstance::sun_cached).
    std::vector<MeshInstance> static_;
    Camera camera_;
    Lighting lighting_;
};

} // namespace tw
