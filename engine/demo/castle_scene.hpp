#pragma once

#include "demo/scene.hpp"
#include "render/mesh.hpp"

#include <array>
#include <span>
#include <vector>

namespace tw {

// "castle": a medieval castle on a moonlit night. A great hall with bump-mapped ashlar walls,
// flagstones, a timber roof, a roaring hearth, wall torches, suits of polished plate armour,
// weapon trophies, banners and long tables; moonlight falls through its tall stained-glass
// windows in beams, throwing the panes' colours across the floor, and the glass glows where moon or
// torches light it.
// Outside: a cobbled courtyard with a well, a brazier, barrels and a stair to the wall-walk,
// curtain walls, towers and a gatehouse, a wooded landscape and a starry sky. Three guards patrol
// (the hall, the courtyard, the wall-walk), each carrying a torch whose light casts moving
// shadows. The camera flies a closed path from the hall out into the courtyard, up onto the walls
// and back in.
//
// Lighting: the moon is the key light (cascaded shadows, coloured through the stained glass:
// ShadowSettings::transmit; beams in the hall's smoky air: Lighting::shafts); 16 flickering point lights with
// cube shadow maps; halos around the flames from Lighting::point_scatter. Masonry, wood, flame,
// glass and metal detail are procedural in the shading pass (kMasonry, kWood, kFlame, kGlass,
// kPolished). Flames blend additively and the windows are transparent (Blend).
class CastleScene final : public Scene {
public:
    CastleScene();

    void update(double t) override;

    std::span<const MeshInstance> instances() const override { return instances_; }
    const Camera& camera() const override { return camera_; }
    const Lighting& lighting() const override { return lighting_; }

    static constexpr u32 kGuards = 3;
    static constexpr u32 kTorches = 11;          // wall-mounted
    static constexpr u32 kFireFlames = 7;        // hearth 5, brazier 2
    static constexpr float kLoopSeconds = 96.0f; // camera path period

    // Closed Catmull-Rom curve sampled densely, addressed by arc length.
    struct Loop {
        std::vector<Vec3> p;
        std::vector<float> s; // cumulative arc length at p[i]
        float total = 0.0f;
        void build(std::span<const Vec3> keys, u32 per_segment);
        Vec3 at(float dist, Vec3* tangent) const;
    };

private:
    enum MaterialId : u32 {
        kMatWall,
        kMatFloor,
        kMatCobble,
        kMatRoof,
        kMatSoot,
        kMatTerrain,
        kMatFoliage,
        kMatBark,
        kMatWoodX,
        kMatWoodY,
        kMatWoodZ,
        kMatPlanks,
        kMatIron,
        kMatSteel,
        kMatGold,
        kMatCloth,
        kMatClothGold,
        kMatPaint,
        kMatWax,
        kMatEmber,
        kMatWater,
        kMatFlame,
        kMatCandle,
        kMatTabard,
        kMatMail,
        kMatSkin,
        kMatLeather,
        kMatGlass,
        kMatCount,
    };
    enum Part : u32 {
        kPartTabard,
        kPartMail,
        kPartSteel,
        kPartSkin,
        kPartLeather,
        kPartWood,
        kPartLegL,
        kPartLegR,
        kPartFlame,
        kParts
    };
    enum InstanceId : u32 {
        kInstWall,
        kInstFloor,
        kInstCobble,
        kInstRoof,
        kInstTerrain,
        kInstFoliage,
        kInstBark,
        kInstWoodX,
        kInstWoodY,
        kInstWoodZ,
        kInstPlanks,
        kInstIron,
        kInstSteel,
        kInstGold,
        kInstCloth,
        kInstClothGold,
        kInstPaint,
        kInstWax,
        kInstEmber,
        kInstWater,
        kInstTorchWood, // torch sticks and sconces cast no shadows (they would hide their own flames)
        kInstTorchIron,
        kInstCandles,
        kInstSoot,
        kInstGlass,
        kInstFlame0,
        kInstFire0 = kInstFlame0 + kTorches,
        kInstGuard0 = kInstFire0 + kFireFlames,
        kInstCount = kInstGuard0 + kGuards * kParts,
    };

    // Static geometry, one merged mesh per material.
    std::array<Mesh, kInstFlame0> static_;
    Mesh terrain_shadow_, foliage_shadow_;
    Mesh torch_flame_, fire_flame_, brazier_flame_;
    std::array<Mesh, kParts> guard_;
    std::array<Vec3, kTorches> torch_pos_{}; // flame base of each wall torch
    std::array<Loop, kGuards> patrol_;
    Loop cam_path_, cam_target_;
    std::vector<float> cam_time_; // seconds at each sample of cam_path_ (slow indoors, fast up high)
    std::array<MaterialDesc, kMatCount> materials_{};
    std::array<MeshInstance, kInstCount> instances_{};
    Camera camera_;
    Lighting lighting_;
};

} // namespace tw
