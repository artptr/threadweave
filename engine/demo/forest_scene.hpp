#pragma once

#include "demo/fir_gen.hpp"
#include "demo/grass.hpp"
#include "demo/scene.hpp"
#include "render/mesh.hpp"
#include "render/texture.hpp"

#include <array>
#include <vector>

namespace tw {

// "forest": a walk along a narrow trail winding over hilly ground
// through a dense fir wood of ~5000 trees, with ferns, grass on the trail's banks, mossy boulders
// and fallen logs from the fir generator (demo/fir_gen.hpp). A handful of fir kinds is grown and instanced;
// the scene culls them itself every frame, per tree, against a view cone and a far distance
// (hidden by fog). Shadows are cached (ShadowSettings::cache_static): everything that casts is
// static, each tree through one fixed stand-in whatever its detail on screen. Levels of detail, all baked by the engine itself at construction
// (demo/impostor_bake.hpp):
//   - near: every needle;
//   - middle: each side shoot (with its smaller shoots and needles) a cutout card showing a baked
//     picture of one, on the same branches;
//   - far: each tree a camera-facing cutout card showing a baked picture of the whole tree from
//     the nearest of 8 directions around it and 2 heights.
class ForestScene final : public Scene {
public:
    ForestScene();

    void update(double t) override;

    std::span<const MeshInstance> instances() const override { return instances_; }
    const Camera& camera() const override { return camera_; }
    const Lighting& lighting() const override { return lighting_; }
    std::span<const MeshInstance> static_casters() const override { return static_; }

private:
    static constexpr u32 kLeafKinds = demo::kFirNeedleKinds;
    static constexpr u32 kKinds = 5;
    static constexpr u32 kPerTree = 2 + kLeafKinds; // bark, leaves..., picture
    static constexpr u32 kAzimuths = 8, kElevations = 2;
    static constexpr u32 kViews = kAzimuths * kElevations;
    static constexpr u32 kSlabs = 6; // height slabs of a tree's crown profile (culling)
    enum MaterialId : u32 {
        kMatGround,
        kMatBark,
        kMatLeaf0,                          // needles
        kMatCard0 = kMatLeaf0 + kLeafKinds, // side-shoot pictures
        kMatImpostor0 = kMatCard0 + kLeafKinds,
        kMatFloor = kMatImpostor0 + kKinds, // the fine terrain (trail mask texture)
        kMatFern,                           // fern fronds (frond picture texture)
        kMatGrass,
        kMatBoulder,
        kMatLog,
        kMatCount,
    };
    static constexpr u32 kTilesPerSide = 10, kTiles = kTilesPerSide * kTilesPerSide;
    static constexpr u32 kFirstTree = 1 + kTiles; // instances: coarse terrain, fine tiles, trees

    // One tree kind at one level of detail, merged into a mesh per material, foot at the origin.
    struct KindLod {
        Mesh bark;
        std::array<Mesh, kLeafKinds> leaves, leaf_shadow;
    };
    struct Kind {
        KindLod needles, cards, coarse; // coarse: shadow stand-ins only
        std::array<Mesh, kViews> impostor;  // one quad per baked view, facing +z
        float impostor_lift = 0.0f;         // picture centre above the foot
        Vec3 centre; // bounding sphere of the detailed version, relative to the foot
        float radius = 0.0f, top = 0.0f;
        float reach = 0.0f; // crown radius around the trunk axis
        // Crown profile of the detailed versions, for culling: kSlabs slabs `slab_h` tall from
        // `slab_y0` up, each with the reach around the trunk axis of every triangle touching it.
        std::array<float, kSlabs> slab_reach{};
        float slab_y0 = 0.0f, slab_h = 0.0f;
    };
    struct Placed {
        Vec3 foot;
        float yaw, scale, phase;
        u32 kind;
        Vec3 centre; // world bounding sphere
        float radius, top;
    };

    void bake_kinds();

    struct Tile {
        Mesh mesh;
        Vec3 centre;
        float radius = 0.0f;
    };

    std::array<Kind, kKinds> kinds_;
    demo::ShootPictures pictures_;
    // [0] side-shoot pictures, one atlas of tree pictures per kind, the trail mask, a fern frond picture.
    std::vector<Texture> textures_;
    std::vector<Placed> trees_;
    Mesh terrain_, terrain_shadow_;
    std::array<Tile, kTiles> tiles_;
    // Undergrowth: each prop is one instance, drawn while its bounding sphere is in view and
    // within `far` of the eye (grass: one prop per layer, farther layers sparser).
    struct Prop {
        u32 instance;
        const Mesh* mesh;
        Vec3 centre;
        float radius, far;
    };
    void plan_rocks();
    void place_undergrowth();
    // Big granite blocks, planned before the trees, which keep off them.
    struct Rock {
        Vec3 at;
        float radius, reach, yaw; // reach: horizontal extent (blocks are stretched)
        u32 variant;
    };
    std::vector<Rock> rocks_;
    std::vector<Prop> props_;
    std::array<Mesh, 4> boulders_, logs_;
    std::array<Mesh, 6> big_boulders_; // rounded granite blocks, for clusters
    std::array<Mesh, 3> ferns_;
    std::array<demo::GrassTile, 2> grass_;
    Mesh no_mesh_;
    std::array<MaterialDesc, kMatCount> materials_{};
    std::vector<MeshInstance> instances_;
    Camera camera_;
    Lighting lighting_;
    std::vector<MeshInstance> static_; // shadow casters that never move (cached shadows)
};

} // namespace tw
