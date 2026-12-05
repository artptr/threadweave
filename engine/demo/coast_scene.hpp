#pragma once

#include "demo/scene.hpp"
#include "render/heightfield.hpp"
#include "render/mesh.hpp"
#include "render/sea.hpp"

#include <array>
#include <vector>

namespace tw {

// "coast": a Mediterranean beach at midday, flown along: the camera travels ~280 m along the
// shore and back over 4 minutes, a few metres up over the sand and the shallows, turning round
// through a view out to sea at each end. Clear water over pale sand turns from glassy cyan to
// turquoise and, past a dark bank of seagrass, to deep blue; a wooded headland with a lighthouse
// closes the bay, a sail on the horizon. Everything about the water is the engine's sea
// (render/sea.hpp): wind chop and ripples, waves that steepen and curl over as they break, the
// bore running on up the sand and draining, foam lace, wet sand, caustics on the seabed,
// refraction and the absorption and scattering of the water column.
//
// Geometry: the ground and the sea surface are polar grids that follow the camera (fine under it,
// coarse at the horizon); the pipeline puts their vertices at the ground's height (a HeightField
// sampled at construction) and the sea's every frame. The shore fields (surf phase, depth) are
// baked at construction on two grids aligned with the coast; breaker lips are rebuilt each frame
// on rays around the camera.
class CoastScene final : public Scene {
public:
    CoastScene();

    void update(double t) override;

    std::span<const MeshInstance> instances() const override { return instances_; }
    const Camera& camera() const override { return camera_; }
    const Lighting& lighting() const override { return lighting_; }

private:
    enum MaterialId : u32 { kMatGround, kMatSea, kMatLip, kMatWhite, kMatCount };
    enum InstanceId : u32 { kInstGround, kInstSea, kInstLips, kInstProps, kInstCount };

    Mesh ground_, sea_mesh_, lips_, props_;
    std::vector<SeaRay> rays_;       // across the surf zone, around the camera (breaker lips)
    std::vector<float> ray_offsets_; // their places along the shore, relative to the camera
    HeightField ground_hf_;          // heights for the moving ground grid
    SeaModel sea_;
    std::array<MaterialDesc, kMatCount> materials_{};
    std::array<MeshInstance, kInstCount> instances_{};
    Camera camera_;
    Lighting lighting_;
};

} // namespace tw
