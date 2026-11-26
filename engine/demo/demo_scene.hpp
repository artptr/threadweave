#pragma once

#include "demo/scene.hpp"
#include "render/mesh.hpp"

namespace tw {

// Milestone-1 showcase ("knot"): a high-poly torus knot spinning above a fogged checker ground.
// Shared by the app, the benchmark and the determinism test so they all measure the same thing.
class DemoScene final : public Scene {
public:
    DemoScene();

    // Poses everything for time t (seconds). Pure function of t: same t -> same frame.
    void update(double t) override;

    std::span<const MeshInstance> instances() const override { return instances_; }
    const Camera& camera() const override { return camera_; }
    const Lighting& lighting() const override { return lighting_; }

private:
    Mesh knot_;
    Mesh ground_;
    MeshInstance instances_[2];
    Camera camera_;
    Lighting lighting_;
};

} // namespace tw
