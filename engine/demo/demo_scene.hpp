#pragma once

#include "render/mesh.hpp"
#include "render/pipeline.hpp"

#include <span>

namespace tw {

// Milestone-1 showcase: a high-poly torus knot spinning above a fogged checker ground.
// Shared by the app, the benchmark and the determinism test so they all measure the same thing.
class DemoScene {
public:
    DemoScene();

    // Poses everything for time t (seconds). Pure function of t: same t -> same frame.
    void update(double t);

    std::span<const MeshInstance> instances() const { return instances_; }
    const Camera& camera() const { return camera_; }
    const Lighting& lighting() const { return lighting_; }

private:
    Mesh knot_;
    Mesh ground_;
    MeshInstance instances_[2];
    Camera camera_;
    Lighting lighting_;
};

} // namespace tw
