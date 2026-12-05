#pragma once

#include "render/pipeline.hpp"

#include <memory>
#include <span>
#include <string_view>

namespace tw {

// A posable demo scene. update(t) must be a pure function of t (same t -> same frame) so headless
// runs, benchmarks and determinism tests are reproducible.
class Scene {
public:
    Scene() = default;
    Scene(const Scene&) = delete; // instances and lighting point into the scene's own storage
    Scene& operator=(const Scene&) = delete;
    virtual ~Scene() = default;
    virtual void update(double t) = 0;
    virtual std::span<const MeshInstance> instances() const = 0;
    virtual const Camera& camera() const = 0;
    virtual const Lighting& lighting() const = 0;
    // Shadow casters that never move (ShadowSettings::cache_static), passed to Pipeline::render.
    virtual std::span<const MeshInstance> static_casters() const { return {}; }
};

// Comma-separated list of the names make_scene accepts.
inline constexpr std::string_view kSceneNames = "sanctuary, knot, jungle, castle, tree, forest, coast";

// Builds a scene by name; nullptr if the name is unknown.
std::unique_ptr<Scene> make_scene(std::string_view name);

} // namespace tw
