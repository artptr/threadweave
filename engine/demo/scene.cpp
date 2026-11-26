#include "demo/scene.hpp"

#include "demo/demo_scene.hpp"
#include "demo/sanctuary_scene.hpp"

namespace tw {

std::unique_ptr<Scene> make_scene(std::string_view name) {
    if (name == "sanctuary") return std::make_unique<SanctuaryScene>();
    if (name == "knot") return std::make_unique<DemoScene>();
    return nullptr;
}

} // namespace tw
