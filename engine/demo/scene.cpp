#include "demo/scene.hpp"

#include "demo/castle_scene.hpp"
#include "demo/coast_scene.hpp"
#include "demo/demo_scene.hpp"
#include "demo/forest_scene.hpp"
#include "demo/jungle_scene.hpp"
#include "demo/sanctuary_scene.hpp"
#include "demo/tree_scene.hpp"

namespace tw {

std::unique_ptr<Scene> make_scene(std::string_view name) {
    if (name == "sanctuary") return std::make_unique<SanctuaryScene>();
    if (name == "knot") return std::make_unique<DemoScene>();
    if (name == "jungle") return std::make_unique<JungleScene>();
    if (name == "castle") return std::make_unique<CastleScene>();
    if (name == "tree") return std::make_unique<TreeScene>();
    if (name == "forest") return std::make_unique<ForestScene>();
    if (name == "coast") return std::make_unique<CoastScene>();
    return nullptr;
}

} // namespace tw
