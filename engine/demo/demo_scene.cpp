#include "demo/demo_scene.hpp"

#include <cmath>

namespace tw {

DemoScene::DemoScene()
    : knot_(make_torus_knot(3, 5, 1.7f, 0.24f, 1536, 48)), // ~147k triangles
      ground_(make_ground_plane(60.0f, 24)) {
    instances_[0] = {&knot_, Mat4::identity(), kMaterialMetal};
    instances_[1] = {&ground_, Mat4::identity(), kMaterialChecker};
    lighting_.shadow.cascades = 3;
    lighting_.shadow.resolution = 1024;
    lighting_.shadow.splits[0] = 8.0f;
    lighting_.shadow.splits[1] = 20.0f;
    lighting_.shadow.splits[2] = 50.0f;
    // Where the knot's tube passes close to itself. The camera is close, so the screen cap is
    // raised: at the default the disc would shrink below the gaps between passes.
    lighting_.ao.radius = 1.0f;
    lighting_.ao.intensity = 3.0f;
    lighting_.ao.max_screen_radius = 0.15f;
    camera_.fovy_radians = 55.0f * kPi / 180.0f;
    camera_.near_z = 0.05f;
    update(0.0);
}

void DemoScene::update(double t) {
    const float tf = static_cast<float>(t);
    instances_[0].model = translate({0.0f, 2.1f, 0.0f}) * rotate_y(tf * 0.6f) * rotate_x(tf * 0.37f) *
                          rotate_z(0.3f * std::sin(tf * 0.5f));

    const float orbit = tf * 0.15f;
    camera_.position = {6.2f * std::sin(orbit), 2.4f + 0.4f * std::sin(tf * 0.3f), 6.2f * std::cos(orbit)};
    camera_.target = {0.0f, 1.7f, 0.0f};
}

} // namespace tw
