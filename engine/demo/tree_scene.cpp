#include "demo/tree_scene.hpp"

#include "demo/procedural.hpp"

#include <algorithm>
#include <cmath>

namespace tw {

namespace {

constexpr float kWorldHalf = 420.0f;
using demo::fbm;
using demo::Rng;

// Meadow: the oak stands on a low knoll; the ground falls away gently into rolling fields, with
// a ring of wooded hills far off.
float terrain_height(float x, float z) {
    const float r = std::sqrt(x * x + z * z);
    const float knoll = -1.6f * smoothstep(6.0f, 55.0f, r);
    const float roll = 2.2f * fbm(x * 0.018f, z * 0.018f, 4, 7u) * smoothstep(12.0f, 60.0f, r);
    const float ridge = 1.0f - std::fabs(fbm(x * 0.006f, z * 0.006f, 4, 19u));
    const float hills = smoothstep(110.0f, 330.0f, r + 40.0f * fbm(x * 0.01f, z * 0.01f, 2, 3u)) *
                        (8.0f + 38.0f * ridge * ridge);
    return knoll + roll + hills;
}

float terrain_normal_y(float x, float z) {
    const float e = 0.5f;
    const float dx = (terrain_height(x + e, z) - terrain_height(x - e, z)) / (2.0f * e);
    const float dz = (terrain_height(x, z + e) - terrain_height(x, z - e)) / (2.0f * e);
    return 1.0f / std::sqrt(dx * dx + 1.0f + dz * dz);
}

// Rotation by angle a about the unit axis k (Rodrigues).
Mat4 rotate_axis(Vec3 k, float a) {
    const float c = std::cos(a), s = std::sin(a), t = 1.0f - c;
    Mat4 r = Mat4::identity();
    r(0, 0) = c + k.x * k.x * t;
    r(0, 1) = k.x * k.y * t - k.z * s;
    r(0, 2) = k.x * k.z * t + k.y * s;
    r(1, 0) = k.y * k.x * t + k.z * s;
    r(1, 1) = c + k.y * k.y * t;
    r(1, 2) = k.y * k.z * t - k.x * s;
    r(2, 0) = k.z * k.x * t - k.y * s;
    r(2, 1) = k.z * k.y * t + k.x * s;
    r(2, 2) = c + k.z * k.z * t;
    return r;
}

demo::TreeParams hero_params() {
    demo::TreeParams p;
    p.seed = 0x0a4ull;
    p.height = 16.0f;
    p.crown_base = 3.6f;
    p.crown_radius = 9.0f;
    p.crown_bulge = 0.42f;
    p.lobes = 0.36f;
    p.crown_offset = {0.8f, 0.0f, -0.4f};
    p.attractors = 22000;
    p.shell = 0.6f;
    p.step = 0.22f;
    p.trunk_height = 7.0f;
    p.straightness = 0.5f;
    p.wobble = 0.22f;
    p.influence = 1.7f;
    p.kill = 0.42f;
    p.tropism = 0.05f;
    p.tip_radius = 0.0085f;
    p.pipe_exponent = 2.05f;
    p.flare = 0.9f;
    p.roots = 7;
    p.leaf_length = 0.19f;
    p.leaf_width = 0.10f;
    p.tip_leaves = 12;
    p.side_leaves = 3;
    p.leaf_depth = 4;
    p.max_groups = 16;
    return p;
}

// Distant trees: same generator, coarser everywhere, with larger leaves.
demo::TreeParams far_params(u64 seed, float size) {
    demo::TreeParams p;
    p.seed = seed;
    p.height = 13.0f * size;
    p.crown_base = 3.0f * size;
    p.crown_radius = 6.0f * size;
    p.crown_bulge = 0.45f;
    p.attractors = 1800;
    p.shell = 0.5f;
    p.step = 0.6f * size;
    p.influence = 3.2f * size;
    p.kill = 1.2f * size;
    p.tip_radius = 0.02f * size;
    p.roots = 0;
    p.flare = 0.5f;
    p.leaf_length = 0.6f * size;
    p.leaf_width = 0.36f * size;
    p.tip_leaves = 9;
    p.side_leaves = 2;
    p.leaf_depth = 2;
    p.normal_bend = 0.6f;
    p.max_groups = 1;
    p.sides_scale = 0.4f;
    return p;
}

} // namespace

TreeScene::TreeScene()
    : tree_(demo::grow_tree(hero_params())), terrain_(make_heightfield(kWorldHalf, 280, terrain_height)),
      terrain_shadow_(
          make_heightfield(kWorldHalf, 120, [](float x, float z) { return terrain_height(x, z) - 0.6f; })) {
    // A few distant trees, scattered over the fields and along the hills.
    Rng rng{0x7ee5ull};
    std::vector<demo::Tree> kinds;
    for (u32 k = 0; k < 4; ++k) kinds.push_back(demo::grow_tree(far_params(0x100ull + k, 1.0f)));
    u32 placed = 0;
    for (u32 attempt = 0; attempt < 4000 && placed < 34; ++attempt) {
        const float a = rng.range(0.0f, kTwoPi), r = rng.range(55.0f, 190.0f);
        const float x = r * std::cos(a), z = r * std::sin(a);
        if (terrain_normal_y(x, z) < 0.9f) continue;
        if (fbm(x * 0.02f, z * 0.02f, 2, 51u) < -0.05f) continue; // copses and hedgerows, not a carpet
        const float s = rng.range(0.8f, 1.25f);
        const demo::Tree& t = kinds[u32(rng.next() * 4.0f) % 4];
        const u32 first = far_bark_.vertex_count();
        std::array<u32, kLeafKinds> lf{}, sf{};
        for (u32 k = 0; k < kLeafKinds; ++k) {
            lf[k] = far_leaves_[k].vertex_count();
            sf[k] = far_leaf_shadow_[k].vertex_count();
        }
        demo::merge_tree(t, {x, terrain_height(x, z) - 0.1f, z}, rng.range(0.0f, kTwoPi), far_bark_,
                         far_leaves_, far_leaf_shadow_);
        // Scale about the foot of the tree.
        auto rescale = [&](Mesh& m, u32 from) {
            const float by = terrain_height(x, z) - 0.1f;
            for (u32 v = from; v < m.vertex_count(); ++v) {
                m.px[v] = x + (m.px[v] - x) * s;
                m.py[v] = by + (m.py[v] - by) * s;
                m.pz[v] = z + (m.pz[v] - z) * s;
            }
        };
        rescale(far_bark_, first);
        for (u32 k = 0; k < kLeafKinds; ++k) {
            rescale(far_leaves_[k], lf[k]);
            rescale(far_leaf_shadow_[k], sf[k]);
        }
        ++placed;
    }

    // --- Materials ----------------------------------------------------------------------------
    using SM = ShadingModel;
    materials_[kMatGround] = {SM::kMeadow, {1.0f, 1.0f, 1.0f}, 0.05f, {}, 0.0f, {7.5f, 0.6f, -0.3f, 0.35f}};
    materials_[kMatBark] = {SM::kBark, {0.21f, 0.18f, 0.15f},      0.06f, {0.05f, 0.085f, 0.02f},
                            0.2f,      {6.0f, 0.022f, 0.45f, 0.0f}};
    // Shade leaves (inside the crown) dark, sun leaves on the outside paler and yellower.
    const Vec3 leaf_base[kLeafKinds] = {
        {0.030f, 0.075f, 0.016f}, {0.055f, 0.13f, 0.022f}, {0.10f, 0.19f, 0.03f}};
    const Vec3 leaf_blotch[kLeafKinds] = {
        {0.05f, 0.10f, 0.02f}, {0.09f, 0.16f, 0.025f}, {0.15f, 0.21f, 0.04f}};
    for (u32 k = 0; k < kLeafKinds; ++k) {
        MaterialDesc m{SM::kFoliage, leaf_base[k], 0.14f, leaf_blotch[k], 0.0f, {0.6f, 0.35f, 0.25f, 1.1f}};
        m.two_sided = true;
        materials_[kMatLeaf0 + k] = m;
        MaterialDesc far = m;
        far.param[2] = 0.5f; // a far tree's "leaves" are leaf clusters
        materials_[kMatFarLeaf0 + k] = far;
    }

    // --- Instances ----------------------------------------------------------------------------
    instances_.resize(kInstGroup0 + kPerGroup * tree_.groups.size());
    instances_[kInstTerrain] = {&terrain_, Mat4::identity(), kMatGround, &terrain_shadow_};
    instances_[kInstFarBark] = {&far_bark_, Mat4::identity(), kMatBark};
    for (u32 k = 0; k < kLeafKinds; ++k)
        instances_[kInstFarLeaf0 + k] = {&far_leaves_[k], Mat4::identity(), kMatFarLeaf0 + k,
                                         &far_leaf_shadow_[k]};
    phase_.resize(tree_.groups.size());
    for (u32 g = 0; g < tree_.groups.size(); ++g) {
        const demo::TreeGroup& grp = tree_.groups[g];
        const u32 i = kInstGroup0 + kPerGroup * g;
        instances_[i] = {&grp.bark, Mat4::identity(), kMatBark};
        for (u32 k = 0; k < kLeafKinds; ++k)
            instances_[i + 1 + k] = {&grp.leaves[k], Mat4::identity(), kMatLeaf0 + k, &grp.leaf_shadow[k]};
        phase_[g] = rng.range(0.0f, kTwoPi);
    }

    // --- Lighting: late afternoon -------------------------------------------------------------
    lighting_.key_dir = {-0.72f, 0.42f, -0.55f};
    lighting_.key_color = {2.1f, 1.72f, 1.2f};
    lighting_.fill_dir = {0.6f, 0.3f, 0.5f};
    lighting_.fill_color = {0.03f, 0.045f, 0.08f};
    lighting_.sky_zenith = {0.12f, 0.27f, 0.62f};
    lighting_.sky_horizon = {0.70f, 0.64f, 0.55f};
    lighting_.ground_ambient = {0.07f, 0.08f, 0.03f};
    lighting_.ambient_scale = 0.55f;
    lighting_.fog_density = 0.0022f;
    lighting_.fog_height_falloff = 0.04f;
    lighting_.fog_base_height = -2.0f;
    lighting_.fog_sun_scatter = 0.45f;
    lighting_.cloud_cover = 0.32f;
    lighting_.exposure = 0.95f;
    lighting_.materials = materials_;
    lighting_.shadow.cascades = 4;
    lighting_.shadow.resolution = 1024;
    lighting_.shadow.splits[0] = 20.0f;
    lighting_.shadow.splits[1] = 42.0f;
    lighting_.shadow.splits[2] = 110.0f;
    lighting_.shadow.splits[3] = 420.0f;
    lighting_.shadow.caster_reach = 60.0f;
    lighting_.ao.radius = 1.2f;
    lighting_.ao.intensity = 3.0f;

    camera_.fovy_radians = 50.0f * kPi / 180.0f;
    camera_.near_z = 0.05f;
    update(0.0);
}

void TreeScene::update(double t) {
    const float tf = static_cast<float>(t);
    lighting_.time = tf;

    // Breeze from +x, in gusts: each limb bends away from it and rocks about where it leaves the
    // trunk, at its own phase and a rate that falls with its length.
    const Vec3 wind = normalize(Vec3{1.0f, 0.0f, 0.35f});
    const float gust = 0.55f + 0.45f * std::sin(tf * 0.31f) * std::sin(tf * 0.17f + 1.3f);
    for (u32 g = 1; g < tree_.groups.size(); ++g) {
        const demo::TreeGroup& grp = tree_.groups[g];
        const float ph = phase_[g];
        const float rate = 1.6f / std::sqrt(std::max(grp.reach, 1.0f));
        const float sway =
            gust * (0.6f + std::sin(tf * rate * 2.1f + ph) + 0.45f * std::sin(tf * rate * 4.7f + 1.9f * ph));
        // Bend: about the horizontal axis across the wind. Twist: about the limb itself.
        const Vec3 bend_axis = normalize(cross(Vec3{0, 1, 0}, wind));
        const float reach = std::max(grp.reach, 1.0f);
        const float bend = 0.07f * sway / reach;
        const float twist = 0.025f * gust * std::sin(tf * rate * 3.3f + 2.7f * ph);
        const Mat4 r = rotate_axis(grp.dir, twist) * rotate_axis(bend_axis, bend);
        const Mat4 m = translate(grp.pivot) * r * translate(-grp.pivot);
        const u32 i = kInstGroup0 + kPerGroup * g;
        for (u32 k = 0; k < kPerGroup; ++k) instances_[i + k].model = m;
    }

    // Slow orbit around the oak; it drifts in under the edge of the crown and back out.
    const float orbit = 2.2f + tf * 0.05f;
    const float near = 0.5f - 0.5f * std::cos(tf * 0.09f); // 0 far, 1 near
    const float radius = 32.0f - 14.0f * near;
    camera_.position = {radius * std::sin(orbit), 2.4f + 2.5f * (1.0f - near) + 0.6f * std::sin(tf * 0.13f),
                        radius * std::cos(orbit)};
    camera_.position.y += terrain_height(camera_.position.x, camera_.position.z);
    camera_.target = {0.4f, 6.8f + 0.6f * near, -0.2f};
}

} // namespace tw
