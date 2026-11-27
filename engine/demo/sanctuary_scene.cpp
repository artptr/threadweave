#include "demo/sanctuary_scene.hpp"

#include <algorithm>
#include <cmath>

namespace tw {

namespace {

constexpr float kPlazaY = 1.8f;           // terrain plateau height under the plaza
constexpr float kFloorY = kPlazaY + 0.4f; // top of the tiled floor
constexpr float kKnotY = kFloorY + 4.3f;  // centre of the floating knot
constexpr float kColumnRing = 9.2f;
constexpr u32 kColumns = 12;
constexpr float kWorldHalf = 110.0f;

float smoothstep(float e0, float e1, float x) {
    const float t = clamp01((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}

// Deterministic, platform-independent random numbers (std distributions differ between
// standard libraries, which would change the scene per platform).
struct Rng {
    u64 state;
    float next() { // [0, 1)
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return float(u32(state >> 40)) * (1.0f / 16777216.0f);
    }
    float range(float a, float b) { return a + (b - a) * next(); }
};

float lattice(i32 x, i32 z, u32 seed) { // [-1, 1]
    u32 h = u32(x) * 0x8DA6B343u ^ u32(z) * 0xD8163841u ^ seed * 0xCB1AB31Fu;
    h ^= h >> 13;
    h *= 0x5BD1E995u;
    h ^= h >> 15;
    return float(h & 0xFFFFFFu) * (2.0f / 16777215.0f) - 1.0f;
}

float value_noise(float x, float z, u32 seed) {
    const float fx = std::floor(x), fz = std::floor(z);
    const i32 ix = i32(fx), iz = i32(fz);
    float tx = x - fx, tz = z - fz;
    tx = tx * tx * (3.0f - 2.0f * tx);
    tz = tz * tz * (3.0f - 2.0f * tz);
    const float a = lattice(ix, iz, seed), b = lattice(ix + 1, iz, seed);
    const float c = lattice(ix, iz + 1, seed), d = lattice(ix + 1, iz + 1, seed);
    return (a + (b - a) * tx) + ((c + (d - c) * tx) - (a + (b - a) * tx)) * tz;
}

float fbm(float x, float z, int octaves, u32 seed) {
    float sum = 0.0f, amp = 0.5f, norm = 0.0f;
    for (int o = 0; o < octaves; ++o) {
        sum += amp * value_noise(x, z, seed + u32(o));
        norm += amp;
        const float rx = 1.6f * x + 1.2f * z, rz = -1.2f * x + 1.6f * z; // rotate + double
        x = rx;
        z = rz;
        amp *= 0.5f;
    }
    return sum / norm;
}

// Island with a flat plateau for the plaza, meadow hills, a sea ring and a jagged mountain ring.
float terrain_height(float x, float z) {
    const float r = std::sqrt(x * x + z * z);
    const float n = fbm(x * 0.045f, z * 0.045f, 5, 11u);
    const float coast = 1.0f - smoothstep(14.0f, 36.0f, r + n * 10.0f);
    float h = -2.2f + 4.0f * coast + n * 1.6f * coast;
    const float hills = smoothstep(20.0f, 26.0f, r) * (1.0f - smoothstep(28.0f, 40.0f, r));
    h += hills * std::max(0.0f, fbm(x * 0.09f, z * 0.09f, 3, 5u)) * 4.0f;
    const float ridge = 1.0f - std::fabs(fbm(x * 0.028f, z * 0.028f, 5, 23u));
    h += smoothstep(50.0f, 90.0f, r + n * 14.0f) * (3.0f + 22.0f * ridge * ridge * ridge);
    const float plateau = 1.0f - smoothstep(12.5f, 16.0f, r);
    return h + (kPlazaY - h) * plateau;
}

float terrain_normal_y(float x, float z) {
    const float e = 0.3f;
    const float dx = (terrain_height(x + e, z) - terrain_height(x - e, z)) / (2.0f * e);
    const float dz = (terrain_height(x, z + e) - terrain_height(x, z - e)) / (2.0f * e);
    return 1.0f / std::sqrt(dx * dx + 1.0f + dz * dz);
}

void build_forest(Mesh& foliage, Mesh& bark) {
    Mesh crown;
    append_mesh(crown, make_cylinder(1.0f, 0.0f, 1.7f, 9, true), translate({0.0f, 0.7f, 0.0f}));
    append_mesh(crown, make_cylinder(0.78f, 0.0f, 1.45f, 9, true), translate({0.0f, 1.4f, 0.0f}));
    append_mesh(crown, make_cylinder(0.55f, 0.0f, 1.2f, 9, true), translate({0.0f, 2.05f, 0.0f}));
    const Mesh trunk = make_cylinder(0.14f, 0.09f, 1.0f, 6, false);

    Rng rng{0x5eed7ee5ull};
    u32 trees = 0;
    for (u32 attempt = 0; attempt < 40000 && trees < 520; ++attempt) {
        const float x = rng.range(-75.0f, 75.0f), z = rng.range(-75.0f, 75.0f);
        const float size = rng.range(0.75f, 1.6f);
        const float yaw = rng.range(0.0f, 2.0f * kPi);
        const float r = std::sqrt(x * x + z * z);
        if (r < 24.0f || r > 72.0f) continue;
        if (fbm(x * 0.06f, z * 0.06f, 2, 41u) < -0.05f) continue; // clearings between groves
        const float h = terrain_height(x, z);
        if (h < 0.5f || h > 11.0f || terrain_normal_y(x, z) < 0.82f) continue;
        const Mat4 xf = translate({x, h - 0.15f, z}) * rotate_y(yaw) * scale(size);
        append_mesh(foliage, crown, xf);
        append_mesh(bark, trunk, xf);
        ++trees;
    }
}

void add_crystal(Mesh& dst, Rng& rng, Vec3 base, float size) {
    const Mesh c =
        make_bipyramid(6, rng.range(0.12f, 0.3f) * size, rng.range(0.8f, 2.4f) * size, 0.35f * size);
    append_mesh(dst, c,
                translate(base) * rotate_y(rng.range(0.0f, 2.0f * kPi)) * rotate_x(rng.range(-0.5f, 0.5f)) *
                    rotate_z(rng.range(-0.5f, 0.5f)));
}

void build_crystals(Mesh& violet, Mesh& cyan) {
    Rng rng{0xc0ffee11ull};
    u32 clusters = 0;
    for (u32 attempt = 0; attempt < 20000 && clusters < 70; ++attempt) {
        const float x = rng.range(-60.0f, 60.0f), z = rng.range(-60.0f, 60.0f);
        const float r = std::sqrt(x * x + z * z);
        if (r < 15.0f || r > 60.0f) continue;
        const float h = terrain_height(x, z);
        if (h < -0.6f || h > 6.0f || terrain_normal_y(x, z) < 0.7f) continue;
        Mesh& dst = fbm(x * 0.05f, z * 0.05f, 2, 77u) > 0.0f ? violet : cyan;
        const u32 count = 3 + u32(rng.next() * 4.0f);
        for (u32 i = 0; i < count; ++i) {
            const float cx = x + rng.range(-0.9f, 0.9f), cz = z + rng.range(-0.9f, 0.9f);
            add_crystal(dst, rng, {cx, terrain_height(cx, cz) - 0.1f, cz}, i == 0 ? 1.4f : 1.0f);
        }
        ++clusters;
    }
    // A few giant spires at the foot of the mountains.
    for (u32 i = 0; i < 7; ++i) {
        const float a = float(i) * 0.9f + 0.4f, r = 50.0f + 3.0f * float(i % 3);
        const float x = r * std::sin(a), z = r * std::cos(a);
        add_crystal(i % 2 ? cyan : violet, rng, {x, terrain_height(x, z) - 0.5f, z}, 5.0f);
    }
}

void build_ruins(Mesh& floor, Mesh& stone) {
    // Raised plaza: a step ring and the tiled floor disc.
    append_mesh(stone, make_cylinder(12.6f, 12.6f, 1.6f, 72, true), translate({0.0f, kPlazaY - 1.4f, 0.0f}));
    append_mesh(floor, make_cylinder(11.6f, 11.6f, 1.2f, 72, true), translate({0.0f, kFloorY - 1.2f, 0.0f}));

    // Ring of columns; column 4 is broken and its drum has fallen, two lintels are gone.
    const Mesh plinth = make_box({0.62f, 0.22f, 0.62f});
    const Mesh shaft = make_cylinder(0.42f, 0.36f, 4.4f, 20, false);
    const Mesh broken = make_cylinder(0.42f, 0.39f, 2.1f, 20, true);
    const Mesh capital = make_box({0.62f, 0.2f, 0.62f});
    const float step = 2.0f * kPi / float(kColumns);
    const float top = kFloorY + 0.44f + 4.4f + 0.4f; // capital top
    for (u32 k = 0; k < kColumns; ++k) {
        const float a = float(k) * step;
        const Vec3 p{kColumnRing * std::cos(a), kFloorY, kColumnRing * std::sin(a)};
        const Mat4 at = translate(p) * rotate_y(-a);
        append_mesh(stone, plinth, at * translate({0.0f, 0.22f, 0.0f}));
        if (k == 4) {
            append_mesh(stone, broken, at * translate({0.0f, 0.44f, 0.0f}));
            continue;
        }
        append_mesh(stone, shaft, at * translate({0.0f, 0.44f, 0.0f}));
        append_mesh(stone, capital, at * translate({0.0f, top - kFloorY - 0.2f, 0.0f}));
    }
    const Mesh lintel = make_box({2.75f, 0.24f, 0.42f});
    for (u32 k = 0; k < kColumns; ++k) {
        if (k == 3 || k == 4 || k == 9) continue;
        const float a = (float(k) + 0.5f) * step;
        const float r = kColumnRing * std::cos(step * 0.5f);
        append_mesh(stone, lintel,
                    translate({r * std::cos(a), top + 0.24f, r * std::sin(a)}) * rotate_y(0.5f * kPi - a));
    }
    {
        const float a = 4.0f * step + 0.35f;
        append_mesh(stone, make_cylinder(0.4f, 0.4f, 1.7f, 18, true),
                    translate({10.4f * std::cos(a), kFloorY + 0.4f, 10.4f * std::sin(a)}) * rotate_y(0.7f) *
                        rotate_z(0.5f * kPi) * translate({0.0f, -0.85f, 0.0f}));
    }

    // Stepped altar under the knot.
    append_mesh(stone, make_cylinder(2.4f, 2.4f, 0.35f, 40, true), translate({0.0f, kFloorY, 0.0f}));
    append_mesh(stone, make_cylinder(1.7f, 1.7f, 0.5f, 40, true), translate({0.0f, kFloorY + 0.35f, 0.0f}));
    append_mesh(stone, make_cylinder(0.9f, 0.65f, 0.9f, 32, true), translate({0.0f, kFloorY + 0.85f, 0.0f}));

    // Four obelisks guarding the plateau.
    const Mesh obelisk = make_box({0.45f, 2.2f, 0.45f});
    const Mesh tip = make_bipyramid(4, 0.64f, 0.9f, 0.01f);
    for (u32 i = 0; i < 4; ++i) {
        const float a = (float(i) + 0.5f) * 0.5f * kPi;
        const float x = 14.5f * std::cos(a), z = 14.5f * std::sin(a);
        const float y = terrain_height(x, z) - 0.2f;
        const Mat4 at = translate({x, y, z}) * rotate_y(-a);
        append_mesh(stone, obelisk, at * translate({0.0f, 2.2f, 0.0f}));
        append_mesh(stone, tip, at * translate({0.0f, 4.4f, 0.0f}) * rotate_y(0.25f * kPi));
    }
}

void build_shard_ring(Mesh& shards) {
    Rng rng{0x5a4d5ull};
    constexpr u32 kShards = 28;
    for (u32 i = 0; i < kShards; ++i) {
        const float a = 2.0f * kPi * float(i) / float(kShards) + rng.range(-0.08f, 0.08f);
        const float r = 3.4f + rng.range(-0.3f, 0.3f);
        const Mesh s =
            make_bipyramid(5, rng.range(0.08f, 0.16f), rng.range(0.25f, 0.5f), rng.range(0.2f, 0.4f));
        append_mesh(shards, s,
                    translate({r * std::cos(a), rng.range(-0.5f, 0.5f), r * std::sin(a)}) *
                        rotate_x(rng.range(-1.2f, 1.2f)) * rotate_z(rng.range(-1.2f, 1.2f)));
    }
}

constexpr Vec3 kOrbColors[SanctuaryScene::kOrbs] = {
    {1.0f, 0.55f, 0.15f}, {0.2f, 0.8f, 1.0f},  {1.0f, 0.25f, 0.7f},
    {0.35f, 1.0f, 0.4f},  {0.6f, 0.35f, 1.0f}, {1.0f, 0.85f, 0.6f},
};

} // namespace

SanctuaryScene::SanctuaryScene()
    : terrain_(make_heightfield(kWorldHalf, 256, terrain_height)), water_(make_ground_plane(kWorldHalf, 40)),
      knot_(make_torus_knot(2, 3, 1.7f, 0.2f, 1024, 32)),
      // Shadow proxy for the knot: same curve and tube, 1/10 of the triangles. It is set up once
      // per shadow map it lands in (sun cascades and all six orb cube maps).
      knot_shadow_(make_torus_knot(2, 3, 1.7f, 0.2f, 256, 12)), orb_(make_uv_sphere(0.3f, 14, 24)) {
    build_forest(foliage_, bark_);
    build_crystals(crystal_violet_, crystal_cyan_);
    build_ruins(floor_, stone_);
    build_shard_ring(shards_);

    using SM = ShadingModel;
    materials_[kMatTerrain] = {SM::kTerrain, {1.0f, 1.0f, 1.0f}, 0.3f, {}, 0.0f, {0.5f, 10.0f, 0.0f, 0.0f}};
    materials_[kMatWater] = {SM::kWater, {0.06f, 0.30f, 0.36f}, 3.0f, {}, 0.0f, {0.08f, 0.0f, 0.0f, 0.0f}};
    materials_[kMatFloor] = {SM::kStone, {0.58f, 0.54f, 0.48f}, 0.15f, {}, 0.0f, {0.0f, 0.0f, 1.45f, 8.0f}};
    materials_[kMatStone] = {SM::kStone, {0.52f, 0.49f, 0.45f}, 0.15f, {}, 0.0f, {}};
    materials_[kMatFoliage] = {SM::kFoliage, {0.10f, 0.22f, 0.08f}, 0.04f, {}, 0.0f, {}};
    materials_[kMatBark] = {SM::kMatte, {0.22f, 0.15f, 0.10f}, 0.02f, {}, 0.0f, {}};
    materials_[kMatCrystalViolet] = {SM::kCrystal, {0.45f, 0.20f, 0.95f},    1.2f, {0.8f, 0.6f, 1.0f},
                                     1.4f,         {0.18f, 0.0f, 0.0f, 0.0f}};
    materials_[kMatCrystalCyan] = {SM::kCrystal, {0.15f, 0.70f, 0.85f},    1.2f, {0.6f, 1.0f, 1.0f},
                                   1.2f,         {0.18f, 0.0f, 0.0f, 0.0f}};
    materials_[kMatGold] = {SM::kMetal, {0.95f, 0.66f, 0.26f}, 1.4f, {1.0f, 0.75f, 0.45f}, 0.5f, {}};
    for (u32 i = 0; i < kOrbs; ++i)
        materials_[kMatOrb0 + i] = {SM::kEmissive, kOrbColors[i], 0.0f, {}, 0.0f, {3.0f, 1.2f, 0.0f, 0.0f}};

    instances_[kInstTerrain] = {&terrain_, Mat4::identity(), kMatTerrain};
    instances_[kInstWater] = {&water_, Mat4::identity(), kMatWater};
    instances_[kInstFloor] = {&floor_, Mat4::identity(), kMatFloor};
    instances_[kInstStone] = {&stone_, Mat4::identity(), kMatStone};
    instances_[kInstFoliage] = {&foliage_, Mat4::identity(), kMatFoliage};
    instances_[kInstBark] = {&bark_, Mat4::identity(), kMatBark};
    instances_[kInstCrystalViolet] = {&crystal_violet_, Mat4::identity(), kMatCrystalViolet};
    instances_[kInstCrystalCyan] = {&crystal_cyan_, Mat4::identity(), kMatCrystalCyan};
    instances_[kInstKnot] = {&knot_, Mat4::identity(), kMatGold, &knot_shadow_};
    instances_[kInstShards] = {&shards_, Mat4::identity(), kMatCrystalCyan};
    for (u32 i = 0; i < kOrbs; ++i) instances_[kInstOrb0 + i] = {&orb_, Mat4::identity(), kMatOrb0 + i};

    lighting_.key_dir = {-0.80f, 0.30f, -0.30f};
    lighting_.key_color = {1.7f, 1.2f, 0.75f};
    lighting_.fill_dir = {0.6f, 0.35f, 0.5f};
    // Faint: the fill is unshadowed, so it lights every face turned away from the sun. Much
    // stronger and those faces stop reading as shaded next to the shadows they cast; the
    // hemispheric sky ambient carries the light in the shade.
    lighting_.fill_color = {0.045f, 0.06f, 0.11f};
    lighting_.sky_zenith = {0.10f, 0.17f, 0.40f};
    lighting_.sky_horizon = {0.95f, 0.55f, 0.32f};
    lighting_.ground_ambient = {0.10f, 0.08f, 0.06f};
    lighting_.fog_density = 0.009f;
    lighting_.fog_height_falloff = 0.12f;
    lighting_.fog_base_height = 0.0f;
    lighting_.fog_sun_scatter = 0.35f;
    lighting_.exposure = 0.9f;
    lighting_.point_count = kOrbs;
    lighting_.materials = materials_;
    lighting_.shadow.cascades = 4;
    lighting_.shadow.resolution = 1024;
    lighting_.shadow.splits[0] = 14.0f; // camera orbits ~22 units from the altar
    lighting_.shadow.splits[1] = 32.0f;
    lighting_.shadow.splits[2] = 70.0f;
    lighting_.shadow.splits[3] = 160.0f; // mountain ring
    // Contact shading at column bases, altar steps, under the lintels, between trees and crystals.
    lighting_.ao.radius = 1.5f;
    lighting_.ao.intensity = 4.0f;

    camera_.fovy_radians = 55.0f * kPi / 180.0f;
    camera_.near_z = 0.05f;
    update(0.0);
}

void SanctuaryScene::update(double t) {
    const float tf = static_cast<float>(t);
    lighting_.time = tf;

    instances_[kInstKnot].model =
        translate({0.0f, kKnotY, 0.0f}) * rotate_y(tf * 0.5f) * rotate_x(tf * 0.31f) * scale(1.15f);
    instances_[kInstShards].model =
        translate({0.0f, kKnotY, 0.0f}) * rotate_y(-tf * 0.35f) * rotate_x(0.25f * std::sin(tf * 0.4f));

    for (u32 i = 0; i < kOrbs; ++i) {
        const float fi = float(i);
        const float dir = (i & 1) ? -1.0f : 1.0f;
        const float a = dir * tf * (0.45f + 0.07f * fi) + fi * (2.0f * kPi / float(kOrbs));
        const float r = 5.6f + 0.9f * std::sin(tf * 0.5f + fi * 1.7f);
        const Vec3 p{r * std::cos(a), kFloorY + 2.6f + 1.3f * std::sin(tf * 0.9f + fi * 1.1f),
                     r * std::sin(a)};
        instances_[kInstOrb0 + i].model = translate(p);
        // Each orb shadows its light (cube map); its own sphere is left out of that map.
        lighting_.points[i] = {p, kOrbColors[i] * 10.0f, 10.0f, true, kInstOrb0 + i};
    }

    const float orbit = 0.7f + tf * 0.07f;
    const float radius = 22.0f + 3.0f * std::sin(tf * 0.11f);
    camera_.position = {radius * std::sin(orbit), kFloorY + 7.5f + 2.0f * std::sin(tf * 0.17f + 0.5f),
                        radius * std::cos(orbit)};
    camera_.target = {0.0f, kFloorY + 2.2f, 0.0f};
}

} // namespace tw
