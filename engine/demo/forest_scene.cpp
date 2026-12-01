#include "demo/forest_scene.hpp"

#include "core/assert.hpp"
#include "demo/impostor_bake.hpp"
#include "demo/procedural.hpp"
#include "demo/undergrowth.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace tw {

namespace {

using demo::fbm;
using demo::Rng;

constexpr float kWorldHalf = 420.0f;
constexpr float kForestHalf = 170.0f; // trees fill [-kForestHalf, kForestHalf]^2
constexpr float kSpacing = 4.3f;       // jittered grid of tree sites: a dense stand
constexpr float kTrailRadius = 75.0f; // the walk: a winding loop around the origin
constexpr float kTrailClear = 1.3f;   // no trunks closer to the trail's middle (it is ~1.2 m wide)
constexpr float kWalkSpeed = 1.1f;    // m/s, roughly
// Terrain: a fine heightfield in tiles around the wood (culled per tile), a coarse one beyond.
constexpr float kDetailHalf = 190.0f;
constexpr u32 kTileCells = 42; // per tile side: 0.9 m cells
constexpr u32 kMaskSize = 1024; // trail/bank mask over the fine terrain: 0.37 m per texel
// Culling and detail, by distance from the eye to the tree's bounding sphere.
constexpr float kFar = 130.0f;      // beyond: not drawn (trunks and fog hide it)
constexpr float kLodNeedles = 4.0f; // beyond: side-shoot pictures (about the spacing of the trees)
constexpr float kLodCards = 60.0f;  // beyond: a picture of the whole tree
constexpr float kShadowFar = 110.0f; // = last shadow split: farther casters cannot matter

// The trail: a loop around the origin whose radius wanders (periodic in the angle, so it closes),
// winding left and right every few tens of metres.
float trail_radius(float a) {
    return kTrailRadius + 9.0f * std::sin(3.0f * a + 0.7f) + 4.0f * std::sin(7.0f * a + 2.1f) +
           1.5f * std::sin(13.0f * a + 4.0f);
}
float trail_radius_slope(float a) { // d trail_radius / da
    return 27.0f * std::cos(3.0f * a + 0.7f) + 28.0f * std::cos(7.0f * a + 2.1f) + 19.5f * std::cos(13.0f * a + 4.0f);
}
// Distance from (x, z) to the trail's middle: the radial offset from the loop, scaled by how
// steeply the loop crosses the radius (exact for a straight stretch, close elsewhere).
float trail_distance(float x, float z) {
    const float a = std::atan2(z, x), r = trail_radius(a), dr = trail_radius_slope(a);
    return std::fabs(std::sqrt(x * x + z * z) - r) * r / std::sqrt(r * r + dr * dr);
}

// Rolling hills with smaller knolls and hummocks; far hills ring the wood.
float hills(float x, float z) {
    const float r = std::sqrt(x * x + z * z);
    const float far = smoothstep(200.0f, 380.0f, r) * (10.0f + 30.0f * fbm(x * 0.008f, z * 0.008f, 3, 9u));
    return 16.0f * fbm(x * 0.007f, z * 0.007f, 4, 5u) + 4.0f * fbm(x * 0.03f, z * 0.03f, 3, 11u) +
           0.6f * fbm(x * 0.15f, z * 0.15f, 2, 17u) + far;
}

// The ground: the hills, with the trail cut into them: level across its width (on a slope a bank
// rises on the uphill side) and worn a little below the ground beside it.
float terrain_height(float x, float z) {
    const float h = hills(x, z);
    const float d = trail_distance(x, z);
    if (d > 2.4f) return h;
    const float a = std::atan2(z, x), r = trail_radius(a);
    const float centre = hills(r * std::cos(a), r * std::sin(a));
    const float level = 1.0f - smoothstep(0.7f, 2.4f, d);
    return h + (centre - h) * level - 0.22f * (1.0f - smoothstep(0.35f, 1.1f, d));
}

// A square of the fine terrain from (x0, z0), `size` wide, cells x cells quads; texture
// coordinates over the whole fine terrain [-kDetailHalf, kDetailHalf]^2 (the trail mask).
Mesh make_terrain_tile(float x0, float z0, float size, u32 cells) {
    Mesh m;
    m.enable_uv();
    const u32 n = cells + 1;
    m.resize_vertices(n * n);
    const float step = size / float(cells), e = 0.3f;
    for (u32 j = 0; j < n; ++j)
        for (u32 i = 0; i < n; ++i) {
            const float x = x0 + step * float(i), z = z0 + step * float(j);
            const float dx = (terrain_height(x + e, z) - terrain_height(x - e, z)) / (2.0f * e);
            const float dz = (terrain_height(x, z + e) - terrain_height(x, z - e)) / (2.0f * e);
            m.set_vertex(j * n + i, {x, terrain_height(x, z), z}, normalize(Vec3{-dx, 1.0f, -dz}));
            m.set_uv(j * n + i, (x + kDetailHalf) / (2.0f * kDetailHalf), (z + kDetailHalf) / (2.0f * kDetailHalf));
        }
    m.indices.resize(usize(cells) * cells * 6);
    u32* idx = m.indices.data();
    for (u32 j = 0; j < cells; ++j)
        for (u32 i = 0; i < cells; ++i) {
            const u32 a = j * n + i, b = a + 1, c = a + n + 1, d = a + n;
            *idx++ = a; *idx++ = d; *idx++ = c; // counter-clockwise seen from above
            *idx++ = a; *idx++ = c; *idx++ = b;
        }
    return m;
}

// Firs of a few heights. Detail 0 (needles) and 1 (side-shoot pictures) are the same firs (same
// seed, same draws); the coarse version (detail 2, fewer, wider shoots) only casts shadows.
demo::FirParams fir_params(u32 kind, u32 detail, const demo::ShootPictures* pictures) {
    demo::FirParams p;
    p.seed = 0x5000ull + kind;
    const float size = 0.8f + 0.1f * float(kind); // kinds 0..4: 0.8 .. 1.2
    p.height = 21.0f * size;
    // Crowded: the trees grow up rather than out, and the shaded lower branches die, leaving bare
    // trunks with dead twigs below a high, narrow crown.
    p.crown_base = 5.5f + 4.0f * size;
    p.crown_radius = 2.4f * std::sqrt(size);
    p.trunk_radius = 0.3f * size;
    p.detail = detail;
    p.pictures = pictures;
    if (detail < 2) {
        p.whorl_step = 0.45f;
        p.whorl_branches = 6;
        p.shoot_step = 0.22f;
        if (detail == 1) {
            p.trunk_sides = 7;
            p.branch_sides = 3;
        }
    } else {
        p.whorl_step = 0.85f;
        p.whorl_branches = 5;
        p.shoot_step = 0.36f;
        p.card_scale = 1.3f;
        p.trunk_sides = 5;
        p.branch_sides = 0;
        p.dead_twigs = false;
        p.normal_bend = 0.65f;
    }
    return p;
}


} // namespace

ForestScene::ForestScene()
    // The coarse terrain sinks under the fine tiles, which cover it.
    : terrain_(make_heightfield(kWorldHalf, 260,
                                [](float x, float z) {
                                    const float inside = std::max(std::fabs(x), std::fabs(z));
                                    return terrain_height(x, z) - 0.6f * (1.0f - smoothstep(kDetailHalf - 6.0f, kDetailHalf, inside));
                                })),
      terrain_shadow_(
          make_heightfield(kWorldHalf, 110, [](float x, float z) { return terrain_height(x, z) - 0.6f; })) {
    // --- Materials ----------------------------------------------------------------------------
    using SM = ShadingModel;
    // Forest floor: the meadow shader, all leaf litter (the litter disc covers the wood).
    materials_[kMatGround] = {SM::kMeadow, {0.95f, 0.72f, 0.55f}, 0.03f, {}, 0.0f, {900.0f, 0.0f, 0.0f, 0.0f}};
    // Fir bark: grey-brown, with lichen rather than moss.
    materials_[kMatBark] = {SM::kBark, {0.17f, 0.15f, 0.14f},      0.05f, {0.08f, 0.09f, 0.06f},
                            0.25f,     {6.0f, 0.022f, 0.45f, 0.0f}};
    // Needles: dark blue-green in the shade, the year's new growth at the tips brighter. Thick
    // needles let little light through (low translucency). The side-shoot pictures are white
    // silhouettes with normals: their cards take the needles' materials, textured and cut out.
    const Vec3 leaf_base[kLeafKinds] = {
        {0.014f, 0.040f, 0.024f}, {0.022f, 0.062f, 0.032f}, {0.045f, 0.11f, 0.04f}};
    const Vec3 leaf_blotch[kLeafKinds] = {
        {0.024f, 0.05f, 0.03f}, {0.035f, 0.075f, 0.04f}, {0.07f, 0.14f, 0.05f}};
    for (u32 k = 0; k < kLeafKinds; ++k) {
        MaterialDesc m{SM::kFoliage, leaf_base[k], 0.1f, leaf_blotch[k], 0.0f, {0.25f, 0.3f, 0.5f, 1.1f}};
        m.two_sided = true;
        materials_[kMatLeaf0 + k] = m;
        m.texture = 0;
        m.cutout = true;
        materials_[kMatCard0 + k] = m;
    }
    // Tree pictures carry the baked albedo (blotches included): white base, no blotches of their own.
    for (u32 k = 0; k < kKinds; ++k) {
        MaterialDesc m{SM::kFoliage, {1.0f, 1.0f, 1.0f}, 0.1f, {}, 0.0f, {0.25f, 0.0f, 0.5f, 1.1f}};
        m.texture = i32(1 + k);
        m.cutout = true;
        materials_[kMatImpostor0 + k] = m;
    }
    // The fine terrain: litter, moss and the trail from its mask (the texture after the trees').
    materials_[kMatFloor] = {SM::kForestFloor, {1.0f, 1.0f, 1.0f}, 0.04f, {}, 0.0f, {}};
    materials_[kMatFloor].texture = i32(1 + kKinds);
    // Ferns: fresh green, lit through from behind; the frond picture cut out.
    materials_[kMatFern] = {SM::kFoliage, {0.05f, 0.13f, 0.025f}, 0.12f, {0.09f, 0.18f, 0.03f}, 0.0f, {0.8f, 0.25f, 0.35f, 1.4f}};
    materials_[kMatFern].texture = i32(2 + kKinds);
    materials_[kMatFern].cutout = true;
    materials_[kMatFern].two_sided = true;
    // Grass on the banks: the meadow model's own patches, darker and greener in the shade.
    materials_[kMatGrass] = {SM::kGrass, {0.6f, 0.85f, 0.5f}, 0.06f, {}, 0.0f, {0.01f, 1e4f, 1e4f, 0.6f}};
    materials_[kMatGrass].two_sided = true;
    // Grey-brown rock, mossy on top; fallen trunks with moss along their upper side.
    materials_[kMatBoulder] = {SM::kBoulder, {0.27f, 0.25f, 0.22f}, 0.08f, {0.05f, 0.11f, 0.02f}, 0.9f, {}};
    materials_[kMatLog] = {SM::kBark, {0.14f, 0.11f, 0.09f}, 0.04f, {0.05f, 0.1f, 0.02f}, 0.7f, {6.0f, 0.03f, 0.2f, 0.0f}};
    for (MaterialDesc& m : materials_) m.merge_edges = true;

    // --- Tree kinds, baked pictures -----------------------------------------------------------
    bake_kinds();

    // --- Fine terrain: tiles, and the trail mask they show (r: trail, g: its mossy banks) -------
    {
        std::vector<float> r(usize(kMaskSize) * kMaskSize), g(r.size()), b(r.size(), 0.0f);
        for (u32 j = 0; j < kMaskSize; ++j)
            for (u32 i = 0; i < kMaskSize; ++i) {
                const float x = (float(i) + 0.5f) / float(kMaskSize) * 2.0f * kDetailHalf - kDetailHalf;
                const float z = (float(j) + 0.5f) / float(kMaskSize) * 2.0f * kDetailHalf - kDetailHalf;
                const float d = trail_distance(x, z) + 0.25f * fbm(x * 0.6f, z * 0.6f, 2, 23u); // ragged edges
                const float trail = 1.0f - smoothstep(0.45f, 0.8f, d);
                r[usize(j) * kMaskSize + i] = trail;
                g[usize(j) * kMaskSize + i] = (1.0f - smoothstep(0.8f, 2.6f, d)) * (1.0f - trail);
            }
        TextureSource src;
        src.width = src.height = kMaskSize;
        src.r = r.data();
        src.g = g.data();
        src.b = b.data();
        textures_.push_back(Texture::build(src));
    }
    // The fern frond, seen from above, white (the material colours it): 1024 x 512, as fronds
    // brush past the eye.
    {
        const Mesh frond = demo::fern_frond(0xfe7ull);
        const MaterialDesc white[1] = {{SM::kMatte, {1.0f, 1.0f, 1.0f}, 0.0f, {}, 0.0f, {}}};
        const MeshInstance inst[1] = {{&frond, Mat4::identity(), 0}};
        demo::BakeView view;
        view.centre = {0.5f, 0.0f, 0.0f};
        view.forward = {0, -1, 0};
        view.up = {0, 0, -1};
        view.half_height = 0.275f;
        demo::BakeSettings bs;
        bs.frame_width = 1024;
        bs.frame_height = 512;
        textures_.push_back(demo::bake_atlas(inst, white, {}, std::span<const demo::BakeView>(&view, 1), 1024, 512, bs));
    }
    const float tile = 2.0f * kDetailHalf / float(kTilesPerSide);
    for (u32 ty = 0; ty < kTilesPerSide; ++ty)
        for (u32 tx = 0; tx < kTilesPerSide; ++tx) {
            Tile& t = tiles_[ty * kTilesPerSide + tx];
            t.mesh = make_terrain_tile(-kDetailHalf + tile * float(tx), -kDetailHalf + tile * float(ty), tile, kTileCells);
            float lo = 1e30f, hi = -1e30f;
            for (u32 v = 0; v < t.mesh.vertex_count(); ++v) {
                lo = std::min(lo, t.mesh.py[v]);
                hi = std::max(hi, t.mesh.py[v]);
            }
            t.centre = {-kDetailHalf + tile * (float(tx) + 0.5f), 0.5f * (lo + hi), -kDetailHalf + tile * (float(ty) + 0.5f)};
            t.radius = std::sqrt(0.5f * tile * tile + 0.25f * (hi - lo) * (hi - lo));
        }

    // --- Placement: a jittered grid, thinned into glades, kept off the path and the rocks ------
    plan_rocks();
    auto on_rock = [&](float x, float z) {
        for (const Rock& r : rocks_) {
            const float dx = r.at.x - x, dz = r.at.z - z, reach = r.reach + 0.6f;
            if (dx * dx + dz * dz < reach * reach) return true;
        }
        return false;
    };
    Rng rng{0xf0e5ull};
    const i32 n = i32(2.0f * kForestHalf / kSpacing);
    for (i32 j = 0; j < n; ++j)
        for (i32 i = 0; i < n; ++i) {
            const float x = -kForestHalf + (float(i) + rng.range(0.15f, 0.85f)) * kSpacing;
            const float z = -kForestHalf + (float(j) + rng.range(0.15f, 0.85f)) * kSpacing;
            const float yaw = rng.range(0.0f, kTwoPi), s = rng.range(0.8f, 1.2f), ph = rng.range(0.0f, kTwoPi);
            const u32 kind = u32(rng.next() * float(kKinds)) % kKinds;
            if (trail_distance(x, z) < kTrailClear) continue;
            if (fbm(x * 0.025f, z * 0.025f, 2, 31u) < -0.45f) continue; // rare small glades
            if (on_rock(x, z)) continue;
            Placed p;
            p.foot = {x, terrain_height(x, z) - 0.15f, z};
            p.yaw = yaw;
            p.scale = s;
            p.phase = ph;
            p.kind = kind;
            const Kind& k = kinds_[kind];
            const Vec3 c = k.centre * s;
            const float cy = std::cos(yaw), sy = std::sin(yaw);
            p.centre = p.foot + Vec3{cy * c.x + sy * c.z, c.y, -sy * c.x + cy * c.z};
            p.radius = k.radius * s;
            p.top = k.top * s;
            trees_.push_back(p);
        }

    // --- Instances: the ground, then (bark, leaves..., picture) per tree, set per frame by update
    // The coarse terrain casts the hills' shadows for both (through its proxy); the fine tiles
    // cast nothing.
    instances_.resize(kFirstTree + kPerTree * trees_.size());
    instances_[0] = {&terrain_, Mat4::identity(), kMatGround, nullptr, false}; // its proxy casts (static)
    for (u32 i = 0; i < kTiles; ++i) instances_[1 + i] = {&tiles_[i].mesh, Mat4::identity(), kMatFloor, nullptr, false};
    for (u32 t = 0; t < trees_.size(); ++t) {
        MeshInstance* inst = &instances_[kFirstTree + kPerTree * t];
        inst[0] = {&no_mesh_, Mat4::identity(), kMatBark, nullptr, false};
        for (u32 k = 0; k < kLeafKinds; ++k) inst[1 + k] = {&no_mesh_, Mat4::identity(), kMatLeaf0 + k, nullptr, false};
        // The tree's picture: turned to the eye, so it casts nothing (the stand-ins above do).
        inst[1 + kLeafKinds] = {&no_mesh_, Mat4::identity(), kMatImpostor0 + trees_[t].kind, nullptr, false};
    }
    place_undergrowth();

    // --- Static shadow casters, cached (ShadowSettings::cache_static) ----------------------------
    // Every tree once, through the same stand-ins whatever its detail on screen: the side-shoot
    // cards' bark and leaf stand-ins, coarse ones in the far cascade. Then the terrain's proxy,
    // boulders and logs.
    static_.push_back({&terrain_shadow_, Mat4::identity(), kMatGround});
    for (const Placed& p : trees_) {
        const Kind& kind = kinds_[p.kind];
        const Mat4 m = translate(p.foot) * rotate_y(p.yaw) * scale(p.scale);
        static_.push_back({&kind.cards.bark, m, kMatBark, nullptr, true, &kind.coarse.bark});
        for (u32 k = 0; k < kLeafKinds; ++k)
            static_.push_back({&kind.cards.leaf_shadow[k], m, kMatCard0 + k, nullptr, true, &kind.coarse.leaf_shadow[k]});
    }
    for (const Prop& pr : props_)
        if (instances_[pr.instance].casts_shadow) {
            static_.push_back({pr.mesh, instances_[pr.instance].model, instances_[pr.instance].material});
            instances_[pr.instance].casts_shadow = false;
        }

    // --- Lighting: mid-afternoon sun slanting through the canopy -------------------------------
    lighting_.key_dir = {-0.62f, 0.55f, -0.45f};
    lighting_.key_color = {2.2f, 1.9f, 1.4f};
    lighting_.fill_dir = {0.6f, 0.3f, 0.5f};
    lighting_.fill_color = {0.02f, 0.035f, 0.05f};
    lighting_.sky_zenith = {0.12f, 0.27f, 0.6f};
    lighting_.sky_horizon = {0.55f, 0.6f, 0.55f};
    lighting_.ground_ambient = {0.04f, 0.06f, 0.02f};
    lighting_.ambient_scale = 0.5f;
    lighting_.fog_density = 0.012f;
    lighting_.fog_height_falloff = 0.03f;
    lighting_.fog_base_height = 0.0f;
    lighting_.fog_sun_scatter = 0.5f;
    lighting_.cloud_cover = 0.25f;
    lighting_.exposure = 1.1f;
    lighting_.materials = materials_;
    lighting_.textures = textures_;
    lighting_.depth_bounds = true; // trunks and crowns hide most of the wood behind them
    lighting_.shadow.cascades = 3;
    lighting_.shadow.resolution = 1024;
    lighting_.shadow.splits[0] = 14.0f;
    lighting_.shadow.splits[1] = 40.0f;
    lighting_.shadow.splits[2] = kShadowFar;
    lighting_.shadow.caster_reach = 40.0f;
    lighting_.shadow.cache_static = true;
    lighting_.shadow.far_from = 2; // the outer cascade casts through the coarse stand-ins
    lighting_.ao.radius = 1.2f;
    lighting_.ao.intensity = 2.5f;

    camera_.fovy_radians = 55.0f * kPi / 180.0f;
    camera_.near_z = 0.05f;
    update(0.0);
}

void ForestScene::update(double t) {
    const float tf = static_cast<float>(t);
    lighting_.time = tf;

    // Walk the trail, looking ahead along it, glancing about a little.
    auto trail_at = [](float a, float lift) {
        const float r = trail_radius(a);
        const float x = r * std::cos(a), z = r * std::sin(a);
        return Vec3{x, terrain_height(x, z) + lift, z};
    };
    const float a = 0.3f + tf * kWalkSpeed / kTrailRadius;
    camera_.position = trail_at(a, 1.65f + 0.03f * std::sin(tf * 5.0f));
    Vec3 ahead = trail_at(a + 0.1f, 1.4f + 0.8f * std::sin(tf * 0.05f));
    const Vec3 along = normalize(ahead - camera_.position);
    const Vec3 across = normalize(cross(along, Vec3{0, 1, 0}));
    camera_.target = ahead + across * (2.5f * std::sin(tf * 0.09f + 1.0f));

    // Per-tree culling against a view cone wide enough for any aspect up to 2.4:1 (the scene does
    // not know the framebuffer's), as the grass in "tree" does.
    const Vec3 eye = camera_.position;
    const Vec3 fwd = normalize(camera_.target - eye);
    const float ty = std::tan(0.5f * camera_.fovy_radians);
    const float cone = std::atan(ty * std::sqrt(1.0f + 2.4f * 2.4f));
    const float cos_cone = std::cos(cone), sin_cone = std::sin(cone);
    TW_CHECK(cone < 0.5f * kPi);
    // The sphere is in view if the angle off the view axis to its centre is below the cone's plus
    // the sphere's angular radius a (sin a = radius / d); compared as cosines, without trig.
    auto in_view = [&](Vec3 c, float radius, float far) {
        const Vec3 to = c - eye;
        const float d = length(to);
        if (d - radius > far) return false;
        if (d <= radius) return true;
        const float sin_a = radius / d, cos_a = std::sqrt(1.0f - sin_a * sin_a);
        return dot(to, fwd) > d * (cos_cone * cos_a - sin_cone * sin_a);
    };
    // A detailed tree is in view if any slab of its crown profile is: a tall fir's bounding sphere
    // holds every near tree, whichever way the eye looks. Each slab's sphere is padded for the
    // sway (a tilt below 0.01 radians about the foot).
    auto detailed_in_view = [&](const Placed& p, const Kind& kind) {
        if (!in_view(p.centre, p.radius, kFar)) return false;
        const float h = kind.slab_h * p.scale, pad = 0.02f * p.radius;
        for (u32 s = 0; s < kSlabs; ++s) {
            const float y = p.foot.y + (kind.slab_y0 + (float(s) + 0.5f) * kind.slab_h) * p.scale;
            const float r = kind.slab_reach[s] * p.scale;
            if (in_view({p.foot.x, y, p.foot.z}, std::sqrt(r * r + 0.25f * h * h) + pad, kFar)) return true;
        }
        return false;
    };

    for (u32 i = 0; i < kTiles; ++i)
        instances_[1 + i].mesh = in_view(tiles_[i].centre, tiles_[i].radius, kFar) ? &tiles_[i].mesh : &no_mesh_;
    for (const Prop& p : props_)
        instances_[p.instance].mesh = in_view(p.centre, p.radius, p.far) ? p.mesh : &no_mesh_;

    const float gust = 0.6f + 0.4f * std::sin(tf * 0.27f) * std::sin(tf * 0.13f + 0.7f);
    for (u32 i = 0; i < trees_.size(); ++i) {
        const Placed& p = trees_[i];
        MeshInstance* inst = &instances_[kFirstTree + kPerTree * i];
        // Detail by the distance to the tree's crown: to its trunk axis, less the crown's reach
        // (a bounding sphere is far too coarse for a tall, narrow fir).
        const Kind& kind = kinds_[p.kind];
        const float axis_y = std::clamp(eye.y, p.foot.y, p.foot.y + p.top);
        const float d = length(eye - Vec3{p.foot.x, axis_y, p.foot.z}) - kind.reach * p.scale;
        const u32 lod = d < kLodNeedles ? 0u : d < kLodCards ? 1u : 2u;
        // (The profile does not bound a picture: it is baked from above too, and turned to the eye.)
        const bool visible = lod < 2 ? detailed_in_view(p, kind) : in_view(p.centre, p.radius, kFar);
        MeshInstance& picture = inst[1 + kLeafKinds];
        picture.mesh = &no_mesh_;
        if (!visible) { // its shadow is cached (static_casters)
            for (u32 k = 0; k < 1 + kLeafKinds; ++k) inst[k].mesh = &no_mesh_;
            continue;
        }
        if (lod < 2) {
            // A gentle sway of the whole tree about its foot (its cached shadow stands still:
            // the sway is far below a shadow texel).
            const float sway = 0.006f * gust * std::sin(tf * 0.9f + p.phase);
            const Mat4 m =
                translate(p.foot) * rotate_z(sway) * rotate_x(0.6f * sway) * rotate_y(p.yaw) * scale(p.scale);
            const KindLod& kl = lod == 0 ? kind.needles : kind.cards;
            inst[0].mesh = &kl.bark;
            inst[0].model = m;
            for (u32 k = 0; k < kLeafKinds; ++k) {
                inst[1 + k].mesh = &kl.leaves[k];
                inst[1 + k].material = (lod == 0 ? kMatLeaf0 : kMatCard0) + k;
                inst[1 + k].model = m;
            }
            continue;
        }
        // The tree's picture: turned to the eye, the one baked from the nearest direction.
        for (u32 k = 0; k < 1 + kLeafKinds; ++k) inst[k].mesh = &no_mesh_;
        const float dx = eye.x - p.foot.x, dz = eye.z - p.foot.z;
        const float theta = std::atan2(dx, dz);
        const float step = kTwoPi / float(kAzimuths);
        const float local = theta - p.yaw;
        const i32 az = (i32(std::lround(local / step)) % i32(kAzimuths) + i32(kAzimuths)) % i32(kAzimuths);
        const float lift = p.foot.y + kind.impostor_lift * p.scale;
        const float elev = std::atan2(eye.y - lift, std::sqrt(dx * dx + dz * dz));
        const u32 row = elev > 12.5f * kPi / 180.0f ? 1u : 0u;
        picture.mesh = &kind.impostor[row * kAzimuths + u32(az)];
        picture.model = translate(p.foot) * rotate_y(theta) * scale(p.scale);
    }
}

// Bakes the side-shoot pictures, grows every kind at each level, and bakes each kind's pictures
// from its side-shoot-card level.
void ForestScene::bake_kinds() {
    textures_.reserve(3 + kKinds);
    // Side shoots of 8 lengths and a plain needled shoot, seen from above, white: 256 x 128
    // texels each (u along the shoot, as ShootPictures lays them out), 4 per row of a 1024 x 512
    // atlas.
    {
        // Bushier than the needle level: a picture stands in for shoots seen from afar, where
        // the gaps between real needles close up (a top view of the needle geometry covers only
        // about a quarter of the card).
        demo::FirParams base = fir_params(0, 0, nullptr);
        base.needles_per_step = 6;
        base.needle_width = 0.009f;
        std::vector<Mesh> shoots;
        std::vector<demo::BakeView> views;
        for (u32 v = 0; v <= demo::ShootPictures::kVariants; ++v) {
            const bool plain = v == demo::ShootPictures::kVariants;
            const float len = plain ? 0.4f : 0.15f + 0.1f * float(v);
            if (!plain) pictures_.length[v] = len;
            shoots.push_back(demo::side_shoot_needles(base, len, 0x51ull + v, plain));
            demo::BakeView view;
            view.centre = {0.5f * (demo::kCardFront - demo::kCardBack) * len, 0.0f, 0.0f};
            view.forward = {0, -1, 0};
            view.up = {0, 0, -1}; // image right = +x (along the shoot), image down = +z
            view.half_height = demo::kCardHalfWidth * len;
            views.push_back(view);
        }
        const MaterialDesc white[1] = {{ShadingModel::kMatte, {1.0f, 1.0f, 1.0f}, 0.0f, {}, 0.0f, {}}};
        demo::BakeSettings bs;
        bs.frame_width = 256;
        bs.frame_height = 128;
        bs.columns = 4;
        // All shoots in one atlas, each view seeing only its own shoot: they stand 100 m apart
        // along z, beyond the narrow cameras' sight of their neighbours.
        std::vector<MeshInstance> inst;
        for (u32 v = 0; v < views.size(); ++v) {
            inst.push_back({&shoots[v], translate({0.0f, 0.0f, 100.0f * float(v)}), 0});
            views[v].centre.z += 100.0f * float(v);
        }
        textures_.push_back(demo::bake_atlas(inst, white, {}, views, 1024, 512, bs));
        for (u32 v = 0; v <= demo::ShootPictures::kVariants; ++v) {
            const demo::FrameRect r = demo::bake_frame_rect(v, 1024, 512, bs);
            float* out = v < demo::ShootPictures::kVariants ? pictures_.rect[v] : pictures_.plain_rect;
            out[0] = r.u0;
            out[1] = r.v0;
            out[2] = r.u1;
            out[3] = r.v1;
        }
    }

    for (u32 k = 0; k < kKinds; ++k) {
        Kind& kind = kinds_[k];
        auto take = [](demo::Fir&& f, KindLod& kl) {
            kl.bark = std::move(f.bark);
            kl.leaves = std::move(f.needles);
            kl.leaf_shadow = std::move(f.needle_shadow);
        };
        take(demo::grow_fir(fir_params(k, 0, nullptr)), kind.needles);
        take(demo::grow_fir(fir_params(k, 1, &pictures_)), kind.cards);
        take(demo::grow_fir(fir_params(k, 2, nullptr)), kind.coarse);

        Vec3 lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
        float rxz = 0.0f;
        auto grow = [&](const Mesh& m) {
            for (u32 v = 0; v < m.vertex_count(); ++v) {
                lo = {std::min(lo.x, m.px[v]), std::min(lo.y, m.py[v]), std::min(lo.z, m.pz[v])};
                hi = {std::max(hi.x, m.px[v]), std::max(hi.y, m.py[v]), std::max(hi.z, m.pz[v])};
                rxz = std::max(rxz, std::sqrt(m.px[v] * m.px[v] + m.pz[v] * m.pz[v]));
            }
        };
        for (const KindLod* kl : {&kind.needles, &kind.cards}) {
            grow(kl->bark);
            for (const Mesh& m : kl->leaves) grow(m);
        }
        kind.centre = (lo + hi) * 0.5f;
        kind.radius = 0.5f * length(hi - lo);
        kind.top = hi.y;
        kind.reach = rxz;
        // Crown profile: each triangle widens every slab its height range touches by its farthest
        // vertex from the axis (no point of a triangle is farther than its vertices).
        kind.slab_y0 = lo.y;
        kind.slab_h = (hi.y - lo.y) / float(kSlabs);
        auto slab_of = [&](float y) {
            return std::min(kSlabs - 1, u32(std::max(0.0f, (y - lo.y) / kind.slab_h)));
        };
        auto profile = [&](const Mesh& m) {
            for (u32 t = 0; t < m.triangle_count(); ++t) {
                float y0 = 1e30f, y1 = -1e30f, r = 0.0f;
                for (u32 c = 0; c < 3; ++c) {
                    const u32 v = m.indices[3 * t + c];
                    y0 = std::min(y0, m.py[v]);
                    y1 = std::max(y1, m.py[v]);
                    r = std::max(r, std::sqrt(m.px[v] * m.px[v] + m.pz[v] * m.pz[v]));
                }
                for (u32 s = slab_of(y0); s <= slab_of(y1); ++s)
                    kind.slab_reach[s] = std::max(kind.slab_reach[s], r);
            }
        };
        for (const KindLod* kl : {&kind.needles, &kind.cards}) {
            profile(kl->bark);
            for (const Mesh& m : kl->leaves) profile(m);
        }

        // The tree's pictures: 64 x 256 texels (1:4), 8 directions around it at eye height and
        // 8 from 25 degrees above, from the side-shoot-card level. Half the picture's height
        // covers half the tree's height, and its width the crown.
        const float half_h = std::max(0.5f * (hi.y + 0.5f), 4.08f * rxz);
        kind.impostor_lift = half_h - 0.3f;
        std::vector<demo::BakeView> views;
        for (u32 row = 0; row < kElevations; ++row)
            for (u32 az = 0; az < kAzimuths; ++az) {
                const float a = kTwoPi * float(az) / float(kAzimuths);
                const float e = row ? 25.0f * kPi / 180.0f : 0.0f;
                const Vec3 to_eye{std::sin(a) * std::cos(e), std::sin(e), std::cos(a) * std::cos(e)};
                demo::BakeView v;
                v.centre = {0.0f, kind.impostor_lift, 0.0f};
                v.forward = -to_eye;
                v.up = {0, 1, 0};
                v.half_height = half_h;
                views.push_back(v);
            }
        std::vector<MeshInstance> inst = {{&kind.cards.bark, Mat4::identity(), kMatBark}};
        for (u32 l = 0; l < kLeafKinds; ++l) inst.push_back({&kind.cards.leaves[l], Mat4::identity(), kMatCard0 + l});
        demo::BakeSettings bs;
        bs.frame_width = 64;
        bs.frame_height = 256;
        bs.columns = kAzimuths;
        // Only the materials before the pictures' own (theirs name textures not baked yet).
        const std::span<const MaterialDesc> mats(materials_.data(), kMatImpostor0);
        textures_.push_back(demo::bake_atlas(inst, mats, std::span<const Texture>(textures_.data(), 1), views, 512,
                                             512, bs));
        // One quad per picture, facing +z, u to the right and v down like the picture.
        const float half_w = half_h * float(bs.frame_width) / float(bs.frame_height);
        for (u32 v = 0; v < kViews; ++v) {
            const demo::FrameRect r = demo::bake_frame_rect(v, 512, 512, bs);
            Mesh& q = kind.impostor[v];
            q.enable_uv();
            q.resize_vertices(4);
            const float y0 = kind.impostor_lift - half_h, y1 = kind.impostor_lift + half_h;
            const Vec3 pos[4] = {{-half_w, y0, 0}, {half_w, y0, 0}, {half_w, y1, 0}, {-half_w, y1, 0}};
            const float u[4] = {r.u0, r.u1, r.u1, r.u0}, vv[4] = {r.v1, r.v1, r.v0, r.v0};
            for (u32 i = 0; i < 4; ++i) {
                q.set_vertex(i, pos[i], {0, 0, 1});
                q.set_uv(i, u[i], vv[i]);
            }
            q.indices.resize(6);
            const u32 idx[6] = {0, 1, 2, 0, 2, 3};
            for (u32 i = 0; i < 6; ++i) q.indices[i] = idx[i];
        }
    }
}

// Ferns everywhere (thickest on the trail's banks), grass along the trail, boulders and fallen
// logs scattered over the wood; one instance each, after the trees'.
void ForestScene::place_undergrowth() {
    const float pic[4] = {0.0f, 0.0f, 1.0f, 1.0f}; // the frond picture fills its texture
    for (u32 v = 0; v < ferns_.size(); ++v) ferns_[v] = demo::make_fern(0x70ull + v, 10 + 2 * v, 1.1f, pic);
    for (u32 v = 0; v < boulders_.size(); ++v) boulders_[v] = demo::make_boulder(0xb0ull + v, 1.0f);
    for (u32 v = 0; v < big_boulders_.size(); ++v) big_boulders_[v] = demo::make_boulder(0xbb0ull + v, 1.0f, true);
    const float log_len[4] = {5.0f, 6.5f, 8.0f, 10.0f};
    for (u32 v = 0; v < logs_.size(); ++v) logs_[v] = demo::make_log(0x10ull + v, log_len[v], 0.3f);
    for (u32 v = 0; v < grass_.size(); ++v) {
        demo::GrassParams gp;
        gp.seed = 0x9a0ull + v;
        gp.size = 1.6f;
        gp.density = 22.0f;
        gp.height = 0.38f;
        gp.stalks = 0.0f;
        grass_[v] = demo::make_grass_tile(gp);
    }

    Rng rng{0x0dd5ull};
    std::vector<MeshInstance> extra;
    auto add = [&](const Mesh* mesh, const Mat4& model, u32 material, bool casts, Vec3 centre, float radius,
                   float far) {
        props_.push_back({u32(instances_.size() + extra.size()), mesh, centre, radius, far});
        extra.push_back({&no_mesh_, model, material, nullptr, casts});
    };
    const float lim = kDetailHalf - 8.0f;
    // Ferns: on a jittered 1.8 m grid, often beside the trail, now and then elsewhere.
    for (float z = -lim; z < lim; z += 1.8f)
        for (float x = -lim; x < lim; x += 1.8f) {
            const float px = x + rng.range(0.0f, 1.8f), pz = z + rng.range(0.0f, 1.8f);
            const float d = trail_distance(px, pz);
            const float p = d < 0.9f ? 0.0f : 0.16f + 0.6f * (1.0f - smoothstep(1.0f, 4.5f, d));
            const float roll = rng.next(), s = rng.range(0.7f, 1.35f), yaw = rng.range(0.0f, kTwoPi);
            const u32 v = u32(rng.next() * 3.0f) % 3u;
            if (roll >= p) continue;
            const Vec3 at{px, terrain_height(px, pz) - 0.05f, pz};
            add(&ferns_[v], translate(at) * rotate_y(yaw) * scale(s), kMatFern, false, at + Vec3{0, 0.45f * s, 0},
                1.25f * s, 35.0f);
        }
    // Grass in tufted patches on both banks of the trail, standing on the slope; the layers
    // thin out with distance.
    const float far_layer[demo::kGrassLayers] = {24.0f, 17.0f, 12.0f, 8.0f};
    for (float z = -lim; z < lim; z += 1.4f)
        for (float x = -lim; x < lim; x += 1.4f) {
            const float px = x + rng.range(0.0f, 0.6f), pz = z + rng.range(0.0f, 0.6f);
            const float d = trail_distance(px, pz);
            const float roll = rng.next(), yaw = rng.range(0.0f, kTwoPi);
            const u32 v = u32(rng.next() * 2.0f) % 2u;
            if (d < 0.75f || d > 2.6f || roll > 0.8f) continue;
            const float e = 0.5f, h = terrain_height(px, pz);
            Mat4 slope = Mat4::identity();
            slope(1, 0) = (terrain_height(px + e, pz) - terrain_height(px - e, pz)) / (2.0f * e);
            slope(1, 2) = (terrain_height(px, pz + e) - terrain_height(px, pz - e)) / (2.0f * e);
            const Mat4 m = translate({px, h, pz}) * slope * rotate_y(yaw);
            for (u32 l = 0; l < demo::kGrassLayers; ++l)
                add(&grass_[v].blades[l], m, kMatGrass, false, {px, h + 0.2f, pz}, 1.2f, far_layer[l]);
        }
    // Boulders: scattered, more near the trail, now and then a big one.
    for (u32 k = 0; k < 3000; ++k) {
        const float px = rng.range(-lim, lim), pz = rng.range(-lim, lim);
        const float d = trail_distance(px, pz);
        const float r = rng.next() < 0.1f ? rng.range(0.8f, 1.5f) : rng.range(0.2f, 0.65f);
        const float keep = rng.next(), yaw = rng.range(0.0f, kTwoPi);
        const u32 v = u32(rng.next() * 4.0f) % 4u;
        if (d < 0.8f + r || keep > 0.35f + 0.6f * (1.0f - smoothstep(2.0f, 8.0f, d))) continue;
        const Vec3 at{px, terrain_height(px, pz) - 0.15f * r, pz};
        add(&boulders_[v], translate(at) * rotate_y(yaw) * scale(r), kMatBoulder, true, at + Vec3{0, 0.3f * r, 0},
            1.4f * r, 90.0f);
    }
    // The big granite blocks (plan_rocks).
    for (const Rock& r : rocks_)
        add(&big_boulders_[r.variant], translate(r.at) * rotate_y(r.yaw) * scale(r.radius), kMatBoulder, true,
            r.at + Vec3{0, 0.4f * r.radius, 0}, 1.7f * r.radius, 130.0f);
    // Fallen trunks lying along the slope, none across the trail.
    for (u32 k = 0; k < 700; ++k) {
        const float px = rng.range(-lim, lim), pz = rng.range(-lim, lim), yaw = rng.range(0.0f, kTwoPi);
        const u32 v = u32(rng.next() * 4.0f) % 4u;
        const float s = rng.range(0.75f, 1.15f), len = log_len[v] * s;
        const Vec3 dir{std::cos(yaw), 0.0f, -std::sin(yaw)}; // rotate_y(yaw) applied to +x
        bool clear = true;
        for (u32 i = 0; i <= 6 && clear; ++i) {
            const Vec3 q = Vec3{px, 0, pz} + dir * (len * float(i) / 6.0f);
            clear = trail_distance(q.x, q.z) > 1.4f;
        }
        if (!clear) continue;
        const float h0 = terrain_height(px, pz), h1 = terrain_height(px + dir.x * len, pz + dir.z * len);
        const float pitch = std::atan2(h1 - h0, len);
        const Vec3 at{px, h0 + 0.2f * s, pz};
        add(&logs_[v], translate(at) * rotate_y(yaw) * rotate_z(pitch) * scale(s), kMatLog, true,
            at + dir * (0.5f * len) + Vec3{0, 0.5f * (h1 - h0), 0}, 0.55f * len + 0.5f, 90.0f);
    }
    instances_.insert(instances_.end(), extra.begin(), extra.end());
}

// Clusters of big granite blocks, as a glacier left them: half of them near the trail (where the
// walk sees them), the rest anywhere; each block clear of the trail, sunk to the lowest ground
// under it so no edge floats on a slope.
void ForestScene::plan_rocks() {
    Rng rng{0x70c5ull};
    const float lim = kDetailHalf - 10.0f;
    for (u32 c = 0; c < 260; ++c) {
        float cx, cz;
        if (c % 2 == 0) {
            const float a = rng.range(0.0f, kTwoPi), side = rng.next() < 0.5f ? -1.0f : 1.0f;
            const float r = trail_radius(a) + side * rng.range(3.5f, 10.0f);
            cx = r * std::cos(a);
            cz = r * std::sin(a);
        } else {
            cx = rng.range(-lim, lim);
            cz = rng.range(-lim, lim);
        }
        const u32 count = 2 + u32(rng.next() * 4.0f);
        for (u32 k = 0; k < count; ++k) {
            const float a = rng.range(0.0f, kTwoPi), dist = k == 0 ? 0.0f : rng.range(2.0f, 5.5f);
            const float px = cx + dist * std::cos(a), pz = cz + dist * std::sin(a);
            const float r = k == 0 ? rng.range(1.0f, 1.8f) : rng.range(0.45f, 1.2f);
            const float yaw = rng.range(0.0f, kTwoPi);
            const u32 v = u32(rng.next() * float(big_boulders_.size())) % u32(big_boulders_.size());
            const float reach = 1.5f * r; // the blocks are stretched up to 1.6 along one axis
            if (std::fabs(px) > lim || std::fabs(pz) > lim) continue;
            if (trail_distance(px, pz) < 0.9f + reach) continue;
            float low = terrain_height(px, pz);
            for (u32 j = 0; j < 8; ++j) {
                const float b = kTwoPi * float(j) / 8.0f;
                low = std::min(low, terrain_height(px + reach * std::cos(b), pz + reach * std::sin(b)));
            }
            rocks_.push_back({{px, low - 0.05f * r, pz}, r, reach, yaw, v});
        }
    }
}

} // namespace tw
