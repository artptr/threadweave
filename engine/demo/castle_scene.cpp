#include "demo/castle_scene.hpp"

#include "demo/geometry.hpp"
#include "demo/procedural.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>

namespace tw {

namespace {

using demo::add_box;
using demo::add_limb;
using demo::add_quad;
using demo::align_y;
using demo::append_scaled;
using demo::fbm;
using demo::Rng;
using demo::smoothstep;

constexpr float kTwoPi = 2.0f * kPi;

// Great hall: interior x in [-15, 15], z in [-13, -3]; walls to y = 10, gables to the ridge.
constexpr float kHallX = 15.0f;
constexpr float kHallN = -13.0f, kHallS = -3.0f;
constexpr float kHallMidZ = -8.0f;
constexpr float kHallOuterN = -14.2f, kHallOuterS = -1.8f;
constexpr float kWallH = 10.0f;
constexpr float kRidgeY = 15.2f;
constexpr float kOuterX = 17.6f; // outer face of the hall's end walls and of the curtain walls
// Courtyard: x in [-16, 16], z in [-1.8, 24].
constexpr float kYardX = 16.0f;
constexpr float kYardS = 24.0f;
constexpr float kCurtainH = 9.0f;
constexpr float kDaisX = 11.0f, kDaisH = 0.45f;
constexpr float kTorchY = 2.9f;
constexpr float kFoot = -1.0f; // walls are sunk below the ground

// Moon direction (towards the moon): south-south-west, 28 degrees up, so its light falls through
// the hall's south windows onto the floor and the foot of the north wall.
constexpr Vec3 kMoonDir{-0.30f, 0.47f, 0.83f};

void box(Mesh& m, Vec3 lo, Vec3 hi) {
    add_box(m, (lo + hi) * 0.5f, (hi - lo) * 0.5f);
}

// Flat triangle facing along `out`.
void add_tri(Mesh& m, Vec3 a, Vec3 b, Vec3 c, Vec3 out) {
    Vec3 n = normalize(cross(b - a, c - a));
    if (dot(n, out) < 0.0f) {
        std::swap(b, c);
        n = -n;
    }
    const u32 i = m.vertex_count();
    m.resize_vertices(i + 3);
    const Vec3 p[3] = {a, b, c};
    for (u32 k = 0; k < 3; ++k) {
        m.px[i + k] = p[k].x;
        m.py[i + k] = p[k].y;
        m.pz[i + k] = p[k].z;
        m.nx[i + k] = n.x;
        m.ny[i + k] = n.y;
        m.nz[i + k] = n.z;
    }
    const usize f = m.indices.size();
    m.indices.resize(f + 3);
    for (u32 k = 0; k < 3; ++k) m.indices[f + k] = i + k;
}

// Closed triangular prism along x from x0 to x1; a, b, c give the (y, z) cross-section (x ignored).
void add_prism_x(Mesh& m, float x0, float x1, Vec3 a, Vec3 b, Vec3 c) {
    const Vec3 g = (a + b + c) * (1.0f / 3.0f);
    auto at = [](Vec3 p, float x) { return Vec3{x, p.y, p.z}; };
    add_tri(m, at(a, x0), at(b, x0), at(c, x0), {-1, 0, 0});
    add_tri(m, at(a, x1), at(b, x1), at(c, x1), {1, 0, 0});
    const Vec3 v[3] = {a, b, c};
    for (int k = 0; k < 3; ++k) {
        const Vec3 p = v[k], q = v[(k + 1) % 3];
        const Vec3 mid = (p + q) * 0.5f;
        add_quad(m, at(p, x0), at(p, x1), at(q, x1), at(q, x0), {0, mid.y - g.y, mid.z - g.z});
    }
}

// ---------------------------------------------------------------------------------------------
// Walls, openings, battlements, towers.

struct Opening {
    float c, hw;              // centre along the wall, half width
    float sill, spring, apex; // bottom, springing of the arch, crown (apex - spring == hw: round)
};

// Two-centred arch of an opening, from its left springing over the crown to its right one.
constexpr int kArchHalf = 8;
constexpr int kArchPts = 2 * kArchHalf + 1;
void arch_outline(const Opening& o, float (&au)[kArchPts], float (&av)[kArchPts]) {
    const float l = o.c - o.hw;
    const float rise = o.apex - o.spring;
    const float R = (o.hw * o.hw + rise * rise) / (2.0f * o.hw); // two-centred arch radius
    const float th_apex = std::acos(std::clamp((o.hw - R) / R, -1.0f, 1.0f));
    for (int k = 0; k <= kArchHalf; ++k) {
        const float th = kPi + (th_apex - kPi) * float(k) / float(kArchHalf);
        au[k] = l + R + R * std::cos(th);
        av[k] = o.spring + R * std::sin(th);
    }
    for (int k = kArchHalf + 1; k < kArchPts; ++k) {
        au[k] = 2.0f * o.c - au[kArchPts - 1 - k];
        av[k] = av[kArchPts - 1 - k];
    }
    au[kArchHalf] = o.c;
    av[kArchHalf] = o.apex;
}

// Wall along x (axis 0: faces +-z, thickness z in [t0, t1]) or along z (axis 1: faces +-x,
// thickness x in [t0, t1]), from u0 to u1 and y0 to y1, pierced by arched openings sorted by c.
// Piers, sills and the wall above are boxes; the spandrels around each arch are fanned from
// their top corners, and the arch soffit is a ring of quads through the wall.
void add_wall(Mesh& m, int axis, float u0, float u1, float t0, float t1, float y0, float y1,
              std::initializer_list<Opening> openings = {}) {
    auto P = [&](float u, float y, float t) { return axis == 0 ? Vec3{u, y, t} : Vec3{t, y, u}; };
    auto slab = [&](float ua, float ub, float ya, float yb) {
        if (ub - ua <= 1e-4f || yb - ya <= 1e-4f) return;
        const Vec3 a = P(ua, ya, t0), b = P(ub, yb, t1);
        box(m, {std::min(a.x, b.x), ya, std::min(a.z, b.z)}, {std::max(a.x, b.x), yb, std::max(a.z, b.z)});
    };
    const Vec3 dir_t = axis == 0 ? Vec3{0, 0, 1} : Vec3{1, 0, 0};
    const Vec3 dir_u = axis == 0 ? Vec3{1, 0, 0} : Vec3{0, 0, 1};
    float cur = u0;
    for (const Opening& o : openings) {
        const float l = o.c - o.hw, r = o.c + o.hw;
        slab(cur, l, y0, y1);
        slab(l, r, y0, o.sill);
        slab(l, r, o.apex, y1);
        cur = r;
        constexpr int kHalf = kArchHalf;
        constexpr int kPts = kArchPts;
        float au[kPts], av[kPts];
        arch_outline(o, au, av);
        for (int k = 0; k + 1 < kPts; ++k) {
            const float cu = k < kHalf ? l : r; // fan corner
            for (const float t : {t0, t1}) {
                const Vec3 out = dir_t * (t == t0 ? -1.0f : 1.0f);
                add_tri(m, P(cu, o.apex, t), P(au[k], av[k], t), P(au[k + 1], av[k + 1], t), out);
            }
            const float mu = 0.5f * (au[k] + au[k + 1]), mv = 0.5f * (av[k] + av[k + 1]);
            add_quad(m, P(au[k], av[k], t0), P(au[k + 1], av[k + 1], t0), P(au[k + 1], av[k + 1], t1),
                     P(au[k], av[k], t1), dir_u * (o.c - mu) + Vec3{0, o.spring - mv, 0});
        }
    }
    slab(cur, u1, y0, y1);
}

// Glass filling an opening of a wall made by add_wall (same axis), in the plane at thickness t:
// a fan over the opening's outline (convex: a rectangle under a pointed arch).
void add_window_glass(Mesh& m, int axis, float t, const Opening& o) {
    auto P = [&](float u, float y) { return axis == 0 ? Vec3{u, y, t} : Vec3{t, y, u}; };
    const Vec3 out = axis == 0 ? Vec3{0, 0, 1} : Vec3{1, 0, 0};
    float au[kArchPts], av[kArchPts];
    arch_outline(o, au, av);
    std::vector<Vec3> ring = {P(o.c - o.hw, o.sill), P(o.c + o.hw, o.sill)};
    for (int k = kArchPts; k-- > 0;) ring.push_back(P(au[k], av[k]));
    const Vec3 centre = P(o.c, 0.5f * (o.sill + o.spring));
    for (usize k = 0; k < ring.size(); ++k) add_tri(m, centre, ring[k], ring[(k + 1) % ring.size()], out);
}

// Parapet with merlons on a wall top, along axis 0 (x) or 1 (z) from u0 to u1, across t0..t1.
void add_battlements(Mesh& m, int axis, float u0, float u1, float t0, float t1, float y) {
    auto bx = [&](float ua, float ub, float ya, float yb) {
        if (axis == 0)
            box(m, {ua, ya, t0}, {ub, yb, t1});
        else
            box(m, {t0, ya, ua}, {t1, yb, ub});
    };
    bx(u0, u1, y, y + 1.0f);
    constexpr float kMerlon = 0.9f, kGap = 0.65f;
    const float len = u1 - u0;
    const int n = std::max(1, int((len - kMerlon) / (kMerlon + kGap)) + 1);
    const float pitch = n > 1 ? (len - kMerlon) / float(n - 1) : 0.0f;
    for (int i = 0; i < n; ++i) {
        const float a = n > 1 ? u0 + pitch * float(i) : 0.5f * (u0 + u1 - kMerlon);
        bx(a, a + kMerlon, y + 1.0f, y + 1.95f);
    }
}

// Corbelled, crenellated parapet around the top (height h) of a rectangular block.
void add_parapet(Mesh& m, float x0, float x1, float z0, float z1, float h) {
    constexpr float o = 0.35f; // overhang of the parapet
    const float X0 = x0 - o, X1 = x1 + o, Z0 = z0 - o, Z1 = z1 + o;
    box(m, {X0, h - 0.25f, Z0}, {X1, h, Z1}); // corbel table
    // Corbels under it.
    for (int side = 0; side < 4; ++side) {
        const bool along_x = side < 2;
        const float a0 = along_x ? x0 : z0, a1 = along_x ? x1 : z1;
        const int n = int((a1 - a0) / 0.75f);
        for (int i = 0; i < n; ++i) {
            const float a = a0 + (a1 - a0) * (float(i) + 0.5f) / float(n);
            if (along_x) {
                const float z = side == 0 ? z0 : z1, s = side == 0 ? -1.0f : 1.0f;
                box(m, {a - 0.13f, h - 0.8f, std::min(z, z + s * o)},
                    {a + 0.13f, h - 0.25f, std::max(z, z + s * o)});
            } else {
                const float x = side == 2 ? x0 : x1, s = side == 2 ? -1.0f : 1.0f;
                box(m, {std::min(x, x + s * o), h - 0.8f, a - 0.13f},
                    {std::max(x, x + s * o), h - 0.25f, a + 0.13f});
            }
        }
    }
    add_battlements(m, 0, X0, X1, Z0, Z0 + 0.5f, h);
    add_battlements(m, 0, X0, X1, Z1 - 0.5f, Z1, h);
    add_battlements(m, 1, Z0 + 0.5f, Z1 - 0.5f, X0, X0 + 0.5f, h);
    add_battlements(m, 1, Z0 + 0.5f, Z1 - 0.5f, X1 - 0.5f, X1, h);
}

// Square tower with a corbelled, crenellated parapet.
void add_tower(Mesh& m, float x0, float x1, float z0, float z1, float h) {
    box(m, {x0, kFoot, z0}, {x1, h, z1});
    add_parapet(m, x0, x1, z0, z1, h);
}

// ---------------------------------------------------------------------------------------------
// Landscape: the castle crowns a hill; wooded slopes fall away to a valley ringed by hills.

float terrain_height(float x, float z) {
    const float dx = std::max(std::fabs(x) - 22.0f, 0.0f);
    const float dz = std::max(std::max(-20.0f - z, z - 32.0f), 0.0f);
    const float d = std::sqrt(dx * dx + dz * dz);
    const float r = std::sqrt(x * x + (z - 6.0f) * (z - 6.0f));
    float h = -0.6f - 13.0f * smoothstep(4.0f, 70.0f, d) +
              1.2f * fbm(x * 0.05f, z * 0.05f, 3, 5u) * smoothstep(2.0f, 20.0f, d);
    const float ridge = 1.0f - std::fabs(fbm(x * 0.012f, z * 0.012f, 4, 19u));
    h += smoothstep(90.0f, 260.0f, r) * (6.0f + 38.0f * ridge * ridge);
    return h;
}

float terrain_normal_y(float x, float z) {
    const float e = 0.5f;
    const float dx = (terrain_height(x + e, z) - terrain_height(x - e, z)) / (2.0f * e);
    const float dz = (terrain_height(x, z + e) - terrain_height(x, z - e)) / (2.0f * e);
    return 1.0f / std::sqrt(dx * dx + 1.0f + dz * dz);
}

void build_forest(Mesh& foliage, Mesh& bark) {
    Mesh crown;
    append_mesh(crown, make_cylinder(1.0f, 0.0f, 1.9f, 8, true), translate({0.0f, 0.9f, 0.0f}));
    append_mesh(crown, make_cylinder(0.78f, 0.0f, 1.6f, 8, true), translate({0.0f, 1.8f, 0.0f}));
    append_mesh(crown, make_cylinder(0.55f, 0.0f, 1.3f, 8, true), translate({0.0f, 2.6f, 0.0f}));
    const Mesh trunk = make_cylinder(0.16f, 0.1f, 1.2f, 5, false);
    Rng rng{0xca57e11ull};
    u32 trees = 0;
    for (u32 attempt = 0; attempt < 60000 && trees < 1400; ++attempt) {
        const float x = rng.range(-230.0f, 230.0f), z = rng.range(-230.0f, 240.0f);
        const float r = std::sqrt(x * x + (z - 6.0f) * (z - 6.0f));
        if (r < 42.0f || r > 235.0f) continue;
        if (fbm(x * 0.03f, z * 0.03f, 2, 43u) < -0.1f) continue; // meadows between the woods
        const float h = terrain_height(x, z);
        if (h > 22.0f || terrain_normal_y(x, z) < 0.8f) continue;
        const float size = rng.range(1.6f, 3.2f);
        const Mat4 xf = translate({x, h - 0.2f, z}) * rotate_y(rng.range(0.0f, kTwoPi)) * scale(size);
        append_mesh(foliage, crown, xf);
        append_mesh(bark, trunk, xf);
        ++trees;
    }
}

// ---------------------------------------------------------------------------------------------
// Furnishings.

// Wall torch: an iron sconce holding a wooden torch whose flame base is at `f`; `out` is the
// wall's outward normal (horizontal).
void add_sconce(Mesh& wood, Mesh& iron, Vec3 f, Vec3 out) {
    const Vec3 up{0, 1, 0};
    const Vec3 side = cross(up, out);
    const Vec3 wall = f - out * 0.42f; // point on the wall face at the flame's height
    const Vec3 hold = f - up * 0.32f - out * 0.06f;
    // Wall plate and arm.
    const Vec3 plate = wall - up * 0.42f;
    box(iron, plate - side * 0.07f - up * 0.16f, plate + side * 0.07f + up * 0.16f + out * 0.03f);
    add_limb(iron, plate + out * 0.02f, hold - out * 0.02f, 0.018f, 0.016f, 6);
    add_limb(iron, plate + up * 0.12f + out * 0.02f, hold + up * 0.08f, 0.012f, 0.012f, 6);
    // Ring holding the torch.
    append_mesh(iron, make_cylinder(0.05f, 0.05f, 0.05f, 10, true), translate(hold));
    // Torch: stick tilted out from the wall, a charred head.
    add_limb(wood, hold - up * 0.28f - out * 0.06f, f - up * 0.09f, 0.025f, 0.035f, 8);
    append_mesh(iron, make_cylinder(0.045f, 0.055f, 0.11f, 10, true), translate(f - up * 0.11f));
}

// A suit of plate armour on a stand, facing +z, feet at the origin, a sword planted before it.
void build_armor(Mesh& steel, Mesh& leather) {
    const u32 seg = 16;
    auto sph = [&](Mesh& m, Vec3 c, Vec3 s) {
        append_scaled(m, make_uv_sphere(1.0f, 10, seg), s, translate(c));
    };
    // Helmet: rounded skull, pointed visor, gorget.
    sph(steel, {0.0f, 1.66f, 0.0f}, {0.125f, 0.15f, 0.135f});
    append_mesh(steel, make_cylinder(0.085f, 0.0f, 0.17f, 12, true),
                translate({0.0f, 1.62f, 0.07f}) * rotate_x(0.5f * kPi));
    append_mesh(steel, make_cylinder(0.11f, 0.095f, 0.12f, seg, false), translate({0.0f, 1.44f, 0.0f}));
    // Breastplate, backplate and faulds.
    append_scaled(steel, make_cylinder(0.16f, 0.21f, 0.46f, seg, true), {1.0f, 1.0f, 0.72f},
                  translate({0.0f, 0.98f, 0.0f}));
    sph(steel, {0.0f, 1.28f, 0.035f}, {0.19f, 0.17f, 0.14f});
    append_scaled(steel, make_cylinder(0.215f, 0.17f, 0.2f, seg, false), {1.0f, 1.0f, 0.8f},
                  translate({0.0f, 0.8f, 0.0f}));
    // Pauldrons, arms, gauntlets resting on the sword's pommel.
    for (const float s : {-1.0f, 1.0f}) {
        sph(steel, {0.22f * s, 1.39f, 0.0f}, {0.12f, 0.09f, 0.12f});
        const Vec3 sh{0.25f * s, 1.33f, 0.0f}, el{0.27f * s, 1.08f, 0.06f}, wr{0.07f * s, 1.0f, 0.2f};
        add_limb(steel, sh, el, 0.058f, 0.052f, seg);
        sph(steel, el, {0.065f, 0.065f, 0.065f});
        add_limb(steel, el, wr, 0.05f, 0.042f, seg);
        sph(steel, wr + Vec3{-0.02f * s, 0.0f, 0.02f}, {0.05f, 0.045f, 0.06f});
        // Legs: cuisses, poleyns, greaves, sabatons.
        const Vec3 hip{0.1f * s, 0.86f, 0.0f}, kn{0.11f * s, 0.47f, 0.02f}, an{0.11f * s, 0.1f, 0.0f};
        add_limb(steel, hip, kn, 0.08f, 0.064f, seg);
        sph(steel, kn + Vec3{0, 0, 0.02f}, {0.07f, 0.07f, 0.07f});
        add_limb(steel, kn, an, 0.06f, 0.045f, seg);
        sph(steel, {0.11f * s, 0.05f, 0.06f}, {0.06f, 0.05f, 0.14f});
        // Leather straps at elbows and knees.
        append_mesh(leather, make_cylinder(0.068f, 0.068f, 0.025f, 12, false),
                    translate(kn - Vec3{0, 0.06f, 0}));
    }
    // Belt.
    append_scaled(leather, make_cylinder(0.215f, 0.215f, 0.05f, seg, false), {1.0f, 1.0f, 0.74f},
                  translate({0.0f, 0.94f, 0.0f}));
    // Sword planted point-down in front: blade, crossguard, grip, pommel.
    box(steel, {-0.022f, 0.0f, 0.205f}, {0.022f, 0.86f, 0.213f});
    box(steel, {-0.13f, 0.86f, 0.198f}, {0.13f, 0.885f, 0.22f});
    add_limb(leather, {0.0f, 0.885f, 0.209f}, {0.0f, 0.98f, 0.209f}, 0.017f, 0.017f, 8);
    sph(steel, {0.0f, 0.995f, 0.209f}, {0.028f, 0.028f, 0.028f});
}

// Round shield with boss and rim before two crossed swords, hung on a wall facing `out` at `c`.
void add_trophy(Mesh& paint, Mesh& steel, Mesh& gold, Vec3 c, Vec3 out) {
    const Mat4 face = translate(c) * align_y(out);
    // Swords behind the shield, crossed at 40 degrees from vertical.
    for (const float s : {-1.0f, 1.0f}) {
        const Mat4 sw = face * translate({0.0f, 0.03f, 0.0f}) * rotate_y(s * 0.7f + 0.5f * kPi);
        // In this frame x runs along the wall and the blade along z (rotated about the normal).
        add_box(steel, {0.0f, 0.0f, 0.1f}, {0.025f, 0.006f, 0.55f}, sw);
        add_box(gold, {0.0f, 0.0f, -0.47f}, {0.13f, 0.015f, 0.018f}, sw);
        add_box(gold, {0.0f, 0.0f, -0.57f}, {0.018f, 0.015f, 0.09f}, sw);
    }
    append_mesh(paint, make_cylinder(0.42f, 0.42f, 0.05f, 28, true), face * translate({0.0f, 0.06f, 0.0f}));
    append_mesh(gold, make_cylinder(0.45f, 0.44f, 0.04f, 28, false), face * translate({0.0f, 0.07f, 0.0f}));
    append_scaled(steel, make_uv_sphere(1.0f, 8, 14), {0.1f, 0.07f, 0.1f},
                  face * translate({0.0f, 0.11f, 0.0f}));
}

// Hanging banner of width w from y_top down to y_bottom, in front of a wall facing `out`, centred
// on `c` (x, z); gently folded, swallow-tailed, with a gold border and lozenge.
void add_banner(Mesh& cloth, Mesh& trim, Mesh& pole, Vec3 c, Vec3 out, float w, float y_top, float y_bottom) {
    const Vec3 side = cross({0, 1, 0}, out);
    constexpr int kCols = 12, kRows = 10;
    auto point = [&](float u, float v, float lift) { // u in [-1, 1], v in [0, 1] from the top
        const float fold = 0.04f * std::sin(u * 3.0f * kPi + 0.7f) * (0.6f + 0.4f * v);
        const float y = y_top - (y_top - y_bottom) * v;
        return Vec3{c.x, y, c.z} + side * (u * 0.5f * w) + out * (0.06f + fold + lift);
    };
    auto normal = [&](float u, float v) {
        const float d = 0.04f * 3.0f * kPi * std::cos(u * 3.0f * kPi + 0.7f) * (0.6f + 0.4f * v) / (0.5f * w);
        return normalize(out - side * d);
    };
    auto tail = [](float u) { return 1.0f - 0.18f * (1.0f - std::fabs(u)); }; // swallowtail cut
    auto grid = [&](Mesh& m, float u0, float u1, float lift, bool cut) {
        const u32 base = m.vertex_count();
        m.resize_vertices(base + (kCols + 1) * (kRows + 1));
        for (int j = 0; j <= kRows; ++j)
            for (int i = 0; i <= kCols; ++i) {
                const float u = u0 + (u1 - u0) * float(i) / kCols;
                const float v = float(j) / kRows * (cut ? tail(u) : 1.0f);
                const Vec3 p = point(u, v, lift), n = normal(u, v);
                const u32 k = base + u32(j * (kCols + 1) + i);
                m.px[k] = p.x;
                m.py[k] = p.y;
                m.pz[k] = p.z;
                m.nx[k] = n.x;
                m.ny[k] = n.y;
                m.nz[k] = n.z;
            }
        for (int j = 0; j < kRows; ++j)
            for (int i = 0; i < kCols; ++i) {
                const u32 a = base + u32(j * (kCols + 1) + i), b = a + 1, d = a + kCols + 1, e = d + 1;
                const Vec3 pa{m.px[a], m.py[a], m.pz[a]}, pb{m.px[b], m.py[b], m.pz[b]},
                    pd{m.px[d], m.py[d], m.pz[d]};
                const bool flip = dot(cross(pb - pa, pd - pa), out) < 0.0f;
                const u32 tri[6] = {a, flip ? d : b, flip ? b : d, b, flip ? d : e, flip ? e : d};
                const usize f = m.indices.size();
                m.indices.resize(f + 6);
                for (int q = 0; q < 6; ++q) m.indices[f + q] = tri[q];
            }
    };
    grid(cloth, -1.0f, 1.0f, 0.0f, true);
    grid(trim, -1.0f, -0.86f, 0.004f, true);
    grid(trim, 0.86f, 1.0f, 0.004f, true);
    // Lozenge charge.
    const float yc = y_top - 0.42f * (y_top - y_bottom);
    const float hw = 0.22f * w, hh = 0.16f * (y_top - y_bottom);
    const Vec3 o = out * 0.13f;
    const Vec3 cc{c.x, yc, c.z};
    add_quad(trim, cc + o + Vec3{0, hh, 0}, cc + o - side * hw, cc + o - Vec3{0, hh, 0}, cc + o + side * hw,
             out);
    // Pole and finials.
    add_limb(pole, Vec3{c.x, y_top + 0.03f, c.z} + out * 0.07f - side * (0.6f * w),
             Vec3{c.x, y_top + 0.03f, c.z} + out * 0.07f + side * (0.6f * w), 0.03f, 0.03f, 8);
}

// Table top on trestles along x (or z) with a bench on one side.
void add_table(Mesh& top, Mesh& legs, float x0, float x1, float z0, float z1, float y0, float bench_z0,
               float bench_z1) {
    box(top, {x0, y0 + 0.74f, z0}, {x1, y0 + 0.81f, z1});
    const int n = std::max(2, int((x1 - x0) / 2.6f) + 1);
    for (int i = 0; i < n; ++i) {
        const float x = x0 + 0.35f + (x1 - x0 - 0.7f) * float(i) / float(n - 1);
        box(legs, {x - 0.05f, y0, z0 + 0.12f}, {x + 0.05f, y0 + 0.74f, z1 - 0.12f});
        box(legs, {x - 0.07f, y0, z0 + 0.05f}, {x + 0.07f, y0 + 0.07f, z1 - 0.05f});
        box(legs, {x - 0.05f, y0, bench_z0 + 0.04f}, {x + 0.05f, y0 + 0.42f, bench_z1 - 0.04f});
    }
    box(legs, {x0 + 0.3f, y0 + 0.3f, 0.5f * (z0 + z1) - 0.04f},
        {x1 - 0.3f, y0 + 0.38f, 0.5f * (z0 + z1) + 0.04f});
    box(top, {x0 + 0.1f, y0 + 0.42f, bench_z0}, {x1 - 0.1f, y0 + 0.47f, bench_z1});
}

// Candlestick with a candle; returns the flame base.
Vec3 add_candle(Mesh& gold, Mesh& wax, Mesh& flames, Vec3 base, float height) {
    append_mesh(gold, make_cylinder(0.07f, 0.06f, 0.025f, 12, true), translate(base));
    append_mesh(gold, make_cylinder(0.018f, 0.014f, height, 8, false), translate(base));
    append_mesh(gold, make_cylinder(0.04f, 0.045f, 0.02f, 10, true), translate(base + Vec3{0, height, 0}));
    const Vec3 c = base + Vec3{0, height + 0.02f, 0};
    append_mesh(wax, make_cylinder(0.022f, 0.021f, 0.16f, 8, true), translate(c));
    const Vec3 f = c + Vec3{0, 0.17f, 0};
    append_mesh(flames, make_bipyramid(5, 0.014f, 0.06f, 0.012f), translate(f));
    return f;
}

void add_goblet(Mesh& gold, Vec3 p) {
    append_mesh(gold, make_cylinder(0.035f, 0.025f, 0.012f, 10, true), translate(p));
    append_mesh(gold, make_cylinder(0.008f, 0.008f, 0.07f, 6, false), translate(p));
    append_mesh(gold, make_cylinder(0.02f, 0.04f, 0.07f, 12, true), translate(p + Vec3{0, 0.07f, 0}));
}

// Iron ring chandelier with candles, hanging from the roof at height y.
void add_chandelier(Mesh& iron, Mesh& wax, Mesh& flames, Vec3 c) {
    constexpr int kN = 10;
    const float r = 0.95f;
    for (int i = 0; i < kN; ++i) {
        const float a0 = kTwoPi * float(i) / kN, a1 = kTwoPi * float(i + 1) / kN;
        add_limb(iron, c + Vec3{r * std::cos(a0), 0, r * std::sin(a0)},
                 c + Vec3{r * std::cos(a1), 0, r * std::sin(a1)}, 0.03f, 0.03f, 6);
        const Vec3 p = c + Vec3{r * std::cos(a0), 0.03f, r * std::sin(a0)};
        append_mesh(iron, make_cylinder(0.035f, 0.04f, 0.03f, 8, true), translate(p));
        append_mesh(wax, make_cylinder(0.022f, 0.021f, 0.14f, 8, true), translate(p + Vec3{0, 0.03f, 0}));
        append_mesh(flames, make_bipyramid(5, 0.014f, 0.06f, 0.012f), translate(p + Vec3{0, 0.18f, 0}));
    }
    for (int i = 0; i < 3; ++i) {
        const float a = kTwoPi * float(i) / 3.0f;
        add_limb(iron, c + Vec3{r * std::cos(a), 0, r * std::sin(a)}, c + Vec3{0, 1.2f, 0}, 0.012f, 0.012f,
                 4);
    }
    add_limb(iron, c + Vec3{0, 1.2f, 0}, Vec3{c.x, kRidgeY - 0.6f, c.z}, 0.015f, 0.015f, 4);
}

void add_barrel(Mesh& wood, Mesh& iron, Vec3 p, float s) {
    const Mat4 at = translate(p) * scale(s);
    append_mesh(wood, make_cylinder(0.27f, 0.33f, 0.42f, 16, false), at);
    append_mesh(wood, make_cylinder(0.33f, 0.27f, 0.42f, 16, true), at * translate({0, 0.42f, 0}));
    append_mesh(wood, make_cylinder(0.27f, 0.27f, 0.01f, 16, true), at);
    for (const float y : {0.08f, 0.3f, 0.54f, 0.76f}) {
        const float r = 0.27f + 0.06f * (1.0f - std::fabs(y - 0.42f) / 0.42f) + 0.008f;
        append_mesh(iron, make_cylinder(r, r, 0.045f, 16, false), at * translate({0, y, 0}));
    }
}

// Teardrop flame around +y from 0 to h, widest (radius r) a quarter of the way up; smooth normals.
Mesh make_flame(float r, float h, u32 rings, u32 segs) {
    Mesh m;
    auto radius = [&](float v) { return r * 1.9f * std::sqrt(v) * std::pow(1.0f - v, 1.3f); };
    const u32 nv = 2 + (rings - 1) * segs;
    m.resize_vertices(nv);
    auto put = [&](u32 i, Vec3 p, Vec3 n) {
        m.px[i] = p.x;
        m.py[i] = p.y;
        m.pz[i] = p.z;
        m.nx[i] = n.x;
        m.ny[i] = n.y;
        m.nz[i] = n.z;
    };
    put(0, {0, 0, 0}, {0, -1, 0});
    for (u32 i = 1; i < rings; ++i) {
        const float v = float(i) / float(rings);
        const float rr = radius(v), dr = (radius(v + 0.01f) - radius(v - 0.01f)) / (0.02f * h);
        for (u32 j = 0; j < segs; ++j) {
            const float a = kTwoPi * float(j) / float(segs);
            const Vec3 d{std::cos(a), 0.0f, std::sin(a)};
            put(1 + (i - 1) * segs + j, d * rr + Vec3{0, v * h, 0}, normalize(d - Vec3{0, dr, 0}));
        }
    }
    put(nv - 1, {0, h, 0}, {0, 1, 0});
    auto ring = [&](u32 i, u32 j) { return 1 + (i - 1) * segs + j % segs; };
    auto tri = [&](u32 a, u32 b, u32 c) {
        const usize f = m.indices.size();
        m.indices.resize(f + 3);
        m.indices[f] = a;
        m.indices[f + 1] = b;
        m.indices[f + 2] = c;
    };
    for (u32 j = 0; j < segs; ++j) {
        tri(0, ring(1, j), ring(1, j + 1));
        tri(nv - 1, ring(rings - 1, j + 1), ring(rings - 1, j));
        for (u32 i = 1; i + 1 < rings; ++i) {
            tri(ring(i, j), ring(i + 1, j), ring(i + 1, j + 1));
            tri(ring(i, j), ring(i + 1, j + 1), ring(i, j + 1));
        }
    }
    return m;
}

// Camera key: where the camera is and what it looks at.
struct CamKey {
    Vec3 pos, target;
};

// The camera flies these keys in a closed loop, kLoopSeconds / kCamKeys per key.
constexpr CamKey kCamKeys[] = {
    {{-12.6f, 2.5f, -5.4f}, {2.0f, 1.9f, -10.0f}}, // hall, west end: down the hall, moonlight on the floor
    {{-8.5f, 2.0f, -6.6f}, {-2.0f, 1.5f, -11.8f}},
    {{-3.8f, 1.55f, -10.45f}, {-3.5f, 1.4f, -12.4f}}, // close to the polished plate
    {{0.5f, 2.3f, -6.8f}, {6.0f, 1.4f, -11.5f}},      // past the hearth
    {{6.5f, 2.3f, -9.0f}, {14.2f, 2.0f, -8.0f}},      // the dais, throne and banners
    {{8.8f, 3.0f, -6.2f}, {0.0f, 2.2f, -2.5f}},       // turning back to the door
    {{0.8f, 2.3f, -5.0f}, {0.0f, 2.6f, 6.0f}},
    {{0.0f, 2.2f, 1.2f}, {0.0f, 4.0f, 22.0f}},    // out into the courtyard: gatehouse, moon
    {{3.0f, 3.2f, 8.0f}, {-5.0f, 1.2f, 13.0f}},   // brazier and well
    {{9.0f, 6.5f, 14.0f}, {0.0f, 4.5f, 0.0f}},    // rising over the courtyard
    {{12.5f, 11.0f, 9.0f}, {-6.0f, 6.0f, -4.0f}}, // the hall's moonlit facade
    {{8.0f, 15.5f, 17.0f}, {-10.0f, 6.0f, 0.0f}},
    {{-2.0f, 18.5f, 21.5f}, {-2.0f, 6.0f, -6.0f}}, // high over the gate: walls, towers, the hills
    {{-11.0f, 10.0f, 14.0f}, {0.0f, 3.0f, -2.0f}}, // down past the stair
    {{-1.0f, 2.8f, 4.5f}, {0.0f, 2.3f, -8.0f}},    // approaching the hall door
    {{0.0f, 2.3f, -2.4f}, {-8.0f, 2.3f, -7.0f}},   // through the door, turning west
};
constexpr u32 kCamKeyCount = sizeof(kCamKeys) / sizeof(kCamKeys[0]);

constexpr Vec3 kTorchColor{1.0f, 0.5f, 0.19f};

// Flicker of light i at time t, about 1.
float flicker(float t, u32 i) {
    const float fi = float(i);
    return 0.86f + 0.07f * std::sin(t * 11.3f + fi * 1.7f) + 0.05f * std::sin(t * 23.1f + fi * 4.1f) +
           0.03f * std::sin(t * 37.7f + fi * 2.3f);
}
Vec3 jitter(float t, u32 i) {
    const float fi = float(i);
    return {0.012f * std::sin(t * 13.0f + fi), 0.018f * std::sin(t * 9.0f + fi * 2.0f),
            0.012f * std::sin(t * 15.0f + fi * 3.0f)};
}
// Flame instance transform: base at p, leaning and pulsing.
Mat4 flame_xf(Vec3 p, float t, u32 i, float size) {
    const float fi = float(i);
    const float s = size * (0.9f + 0.1f * std::sin(t * 9.7f + fi * 2.1f) + 0.06f * std::sin(t * 17.3f + fi));
    return translate(p) * rotate_y(t * 1.7f + fi) * rotate_z(0.1f * std::sin(t * 6.1f + fi)) *
           rotate_x(0.09f * std::sin(t * 7.3f + fi * 1.3f)) * scale(s);
}

Vec3 catmull_rom(Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3, float t) {
    const float t2 = t * t, t3 = t2 * t;
    return (p1 * 2.0f + (p2 - p0) * t + (p0 * 2.0f - p1 * 5.0f + p2 * 4.0f - p3) * t2 +
            (p1 * 3.0f - p0 - p2 * 3.0f + p3) * t3) *
           0.5f;
}

} // namespace

void CastleScene::Loop::build(std::span<const Vec3> keys, u32 per_segment) {
    const u32 n = u32(keys.size());
    p.clear();
    s.clear();
    for (u32 k = 0; k < n; ++k)
        for (u32 j = 0; j < per_segment; ++j)
            p.push_back(catmull_rom(keys[(k + n - 1) % n], keys[k], keys[(k + 1) % n], keys[(k + 2) % n],
                                    float(j) / float(per_segment)));
    p.push_back(p.front());
    float acc = 0.0f;
    for (usize i = 0; i < p.size(); ++i) {
        if (i > 0) acc += length(p[i] - p[i - 1]);
        s.push_back(acc);
    }
    total = acc;
}

Vec3 CastleScene::Loop::at(float dist, Vec3* tangent) const {
    dist -= total * std::floor(dist / total);
    const usize i =
        std::min<usize>(usize(std::upper_bound(s.begin(), s.end(), dist) - s.begin()), s.size() - 1);
    const usize a = i - 1;
    const float seg = s[i] - s[a];
    const float f = seg > 0.0f ? (dist - s[a]) / seg : 0.0f;
    if (tangent) *tangent = normalize(p[i] - p[a]);
    return lerp(p[a], p[i], f);
}

CastleScene::CastleScene() {
    Mesh& wall = static_[kInstWall];
    Mesh& floor = static_[kInstFloor];
    Mesh& cobble = static_[kInstCobble];
    Mesh& roof = static_[kInstRoof];
    Mesh& wood_x = static_[kInstWoodX];
    Mesh& wood_y = static_[kInstWoodY];
    Mesh& wood_z = static_[kInstWoodZ];
    Mesh& planks = static_[kInstPlanks];
    Mesh& iron = static_[kInstIron];
    Mesh& steel = static_[kInstSteel];
    Mesh& gold = static_[kInstGold];
    Mesh& cloth = static_[kInstCloth];
    Mesh& cloth_gold = static_[kInstClothGold];
    Mesh& paint = static_[kInstPaint];
    Mesh& wax = static_[kInstWax];
    Mesh& ember = static_[kInstEmber];
    Mesh& water = static_[kInstWater];
    Mesh& torch_wood = static_[kInstTorchWood];
    Mesh& torch_iron = static_[kInstTorchIron];
    Mesh& candles = static_[kInstCandles];

    // --- Landscape ------------------------------------------------------------------------------
    static_[kInstTerrain] = make_heightfield(320.0f, 220, terrain_height);
    terrain_shadow_ =
        make_heightfield(320.0f, 110, [](float x, float z) { return terrain_height(x, z) - 0.8f; });
    build_forest(static_[kInstFoliage], static_[kInstBark]);

    // --- Great hall -------------------------------------------------------------------------------
    box(floor, {-kHallX, -0.4f, kHallN}, {kHallX, 0.0f, kHallS});
    // South wall: door and four tall pointed windows facing the courtyard (and the moon).
    constexpr Opening kSouth[4] = {{-10.5f, 0.8f, 3.0f, 6.0f, 7.4f},
                                   {-5.0f, 0.8f, 3.0f, 6.0f, 7.4f},
                                   {5.0f, 0.8f, 3.0f, 6.0f, 7.4f},
                                   {10.5f, 0.8f, 3.0f, 6.0f, 7.4f}};
    add_wall(wall, 0, -kOuterX, kOuterX, kHallS, kHallOuterS, kFoot, kWallH,
             {kSouth[0], kSouth[1], {0.0f, 1.5f, 0.0f, 3.3f, 5.0f}, kSouth[2], kSouth[3]});
    // North wall: two high lancets.
    constexpr Opening kNorth[2] = {{-10.5f, 0.45f, 6.2f, 7.6f, 8.6f}, {10.5f, 0.45f, 6.2f, 7.6f, 8.6f}};
    add_wall(wall, 0, -kOuterX, kOuterX, kHallOuterN, kHallN, kFoot, kWallH, {kNorth[0], kNorth[1]});
    // End walls; a tall window behind the dais.
    constexpr Opening kDais{kHallMidZ, 1.2f, 4.6f, 7.8f, 9.4f};
    add_wall(wall, 1, kHallN, kHallS, -kOuterX, -kHallX, kFoot, kWallH);
    add_wall(wall, 1, kHallN, kHallS, kHallX, kOuterX, kFoot, kWallH, {kDais});
    // Stained glass in every window, set in the middle of the wall. It is transparent, so the
    // moonlight still falls through in shafts (glass casts no shadow).
    Mesh& glass = static_[kInstGlass];
    for (const Opening& o : kSouth) add_window_glass(glass, 0, 0.5f * (kHallS + kHallOuterS), o);
    for (const Opening& o : kNorth) add_window_glass(glass, 0, 0.5f * (kHallN + kHallOuterN), o);
    add_window_glass(glass, 1, 0.5f * (kHallX + kOuterX), kDais);
    // Gables and the wedges that carry the roof over the long walls.
    const float pitch = (kRidgeY - kWallH) / (kHallMidZ - kHallOuterN); // rise per unit run
    const float roof_at_inner = kWallH + pitch * (kHallS - kHallOuterS) * -1.0f;
    for (const float sx : {-1.0f, 1.0f}) {
        const float x0 = sx < 0 ? -kOuterX : kHallX, x1 = sx < 0 ? -kHallX : kOuterX;
        add_prism_x(wall, x0, x1, {0, kWallH, kHallOuterN}, {0, kWallH, kHallOuterS},
                    {0, kRidgeY, kHallMidZ});
    }
    add_prism_x(wall, -kHallX, kHallX, {0, kWallH, kHallS}, {0, kWallH, kHallOuterS},
                {0, roof_at_inner, kHallS});
    add_prism_x(wall, -kHallX, kHallX, {0, kWallH, kHallN}, {0, kWallH, kHallOuterN},
                {0, roof_at_inner, kHallN});
    // Roof: plank deck inside, slates outside, over the full length with eaves.
    {
        const float run = kHallMidZ - kHallOuterN, rise = kRidgeY - kWallH;
        const float a = std::atan2(rise, run), len = std::sqrt(run * run + rise * rise);
        for (const float sg : {1.0f, -1.0f}) {
            const Vec3 nrm{0.0f, std::cos(a), sg * std::sin(a)};
            const Vec3 down{0.0f, -std::sin(a), sg * std::cos(a)}; // along the slope towards the eave
            const Vec3 ridge{0.0f, kRidgeY, kHallMidZ};
            const float l0 = -0.15f, l1 = len + 0.8f; // from just past the ridge to the eave overhang
            const Vec3 mid = ridge + down * (0.5f * (l0 + l1));
            const Mat4 rot = translate(mid) * rotate_x(sg * a);
            add_box(planks, {0.0f, -0.06f, 0.0f}, {kOuterX + 0.6f, 0.06f, 0.5f * (l1 - l0)}, rot);
            add_box(roof, {0.0f, 0.12f, 0.0f}, {kOuterX + 0.7f, 0.12f, 0.5f * (l1 - l0)}, rot);
            // Principal rafters and purlins.
            for (int i = -3; i <= 3; ++i)
                add_box(wood_z, {0.0f, -0.32f, 0.0f}, {0.13f, 0.2f, 0.5f * (len - 0.6f)},
                        translate(ridge + down * (0.5f * len) + Vec3{4.0f * float(i), 0, 0}) *
                            rotate_x(sg * a));
            add_box(wood_x, {}, {kHallX, 0.14f, 0.12f},
                    translate(ridge + down * (0.55f * len) + nrm * -0.26f) * rotate_x(sg * a));
        }
        box(roof, {-kOuterX - 0.7f, kRidgeY + 0.05f, kHallMidZ - 0.3f},
            {kOuterX + 0.7f, kRidgeY + 0.38f, kHallMidZ + 0.3f});
        // Trusses: tie beams, king posts, ridge beam.
        for (int i = -3; i <= 3; ++i) {
            const float x = 4.0f * float(i);
            box(wood_z, {x - 0.17f, 9.25f, kHallN}, {x + 0.17f, 9.72f, kHallS});
            box(wood_y, {x - 0.14f, 9.72f, kHallMidZ - 0.14f},
                {x + 0.14f, kRidgeY - 0.3f, kHallMidZ + 0.14f});
            for (const float sg : {1.0f, -1.0f}) // braces from the post to the rafters
                add_limb(wood_z, {x, 11.0f, kHallMidZ + sg * 0.1f}, {x, 12.6f, kHallMidZ + sg * 2.4f}, 0.09f,
                         0.09f, 6);
        }
        box(wood_x, {-kHallX, kRidgeY - 0.62f, kHallMidZ - 0.15f},
            {kHallX, kRidgeY - 0.25f, kHallMidZ + 0.15f});
    }

    // Hearth in the north wall: jambs, mantel, hood and chimney breast, fire.
    {
        const float zf = kHallN; // wall face
        box(wall, {-2.05f, 0.0f, zf}, {-1.5f, 2.3f, zf + 1.15f});
        box(wall, {1.5f, 0.0f, zf}, {2.05f, 2.3f, zf + 1.15f});
        box(wall, {-2.35f, 2.3f, zf}, {2.35f, 2.85f, zf + 1.3f});
        demo::add_frustum(wall, {0.0f, 2.85f, zf + 0.62f}, 2.3f, 0.62f, 1.55f, 0.4f, 1.6f);
        box(wall, {-1.55f, 4.45f, zf}, {1.55f, kWallH, zf + 1.0f});
        box(floor, {-2.6f, 0.0f, zf}, {2.6f, 0.07f, zf + 2.0f});
        // Soot-blackened firebox: back, cheeks and the underside of the mantel.
        Mesh& soot = static_[kInstSoot];
        box(soot, {-1.5f, 0.07f, zf}, {1.5f, 2.3f, zf + 0.02f});
        box(soot, {-1.5f, 0.07f, zf}, {-1.48f, 2.3f, zf + 1.15f});
        box(soot, {1.48f, 0.07f, zf}, {1.5f, 2.3f, zf + 1.15f});
        box(soot, {-1.5f, 2.28f, zf}, {1.5f, 2.3f, zf + 1.3f});
        // Andirons and logs.
        for (const float s : {-1.0f, 1.0f}) {
            box(iron, {s * 0.75f - 0.03f, 0.07f, zf + 0.3f}, {s * 0.75f + 0.03f, 0.25f, zf + 1.0f});
            add_limb(iron, {s * 0.75f, 0.07f, zf + 0.95f}, {s * 0.75f, 0.5f, zf + 1.0f}, 0.03f, 0.025f, 6);
            append_mesh(iron, make_uv_sphere(0.045f, 6, 8), translate({s * 0.75f, 0.52f, zf + 1.0f}));
        }
        add_limb(wood_x, {-1.0f, 0.28f, zf + 0.55f}, {1.0f, 0.3f, zf + 0.65f}, 0.11f, 0.1f, 10);
        add_limb(wood_x, {-0.9f, 0.3f, zf + 0.85f}, {0.95f, 0.27f, zf + 0.8f}, 0.1f, 0.1f, 10);
        add_limb(wood_x, {-0.6f, 0.45f, zf + 0.7f}, {0.7f, 0.5f, zf + 0.75f}, 0.09f, 0.09f, 10);
        box(ember, {-1.05f, 0.07f, zf + 0.3f}, {1.05f, 0.14f, zf + 1.15f});
    }

    // Dais, throne, high table.
    box(floor, {kDaisX, 0.0f, kHallN}, {kHallX, kDaisH, kHallS});
    box(floor, {kDaisX - 0.45f, 0.0f, -11.0f}, {kDaisX, 0.22f, -5.0f});
    {
        const float x = 14.2f, y = kDaisH, z = kHallMidZ;
        box(planks, {x - 0.35f, y, z - 0.45f}, {x + 0.3f, y + 0.48f, z + 0.45f});       // seat
        box(cloth, {x - 0.33f, y + 0.48f, z - 0.4f}, {x + 0.25f, y + 0.56f, z + 0.4f}); // cushion
        box(planks, {x + 0.3f, y, z - 0.5f}, {x + 0.42f, y + 2.2f, z + 0.5f});          // back
        box(cloth, {x + 0.27f, y + 0.6f, z - 0.36f}, {x + 0.3f, y + 1.85f, z + 0.36f}); // back hanging
        for (const float s : {-1.0f, 1.0f}) {
            box(planks, {x - 0.38f, y + 0.48f, z + s * 0.47f - 0.05f},
                {x + 0.3f, y + 0.85f, z + s * 0.47f + 0.05f});
            append_mesh(gold, make_uv_sphere(0.06f, 8, 10), translate({x + 0.36f, y + 2.26f, z + s * 0.44f}));
        }
        add_tri(planks, {x + 0.3f, y + 2.2f, z - 0.5f}, {x + 0.3f, y + 2.2f, z + 0.5f},
                {x + 0.3f, y + 2.75f, z}, {-1, 0, 0});
        add_tri(planks, {x + 0.42f, y + 2.2f, z - 0.5f}, {x + 0.42f, y + 2.2f, z + 0.5f},
                {x + 0.42f, y + 2.75f, z}, {1, 0, 0});
        append_mesh(gold, make_uv_sphere(0.08f, 8, 10), translate({x + 0.36f, y + 2.8f, z}));
        // High table across the dais.
        box(planks, {11.9f, y + 0.74f, -10.6f}, {12.85f, y + 0.81f, -5.4f});
        for (const float zz : {-10.2f, -8.0f, -5.8f})
            box(wood_y, {12.3f, y, zz - 0.05f}, {12.45f, y + 0.74f, zz + 0.05f});
        for (const float zz : {-9.6f, -6.4f}) {
            add_goblet(gold, {12.3f, y + 0.81f, zz});
            add_candle(gold, wax, candles, {12.45f, y + 0.81f, zz + 0.9f}, 0.25f);
        }
        append_mesh(gold, make_cylinder(0.22f, 0.2f, 0.02f, 16, true), translate({12.4f, y + 0.81f, -8.0f}));
    }

    // Long tables and benches along the walls, candles and goblets.
    for (const float sx : {-1.0f, 1.0f}) {
        const float xa = sx < 0 ? -12.6f : 4.6f, xb = sx < 0 ? -4.6f : 10.0f;
        add_table(planks, wood_y, xa, xb, -11.55f, -10.55f, 0.0f, -10.25f, -9.9f);
        add_table(planks, wood_y, xa, xb, -5.45f, -4.45f, 0.0f, -6.1f, -5.75f);
        for (int i = 0; i < 3; ++i) {
            const float x = xa + (xb - xa) * (0.2f + 0.3f * float(i));
            add_candle(gold, wax, candles, {x, 0.81f, -11.05f}, 0.22f);
            add_candle(gold, wax, candles, {x + 0.4f, 0.81f, -4.95f}, 0.22f);
            add_goblet(gold, {x + 0.8f, 0.81f, -10.8f});
            add_goblet(gold, {x - 0.6f, 0.81f, -5.2f});
            append_mesh(iron, make_cylinder(0.14f, 0.12f, 0.015f, 14, true),
                        translate({x + 1.1f, 0.81f, -10.85f}));
        }
    }
    add_chandelier(iron, wax, candles, {-6.5f, 6.2f, kHallMidZ});
    add_chandelier(iron, wax, candles, {6.0f, 6.2f, kHallMidZ});

    // Suits of armour on plinths: flanking the hearth, the throne and the west wall.
    {
        Mesh suit, suit_leather;
        build_armor(suit, suit_leather);
        struct Place {
            Vec3 p;
            float yaw; // rotate_y: 0 faces +z
        };
        const Place places[] = {
            {{-3.5f, 0.0f, -12.35f}, 0.0f},        {{3.5f, 0.0f, -12.35f}, 0.0f},
            {{14.3f, kDaisH, -5.0f}, -0.5f * kPi}, {{14.3f, kDaisH, -11.0f}, -0.5f * kPi},
            {{-14.3f, 0.0f, -5.2f}, 0.5f * kPi},   {{-14.3f, 0.0f, -10.8f}, 0.5f * kPi},
        };
        for (const Place& pl : places) {
            box(wall, pl.p + Vec3{-0.36f, 0.0f, -0.36f}, pl.p + Vec3{0.36f, 0.18f, 0.36f});
            const Mat4 xf = translate(pl.p + Vec3{0.0f, 0.18f, 0.0f}) * rotate_y(pl.yaw);
            append_mesh(steel, suit, xf);
            append_mesh(iron, suit_leather, xf); // straps and grip: dark, like the ironwork
        }
    }
    // Weapon trophies: west wall, and on the south wall between the windows.
    add_trophy(paint, steel, gold, {-kHallX, 4.4f, kHallMidZ}, {1, 0, 0});
    add_trophy(paint, steel, gold, {-7.75f, 4.6f, kHallS}, {0, 0, -1});
    add_trophy(paint, steel, gold, {7.75f, 4.6f, kHallS}, {0, 0, -1});
    // Banners: behind the dais and on the north wall.
    add_banner(cloth, cloth_gold, wood_z, {kHallX, 0.0f, -4.3f}, {-1, 0, 0}, 1.15f, 8.8f, 3.6f);
    add_banner(cloth, cloth_gold, wood_z, {kHallX, 0.0f, -11.7f}, {-1, 0, 0}, 1.15f, 8.8f, 3.6f);
    add_banner(cloth, cloth_gold, wood_x, {-9.5f, 0.0f, kHallN}, {0, 0, 1}, 1.3f, 8.9f, 4.3f);
    add_banner(cloth, cloth_gold, wood_x, {9.5f, 0.0f, kHallN}, {0, 0, 1}, 1.3f, 8.9f, 4.3f);
    // Great door, both leaves swung open into the hall.
    for (const float s : {-1.0f, 1.0f}) {
        // Swung right round, flat against the inner face of the wall.
        const Mat4 hinge = translate({s * 1.45f, 0.0f, kHallS - 0.02f}) * rotate_y(-s * 3.05f);
        add_box(planks, {-s * 0.72f, 1.65f, -0.05f}, {0.72f, 1.65f, 0.05f}, hinge);
        for (const float y : {0.5f, 1.6f, 2.7f})
            add_box(iron, {-s * 0.72f, y, -0.112f}, {0.68f, 0.05f, 0.012f}, hinge);
    }

    // --- Courtyard --------------------------------------------------------------------------------
    box(cobble, {-kYardX, -0.4f, kHallOuterS}, {kYardX, 0.0f, kYardS});
    // Curtain walls with wall-walks behind a crenellated parapet.
    add_wall(wall, 1, kHallOuterS, kYardS, -kOuterX, -kYardX, kFoot, kCurtainH);
    add_wall(wall, 1, kHallOuterS, kYardS, kYardX, kOuterX, kFoot, kCurtainH);
    add_battlements(wall, 1, kHallOuterS, kYardS + 1.6f, -kOuterX, -kOuterX + 0.55f, kCurtainH);
    add_battlements(wall, 1, kHallOuterS, kYardS + 1.6f, kOuterX - 0.55f, kOuterX, kCurtainH);
    add_wall(wall, 0, -kOuterX, -6.0f, kYardS, kYardS + 1.6f, kFoot, kCurtainH);
    add_wall(wall, 0, 6.0f, kOuterX, kYardS, kYardS + 1.6f, kFoot, kCurtainH);
    add_battlements(wall, 0, -kOuterX, -6.0f, kYardS + 1.05f, kYardS + 1.6f, kCurtainH);
    add_battlements(wall, 0, 6.0f, kOuterX, kYardS + 1.05f, kYardS + 1.6f, kCurtainH);
    // Gatehouse with its passage, portcullis half raised, gates open.
    add_wall(wall, 0, -6.0f, 6.0f, 23.0f, 27.6f, kFoot, 12.5f, {{0.0f, 1.6f, 0.0f, 3.4f, 5.0f}});
    add_parapet(wall, -6.0f, 6.0f, 23.0f, 27.6f, 12.5f);
    box(cobble, {-1.6f, -0.4f, 23.0f}, {1.6f, 0.0f, 27.6f});
    for (int i = 0; i <= 12; ++i) {
        const float x = -1.5f + 3.0f * float(i) / 12.0f;
        box(iron, {x - 0.025f, 2.7f, 25.47f}, {x + 0.025f, 4.9f, 25.53f});
        append_mesh(iron, make_bipyramid(4, 0.035f, 0.01f, 0.14f), translate({x, 2.72f, 25.5f}));
    }
    for (int j = 0; j < 6; ++j)
        box(iron, {-1.55f, 2.85f + 0.38f * float(j), 25.44f}, {1.55f, 2.9f + 0.38f * float(j), 25.56f});
    for (const float s : {-1.0f, 1.0f}) {
        const Mat4 hinge = translate({s * 1.6f, 0.0f, 23.05f}) * rotate_y(-s * 1.35f);
        add_box(planks, {-s * 0.78f, 1.7f, -0.06f}, {0.78f, 1.7f, 0.06f}, hinge);
        for (const float y : {0.4f, 1.7f, 3.0f})
            add_box(iron, {-s * 0.78f, y, -0.072f}, {0.74f, 0.05f, 0.012f}, hinge);
    }
    // Towers: the two south corners, the keep behind the hall's west end, a north-east tower.
    add_tower(wall, -20.2f, -13.8f, 21.8f, 28.2f, 14.0f);
    add_tower(wall, 13.8f, 20.2f, 21.8f, 28.2f, 14.0f);
    add_tower(wall, -26.0f, -17.6f, -18.0f, -9.0f, 23.0f);
    add_tower(wall, 17.6f, 23.0f, -16.5f, -10.5f, 17.0f);
    // Flag pole on the keep.
    add_limb(wood_y, {-21.8f, 24.9f, -13.5f}, {-21.8f, 30.0f, -13.5f}, 0.07f, 0.05f, 8);
    box(cloth, {-21.75f, 28.5f, -13.52f}, {-19.6f, 29.85f, -13.48f});
    // Stair up to the west wall-walk.
    for (int i = 0; i < 30; ++i) {
        const float z0 = 4.0f + 0.43f * float(i);
        box(wall, {-kYardX, 0.0f, z0}, {-14.6f, 0.3f * float(i + 1), z0 + 0.43f});
    }
    // Well.
    {
        const Vec3 c{-5.0f, 0.0f, 13.0f};
        box(wall, c + Vec3{-1.0f, 0.0f, -1.0f}, c + Vec3{1.0f, 0.85f, -0.72f});
        box(wall, c + Vec3{-1.0f, 0.0f, 0.72f}, c + Vec3{1.0f, 0.85f, 1.0f});
        box(wall, c + Vec3{-1.0f, 0.0f, -0.72f}, c + Vec3{-0.72f, 0.85f, 0.72f});
        box(wall, c + Vec3{0.72f, 0.0f, -0.72f}, c + Vec3{1.0f, 0.85f, 0.72f});
        box(water, c + Vec3{-0.72f, 0.0f, -0.72f}, c + Vec3{0.72f, 0.45f, 0.72f});
        for (const float s : {-1.0f, 1.0f})
            box(wood_y, c + Vec3{s * 0.86f - 0.07f, 0.85f, -0.07f}, c + Vec3{s * 0.86f + 0.07f, 2.5f, 0.07f});
        add_limb(wood_x, c + Vec3{-0.95f, 2.25f, 0.0f}, c + Vec3{0.95f, 2.25f, 0.0f}, 0.06f, 0.06f, 10);
        for (const float sg : {1.0f, -1.0f})
            add_box(planks, {0.0f, 0.0f, 0.0f}, {1.15f, 0.03f, 0.55f},
                    translate(c + Vec3{0.0f, 2.72f, sg * 0.4f}) * rotate_x(sg * 0.65f));
        add_limb(iron, c + Vec3{0.1f, 2.2f, 0.0f}, c + Vec3{0.1f, 1.2f, 0.0f}, 0.008f, 0.008f, 4);
        add_barrel(wood_y, iron, c + Vec3{0.1f, 0.85f, -0.86f}, 0.45f);
    }
    // Brazier.
    {
        const Vec3 c{5.5f, 0.0f, 9.0f};
        for (int i = 0; i < 3; ++i) {
            const float a = kTwoPi * float(i) / 3.0f + 0.3f;
            add_limb(iron, c + Vec3{0.5f * std::cos(a), 0.0f, 0.5f * std::sin(a)},
                     c + Vec3{0.22f * std::cos(a), 0.95f, 0.22f * std::sin(a)}, 0.03f, 0.025f, 6);
        }
        append_mesh(iron, make_cylinder(0.2f, 0.5f, 0.32f, 20, true), translate(c + Vec3{0.0f, 0.9f, 0.0f}));
        append_mesh(ember, make_cylinder(0.47f, 0.4f, 0.04f, 20, true),
                    translate(c + Vec3{0.0f, 1.2f, 0.0f}));
    }
    // Barrels, crates and a spear rack.
    {
        const Vec3 bp[] = {{-13.6f, 0, 19.0f},
                           {-13.5f, 0, 20.0f},
                           {-12.7f, 0, 19.4f},
                           {-13.7f, 0, 21.0f},
                           {-12.9f, 0, 20.5f}};
        for (const Vec3& p : bp) add_barrel(wood_y, iron, p, 1.0f);
        add_barrel(wood_y, iron, {-13.15f, 0.84f, 19.75f}, 1.0f);
        Rng rng{0xc7a7e5ull};
        const Vec3 cp[] = {{13.4f, 0, 4.5f}, {13.6f, 0, 5.6f}, {12.5f, 0, 5.0f}, {13.5f, 0.9f, 5.0f}};
        for (const Vec3& p : cp)
            add_box(planks, {0.0f, 0.45f, 0.0f}, {0.45f, 0.45f, 0.45f},
                    translate(p) * rotate_y(rng.range(-0.3f, 0.3f)));
        const Vec3 r0{5.2f, 0.0f, 21.8f};
        for (const float s : {-1.0f, 1.0f})
            box(wood_y, r0 + Vec3{s * 1.1f - 0.05f, 0, -0.05f}, r0 + Vec3{s * 1.1f + 0.05f, 1.6f, 0.05f});
        box(wood_x, r0 + Vec3{-1.2f, 1.3f, -0.05f}, r0 + Vec3{1.2f, 1.38f, 0.05f});
        box(wood_x, r0 + Vec3{-1.2f, 0.2f, -0.12f}, r0 + Vec3{1.2f, 0.28f, 0.12f});
        for (int i = 0; i < 5; ++i) {
            const Vec3 b = r0 + Vec3{-0.8f + 0.4f * float(i), 0.25f, 0.0f};
            add_limb(wood_y, b, b + Vec3{0.0f, 2.3f, -0.18f}, 0.02f, 0.02f, 6);
            append_mesh(steel, make_bipyramid(4, 0.035f, 0.24f, 0.04f),
                        translate(b + Vec3{0.0f, 2.32f, -0.18f}));
        }
    }

    // --- Torches ------------------------------------------------------------------------------------
    {
        const float zn = kHallN + 0.42f, zs = kHallS - 0.42f, xe = kHallX - 0.42f;
        const Vec3 pos[kTorches] = {
            {-12.5f, kTorchY, zn},
            {-6.5f, kTorchY, zn},
            {6.5f, kTorchY, zn},
            {12.5f, kTorchY, zn},
            {-3.4f, kTorchY, zs},
            {3.4f, kTorchY, zs},
            {xe, kDaisH + kTorchY + 0.4f, -6.0f},
            {xe, kDaisH + kTorchY + 0.4f, -10.0f},
            {2.6f, kTorchY, kHallOuterS + 0.42f}, // courtyard, beside the hall door
            {-2.6f, kTorchY, 23.0f - 0.42f},      // inside the gate
            {-kYardX + 0.42f, kTorchY, 3.0f},     // foot of the stair
        };
        const Vec3 out[kTorches] = {{0, 0, 1},  {0, 0, 1},  {0, 0, 1}, {0, 0, 1},  {0, 0, -1}, {0, 0, -1},
                                    {-1, 0, 0}, {-1, 0, 0}, {0, 0, 1}, {0, 0, -1}, {1, 0, 0}};
        for (u32 i = 0; i < kTorches; ++i) {
            torch_pos_[i] = pos[i];
            add_sconce(torch_wood, torch_iron, pos[i], out[i]);
        }
    }
    torch_flame_ = make_flame(0.075f, 0.36f, 8, 12);
    fire_flame_ = make_flame(0.2f, 0.95f, 10, 14);
    brazier_flame_ = make_flame(0.26f, 0.8f, 10, 14);

    // --- Guards -----------------------------------------------------------------------------------
    {
        Mesh& tabard = guard_[kPartTabard];
        Mesh& mail = guard_[kPartMail];
        Mesh& gsteel = guard_[kPartSteel];
        Mesh& skin = guard_[kPartSkin];
        Mesh& leather = guard_[kPartLeather];
        Mesh& gwood = guard_[kPartWood];
        append_scaled(tabard, make_cylinder(0.25f, 0.205f, 0.78f, 16, true), {1.0f, 1.0f, 0.74f},
                      translate({0.0f, 0.64f, 0.0f}));
        append_scaled(mail, make_cylinder(0.17f, 0.205f, 0.55f, 14, true), {1.0f, 1.0f, 0.68f},
                      translate({0.0f, 0.9f, 0.0f}));
        append_mesh(mail, make_cylinder(0.09f, 0.07f, 0.13f, 12, false), translate({0.0f, 1.44f, 0.0f}));
        for (const float s : {-1.0f, 1.0f})
            append_scaled(mail, make_uv_sphere(1.0f, 8, 12), {0.09f, 0.075f, 0.09f},
                          translate({0.2f * s, 1.4f, 0.0f}));
        // Right arm raises the torch, the left holds the spear.
        add_limb(mail, {0.22f, 1.4f, 0.0f}, {0.28f, 1.17f, 0.12f}, 0.055f, 0.05f, 10);
        add_limb(mail, {0.28f, 1.17f, 0.12f}, {0.25f, 1.27f, 0.37f}, 0.048f, 0.042f, 10);
        add_limb(mail, {-0.22f, 1.4f, 0.0f}, {-0.28f, 1.15f, 0.05f}, 0.055f, 0.05f, 10);
        add_limb(mail, {-0.28f, 1.15f, 0.05f}, {-0.22f, 1.06f, 0.26f}, 0.048f, 0.042f, 10);
        append_mesh(skin, make_uv_sphere(0.046f, 6, 10), translate({0.25f, 1.28f, 0.4f}));
        append_mesh(skin, make_uv_sphere(0.046f, 6, 10), translate({-0.22f, 1.06f, 0.29f}));
        append_scaled(skin, make_uv_sphere(1.0f, 10, 14), {0.09f, 0.11f, 0.1f},
                      translate({0.0f, 1.6f, 0.02f}));
        append_scaled(gsteel, make_uv_sphere(1.0f, 8, 16), {0.115f, 0.105f, 0.12f},
                      translate({0.0f, 1.665f, 0.0f}));
        append_mesh(gsteel, make_cylinder(0.215f, 0.12f, 0.06f, 18, true), translate({0.0f, 1.62f, 0.0f}));
        box(leather, {-0.222f, 0.88f, -0.162f}, {0.222f, 0.95f, 0.162f});
        // Spear and torch.
        add_limb(gwood, {-0.22f, 0.02f, 0.29f}, {-0.22f, 2.35f, 0.29f}, 0.02f, 0.02f, 8);
        append_mesh(gsteel, make_bipyramid(4, 0.035f, 0.24f, 0.04f), translate({-0.22f, 2.37f, 0.29f}));
        add_limb(gwood, {0.25f, 1.05f, 0.4f}, {0.25f, 1.6f, 0.43f}, 0.026f, 0.034f, 8);
        append_mesh(leather, make_cylinder(0.045f, 0.055f, 0.11f, 10, true),
                    translate({0.25f, 1.58f, 0.43f}));
        for (const u32 part : {u32(kPartLegL), u32(kPartLegR)}) {
            Mesh& leg = guard_[part];
            add_limb(leg, {0, 0, 0}, {0, -0.44f, 0}, 0.075f, 0.06f, 10);
            add_limb(leg, {0, -0.44f, 0}, {0, -0.82f, 0}, 0.056f, 0.045f, 10);
            box(leg, {-0.055f, -0.9f, -0.07f}, {0.055f, -0.8f, 0.17f});
        }
        guard_[kPartFlame] = make_flame(0.075f, 0.36f, 8, 12);
    }
    {
        const Vec3 hall[] = {{-10.0f, 0, -7.0f}, {-2.0f, 0, -6.9f},  {6.0f, 0, -7.0f},   {9.0f, 0, -7.4f},
                             {9.4f, 0, -8.0f},   {9.0f, 0, -8.6f},   {6.0f, 0, -9.0f},   {-2.0f, 0, -9.1f},
                             {-10.0f, 0, -9.0f}, {-11.0f, 0, -8.6f}, {-11.4f, 0, -8.0f}, {-11.0f, 0, -7.4f}};
        const Vec3 yard[] = {{-6.0f, 0, 4.5f}, {6.0f, 0, 4.5f},   {9.0f, 0, 7.5f},   {9.0f, 0, 15.0f},
                             {6.0f, 0, 18.0f}, {-6.0f, 0, 18.0f}, {-9.0f, 0, 15.0f}, {-9.0f, 0, 7.5f}};
        const float wx = kYardX + 0.42f;
        const Vec3 walk[] = {{wx, kCurtainH, 2.0f},          {wx, kCurtainH, 19.0f},
                             {wx + 0.15f, kCurtainH, 19.5f}, {wx + 0.3f, kCurtainH, 19.0f},
                             {wx + 0.3f, kCurtainH, 2.0f},   {wx + 0.15f, kCurtainH, 1.5f}};
        patrol_[0].build(hall, 32);
        patrol_[1].build(yard, 32);
        patrol_[2].build(walk, 32);
    }
    {
        Vec3 pos[kCamKeyCount], tgt[kCamKeyCount];
        for (u32 k = 0; k < kCamKeyCount; ++k) {
            pos[k] = kCamKeys[k].pos;
            tgt[k] = kCamKeys[k].target;
        }
        cam_path_.build(pos, 64);
        cam_target_.build(tgt, 64);
        // Unhurried indoors, faster over the courtyard and fastest up on the walls; the speed is a
        // smooth function of position, so the camera never jerks. Scaled to kLoopSeconds.
        auto speed = [](Vec3 p) {
            return (0.7f + 1.1f * smoothstep(-4.5f, 0.5f, p.z)) *
                   (1.0f + 0.6f * smoothstep(4.0f, 12.0f, p.y));
        };
        cam_time_.assign(cam_path_.p.size(), 0.0f);
        for (usize k = 1; k < cam_path_.p.size(); ++k)
            cam_time_[k] = cam_time_[k - 1] + (cam_path_.s[k] - cam_path_.s[k - 1]) /
                                                  speed((cam_path_.p[k] + cam_path_.p[k - 1]) * 0.5f);
        const float to_loop = kLoopSeconds / cam_time_.back();
        for (float& tk : cam_time_) tk *= to_loop;
    }

    // A one-triangle stand-in that casts nothing (degenerate), for meshes that should not shadow.
    no_shadow_.resize_vertices(3);
    no_shadow_.indices.resize(3);
    for (u32 i = 0; i < 3; ++i) {
        no_shadow_.px[i] = no_shadow_.py[i] = no_shadow_.pz[i] = 0.0f;
        no_shadow_.nx[i] = no_shadow_.nz[i] = 0.0f;
        no_shadow_.ny[i] = 1.0f;
        no_shadow_.indices[i] = i;
    }

    // --- Materials ----------------------------------------------------------------------------
    using SM = ShadingModel;
    materials_[kMatWall] = {SM::kMasonry, {0.44f, 0.41f, 0.36f},     0.16f, {0.40f, 0.38f, 0.34f},
                            0.013f,       {0.42f, 0.85f, 0.0f, 0.6f}};
    materials_[kMatFloor] = {SM::kMasonry, {0.40f, 0.37f, 0.33f},    0.5f, {0.22f, 0.2f, 0.18f},
                             0.01f,        {0.4f, 0.8f, 0.95f, 0.0f}};
    materials_[kMatCobble] = {SM::kMasonry, {0.40f, 0.38f, 0.35f},    0.35f, {0.14f, 0.13f, 0.11f},
                              0.03f,        {0.25f, 0.3f, 0.3f, 0.0f}};
    materials_[kMatSoot] = {SM::kMasonry, {0.07f, 0.06f, 0.055f},  0.1f, {0.04f, 0.035f, 0.03f},
                            0.012f,       {0.3f, 0.5f, 0.0f, 0.0f}};
    materials_[kMatRoof] = {SM::kMasonry, {0.17f, 0.18f, 0.2f},      0.35f, {0.06f, 0.06f, 0.07f},
                            0.012f,       {0.25f, 0.4f, 0.42f, 0.0f}};
    materials_[kMatTerrain] = {SM::kTerrain, {0.45f, 0.5f, 0.62f},        0.1f, {},
                               0.0f,         {-100.0f, 60.0f, 0.0f, 0.0f}};
    materials_[kMatFoliage] = {SM::kFoliage, {0.05f, 0.09f, 0.05f}, 0.03f, {}, 0.0f, {}};
    materials_[kMatBark] = {SM::kMatte, {0.15f, 0.11f, 0.08f}, 0.02f, {}, 0.0f, {}};
    materials_[kMatWoodX] = {SM::kWood, {0.34f, 0.21f, 0.11f}, 0.1f, {}, 0.0f, {0.0f, 9.0f, 0.0f, 0.0f}};
    materials_[kMatWoodY] = {SM::kWood, {0.34f, 0.21f, 0.11f}, 0.1f, {}, 0.0f, {1.0f, 9.0f, 0.0f, 0.0f}};
    materials_[kMatWoodZ] = {SM::kWood, {0.34f, 0.21f, 0.11f}, 0.1f, {}, 0.0f, {2.0f, 9.0f, 0.0f, 0.0f}};
    materials_[kMatPlanks] = {SM::kWood, {0.42f, 0.27f, 0.15f}, 0.3f, {}, 0.0f, {0.0f, 10.0f, 0.2f, 0.0f}};
    materials_[kMatIron] = {SM::kMetal, {0.06f, 0.06f, 0.065f}, 0.8f, {0.25f, 0.2f, 0.18f}, 0.15f, {}};
    materials_[kMatSteel] = {SM::kPolished, {0.58f, 0.6f, 0.63f}, 5.0f, {0.9f, 0.55f, 0.3f}, 0.6f, {}};
    materials_[kMatGold] = {SM::kPolished, {1.0f, 0.7f, 0.28f}, 5.0f, {0.9f, 0.55f, 0.3f}, 0.6f, {}};
    materials_[kMatCloth] = {SM::kMatte, {0.42f, 0.035f, 0.04f}, 0.03f, {}, 0.0f, {}};
    materials_[kMatClothGold] = {SM::kMatte, {0.75f, 0.52f, 0.14f}, 0.3f, {}, 0.0f, {}};
    materials_[kMatPaint] = {SM::kMatte, {0.05f, 0.1f, 0.32f}, 0.25f, {}, 0.0f, {}};
    materials_[kMatWax] = {SM::kMatte, {0.85f, 0.78f, 0.6f}, 0.1f, {}, 0.0f, {}};
    materials_[kMatEmber] = {SM::kFlame, {1.0f, 0.36f, 0.05f},    0.0f, {0.3f, 0.025f, 0.0f},
                             0.0f,       {1.1f, 0.0f, 0.0f, 0.0f}};
    materials_[kMatWater] = {SM::kWater, {0.01f, 0.02f, 0.03f}, 1.5f, {}, 0.0f, {0.05f, 0.0f, 0.0f, 0.0f}};
    materials_[kMatFlame] = {SM::kFlame, {1.0f, 0.62f, 0.2f},     0.0f, {0.8f, 0.12f, 0.01f},
                             0.0f,       {2.0f, 0.5f, 0.0f, 0.0f}};
    materials_[kMatCandle] = {SM::kFlame, {1.0f, 0.8f, 0.4f},      0.0f, {1.0f, 0.35f, 0.05f},
                              0.0f,       {3.0f, 2.0f, 0.0f, 0.0f}};
    materials_[kMatTabard] = {SM::kMatte, {0.42f, 0.04f, 0.04f}, 0.04f, {}, 0.0f, {}};
    materials_[kMatMail] = {SM::kMetal, {0.22f, 0.22f, 0.24f}, 1.2f, {0.3f, 0.28f, 0.26f}, 0.3f, {}};
    materials_[kMatSkin] = {SM::kMatte, {0.55f, 0.36f, 0.26f}, 0.08f, {}, 0.0f, {}};
    materials_[kMatLeather] = {SM::kMatte, {0.12f, 0.075f, 0.045f}, 0.15f, {}, 0.0f, {}};
    // Leaded stained glass: jewel-toned quarries, hazy enough to glow where moon or torches light
    // it from either side; reflects the night sky.
    materials_[kMatGlass] = {SM::kGlass, {0.86f, 0.9f, 0.84f}, 3.0f, {}, 0.0f, {0.05f, 0.3f, 0.4f, 0.85f}};
    materials_[kMatGlass].blend = Blend::kAlpha;
    materials_[kMatGlass].two_sided = true; // seen from the hall and from the courtyard
    // Flames add their light to what is behind them, with soft edges.
    for (const u32 i : {u32(kMatFlame), u32(kMatCandle)}) materials_[i].blend = Blend::kAdditive;

    // --- Instances ----------------------------------------------------------------------------
    const u32 static_mat[kInstFlame0] = {
        kMatWall,  kMatFloor,     kMatCobble, kMatRoof,   kMatTerrain, kMatFoliage, kMatBark,
        kMatWoodX, kMatWoodY,     kMatWoodZ,  kMatPlanks, kMatIron,    kMatSteel,   kMatGold,
        kMatCloth, kMatClothGold, kMatPaint,  kMatWax,    kMatEmber,   kMatWater,   kMatWoodY,
        kMatIron,  kMatCandle,    kMatSoot,   kMatGlass,
    };
    for (u32 i = 0; i < kInstFlame0; ++i) instances_[i] = {&static_[i], Mat4::identity(), static_mat[i]};
    instances_[kInstTerrain].shadow_mesh = &terrain_shadow_;
    for (const u32 i : {u32(kInstTorchWood), u32(kInstTorchIron), u32(kInstCandles), u32(kInstEmber)})
        instances_[i].shadow_mesh = &no_shadow_;
    for (u32 i = 0; i < kTorches; ++i)
        instances_[kInstFlame0 + i] = {&torch_flame_, Mat4::identity(), kMatFlame, &no_shadow_};
    for (u32 i = 0; i < kFireFlames; ++i)
        instances_[kInstFire0 + i] = {i < 5 ? &fire_flame_ : &brazier_flame_, Mat4::identity(), kMatFlame,
                                      &no_shadow_};
    const u32 part_mat[kParts] = {kMatTabard, kMatMail,    kMatSteel,   kMatSkin, kMatLeather,
                                  kMatWoodY,  kMatLeather, kMatLeather, kMatFlame};
    for (u32 g = 0; g < kGuards; ++g)
        for (u32 p = 0; p < kParts; ++p)
            instances_[kInstGuard0 + g * kParts + p] = {&guard_[p], Mat4::identity(), part_mat[p],
                                                        p == kPartFlame ? &no_shadow_ : nullptr};

    // --- Lighting: moonlit night, torches -------------------------------------------------------
    lighting_.key_dir = kMoonDir;
    lighting_.key_color = {0.17f, 0.22f, 0.36f};
    lighting_.fill_dir = {0.3f, 0.5f, -0.6f};
    lighting_.fill_color = {0.006f, 0.008f, 0.014f};
    lighting_.sky_zenith = {0.005f, 0.009f, 0.024f};
    lighting_.sky_horizon = {0.018f, 0.026f, 0.048f};
    lighting_.ground_ambient = {0.008f, 0.007f, 0.006f};
    lighting_.ambient_scale = 2.2f; // night-sky fill, so moon shadows are not pitch black
    lighting_.stars = 1.0f;
    lighting_.moon_brightness = 16.0f;
    lighting_.fog_density = 0.006f;
    lighting_.fog_height_falloff = 0.06f;
    lighting_.fog_base_height = 0.0f;
    lighting_.fog_sun_scatter = 0.8f;
    lighting_.point_scatter = 0.01f;
    lighting_.point_scatter_reach = 0.45f;
    lighting_.exposure = 1.3f;
    lighting_.materials = materials_;
    lighting_.shadow.cascades = 4;
    lighting_.shadow.resolution = 1024;
    lighting_.shadow.splits[0] = 9.0f;
    lighting_.shadow.splits[1] = 24.0f;
    lighting_.shadow.splits[2] = 60.0f;
    lighting_.shadow.splits[3] = 220.0f;
    lighting_.shadow.caster_reach = 80.0f;
    lighting_.shadow.point_resolution = 256;
    lighting_.ao.radius = 0.0f;
    lighting_.point_count = kMaxPointLights;

    camera_.fovy_radians = 60.0f * kPi / 180.0f;
    camera_.near_z = 0.05f;
    update(0.0);
}

void CastleScene::update(double t) {
    const float tf = static_cast<float>(t);
    lighting_.time = tf;
    u32 light = 0;

    // Wall torches.
    for (u32 i = 0; i < kTorches; ++i) {
        const Vec3 f = torch_pos_[i];
        instances_[kInstFlame0 + i].model = flame_xf(f, tf, i, 1.0f);
        lighting_.points[light++] = {f + Vec3{0, 0.14f, 0} + jitter(tf, i),
                                     kTorchColor * (5.0f * flicker(tf, i)), 9.0f, true, kInstFlame0 + i};
    }
    // Hearth and brazier.
    {
        const Vec3 hearth{0.0f, 0.33f, kHallN + 0.72f};
        const Vec3 off[5] = {{-0.6f, 0.0f, 0.05f},
                             {-0.25f, 0.05f, -0.1f},
                             {0.1f, 0.05f, 0.08f},
                             {0.42f, 0.03f, -0.05f},
                             {0.7f, 0.0f, 0.1f}};
        const float size[5] = {0.6f, 0.85f, 1.0f, 0.8f, 0.55f};
        for (u32 i = 0; i < 5; ++i)
            instances_[kInstFire0 + i].model = flame_xf(hearth + off[i], tf * 0.8f, 20 + i, size[i]);
        lighting_.points[light++] = {hearth + Vec3{0.0f, 1.05f, 0.95f} + jitter(tf, 20) * 2.0f,
                                     Vec3{1.0f, 0.46f, 0.16f} * (4.0f * flicker(tf * 0.8f, 20)), 13.0f, true,
                                     kInstFire0 + 2};
        const Vec3 brazier{5.5f, 1.22f, 9.0f};
        instances_[kInstFire0 + 5].model = flame_xf(brazier + Vec3{-0.1f, 0, 0.05f}, tf, 30, 1.0f);
        instances_[kInstFire0 + 6].model = flame_xf(brazier + Vec3{0.15f, 0, -0.1f}, tf, 31, 0.7f);
        lighting_.points[light++] = {brazier + Vec3{0.0f, 0.55f, 0.0f} + jitter(tf, 30) * 2.0f,
                                     Vec3{1.0f, 0.48f, 0.17f} * (9.0f * flicker(tf, 30)), 11.0f, true,
                                     kInstFire0 + 5};
    }
    // Guards walking their rounds, each with a torch held high.
    // Negative speed walks the loop backwards. The hall guard's timing keeps it in view of the
    // opening shot and at least 3.5 m from the camera.
    const float speed[kGuards] = {-0.85f, 1.1f, 0.9f};
    const float start[kGuards] = {18.0f, 3.0f, 9.0f};
    for (u32 g = 0; g < kGuards; ++g) {
        const float dist = start[g] + speed[g] * tf;
        Vec3 dir;
        const Vec3 p = patrol_[g].at(dist, &dir);
        if (speed[g] < 0.0f) dir = -dir;
        const float yaw = std::atan2(dir.x, dir.z);
        const float phase = kTwoPi * dist / 1.35f; // one stride cycle per 1.35 m
        const float bob = 0.025f * (1.0f - std::cos(2.0f * phase));
        const Mat4 body =
            translate(p + Vec3{0.0f, bob, 0.0f}) * rotate_y(yaw) * rotate_z(0.02f * std::sin(phase));
        const u32 base = kInstGuard0 + g * kParts;
        for (u32 part = 0; part < kParts; ++part) instances_[base + part].model = body;
        const float swing = 0.42f * std::sin(phase);
        instances_[base + kPartLegL].model = body * translate({-0.1f, 0.9f, 0.0f}) * rotate_x(swing);
        instances_[base + kPartLegR].model = body * translate({0.1f, 0.9f, 0.0f}) * rotate_x(-swing);
        const Vec3 flame = transform_point(body, {0.25f, 1.69f, 0.43f});
        instances_[base + kPartFlame].model = flame_xf(flame, tf, 40 + g, 1.0f);
        lighting_.points[light++] = {flame + Vec3{0, 0.14f, 0} + jitter(tf, 40 + g),
                                     kTorchColor * (4.5f * flicker(tf, 40 + g)), 8.0f, true,
                                     base + kPartFlame};
    }
    lighting_.point_count = light;

    // Camera: along the key path at the speed tabled in cam_time_; the target follows the same
    // path parameter on its own curve (both have the same number of samples per key).
    const float tl = tf - kLoopSeconds * std::floor(tf / kLoopSeconds);
    const usize i =
        std::clamp<usize>(usize(std::upper_bound(cam_time_.begin(), cam_time_.end(), tl) - cam_time_.begin()),
                          1, cam_time_.size() - 1);
    const float span = cam_time_[i] - cam_time_[i - 1];
    const float f = span > 0.0f ? clamp01((tl - cam_time_[i - 1]) / span) : 0.0f;
    camera_.position = lerp(cam_path_.p[i - 1], cam_path_.p[i], f);
    camera_.target = lerp(cam_target_.p[i - 1], cam_target_.p[i], f);
}

} // namespace tw
