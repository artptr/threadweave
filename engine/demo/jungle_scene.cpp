#include "demo/jungle_scene.hpp"

#include "demo/procedural.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>

namespace tw {

namespace {

using demo::fbm;
using demo::Rng;
using demo::smoothstep;
using demo::value_noise;

constexpr float kGround = 4.0f; // valley floor and city level
constexpr float kWaterY = 0.0f; // river and cenote surface
constexpr float kWorldHalf = 260.0f;
constexpr float kCanopyR = 100.0f; // beyond this radius the forest roof is modelled into the terrain
constexpr float kPlazaTop = kGround + 0.25f;
constexpr float kCenoteX = -38.0f, kCenoteZ = 50.0f, kCenoteR = 8.0f;
constexpr float kTwoPi = 2.0f * kPi;

// Main pyramid: nine tiers around the origin, stairs facing +z.
constexpr u32 kMainTiers = 9;
constexpr float kMainTierH = 2.1f;
constexpr float kMainHalf = 13.5f;
constexpr float kMainShrink = 1.05f;
constexpr float kTalud = 0.35f; // inward slope of each tier wall
constexpr float kMainTop = kGround + float(kMainTiers) * kMainTierH;

// ---------------------------------------------------------------------------------------------
// Terrain: a flat city terrace in a forested valley, a river gorge to the east, a cenote to the
// west, and limestone karst towers rising out of the forest roof all around.

float river_x(float z) {
    return 64.0f + 11.0f * std::sin(0.027f * z + 0.6f) + 5.0f * std::sin(0.067f * z + 2.0f);
}

struct Tower {
    float x, z, r, h;
};
constexpr u32 kTowers = 30;

const std::array<Tower, kTowers>& towers() {
    static const std::array<Tower, kTowers> list = [] {
        std::array<Tower, kTowers> out{};
        Rng rng{0x6a5e7011ull};
        u32 n = 0;
        for (u32 attempt = 0; attempt < 5000 && n < kTowers; ++attempt) {
            const float a = rng.range(0.0f, kTwoPi), d = rng.range(112.0f, 235.0f);
            const float x = d * std::sin(a), z = d * std::cos(a);
            const float r = rng.range(9.0f, 19.0f);
            const float h = rng.range(24.0f, 52.0f) * (0.7f + 0.3f * smoothstep(112.0f, 200.0f, d));
            if (std::fabs(x - river_x(z)) < r + 14.0f) continue;
            bool overlap = false;
            for (u32 i = 0; i < n; ++i) {
                const float dx = x - out[i].x, dz = z - out[i].z;
                overlap |= dx * dx + dz * dz < (r + out[i].r) * (r + out[i].r) * 0.7f;
            }
            if (!overlap) out[n++] = {x, z, r, h};
        }
        return out; // unused slots keep r = 0
    }();
    return list;
}

// Ground without the forest roof and towers: where trees stand.
float base_height(float x, float z) {
    const float r = std::sqrt(x * x + z * z);
    float h = kGround + 1.5f * fbm(x * 0.025f, z * 0.025f, 4, 3u);
    h += smoothstep(60.0f, 220.0f, r) * 10.0f * (0.6f + 0.4f * fbm(x * 0.01f, z * 0.01f, 3, 9u));
    const float dx = std::max(std::fabs(x) - 48.0f, 0.0f), dz = std::max(std::fabs(z - 24.0f) - 58.0f, 0.0f);
    const float flat = 1.0f - smoothstep(0.0f, 12.0f, std::sqrt(dx * dx + dz * dz));
    return h + (kGround - h) * flat;
}

float towers_height(float x, float z) {
    float best = 0.0f;
    for (const Tower& t : towers()) {
        if (t.r <= 0.0f) continue;
        const float dx = x - t.x, dz = z - t.z, d2 = dx * dx + dz * dz;
        const float reach = t.r * 1.35f;
        if (d2 >= reach * reach) continue;
        const float wobble =
            0.28f * fbm(x * 0.07f, z * 0.07f, 3, 51u) + 0.1f * fbm(x * 0.3f, z * 0.3f, 2, 53u);
        const float s = std::sqrt(d2) / (t.r * (1.0f + wobble));
        const float body = smoothstep(1.0f, 0.62f, s) * (1.0f - 0.45f * s * s);
        best = std::max(best, t.h * body * (0.9f + 0.1f * fbm(x * 0.2f, z * 0.2f, 2, 57u)));
    }
    return best;
}

float terrain_height(float x, float z) {
    const float r = std::sqrt(x * x + z * z);
    const float base = base_height(x, z);
    const float dr = std::fabs(x - river_x(z)) + 1.5f * fbm(x * 0.1f, z * 0.1f, 2, 61u);
    const float lift = smoothstep(kCanopyR, kCanopyR + 14.0f, r) * smoothstep(9.0f, 24.0f, dr) *
                       (10.5f + 4.0f * fbm(x * 0.16f, z * 0.16f, 2, 31u));
    float h = std::max(base + lift, base + towers_height(x, z));
    h += (-2.5f - h) * (1.0f - smoothstep(5.5f, 12.0f, dr));
    const float dcx = x - kCenoteX, dcz = z - kCenoteZ;
    const float dc = std::sqrt(dcx * dcx + dcz * dcz);
    h += (-4.5f - h) * (1.0f - smoothstep(kCenoteR - 0.6f, kCenoteR + 0.8f, dc));
    return h;
}

float terrain_normal_y(float x, float z) {
    const float e = 0.5f;
    const float dx = (terrain_height(x + e, z) - terrain_height(x - e, z)) / (2.0f * e);
    const float dz = (terrain_height(x, z + e) - terrain_height(x, z - e)) / (2.0f * e);
    return 1.0f / std::sqrt(dx * dx + 1.0f + dz * dz);
}

// ---------------------------------------------------------------------------------------------
// Mesh helpers (construction time only).

// Flat quad a-b-c-d; the winding is flipped if needed so the face points along `out`.
void add_quad(Mesh& m, Vec3 a, Vec3 b, Vec3 c, Vec3 d, Vec3 out) {
    Vec3 n = normalize(cross(b - a, c - a));
    if (dot(n, out) < 0.0f) {
        std::swap(b, d);
        n = -n;
    }
    const u32 i = m.vertex_count();
    m.resize_vertices(i + 4);
    const Vec3 p[4] = {a, b, c, d};
    for (u32 k = 0; k < 4; ++k) {
        m.px[i + k] = p[k].x;
        m.py[i + k] = p[k].y;
        m.pz[i + k] = p[k].z;
        m.nx[i + k] = n.x;
        m.ny[i + k] = n.y;
        m.nz[i + k] = n.z;
    }
    const usize f = m.indices.size();
    m.indices.resize(f + 6);
    const u32 idx[6] = {i, i + 1, i + 2, i, i + 2, i + 3};
    for (u32 k = 0; k < 6; ++k) m.indices[f + k] = idx[k];
}

// Triangle visible from both sides (leaves): two copies with opposite windings and normals.
void add_two_sided(Mesh& m, Vec3 a, Vec3 b, Vec3 c) {
    const Vec3 n = normalize(cross(b - a, c - a));
    const u32 i = m.vertex_count();
    m.resize_vertices(i + 6);
    const Vec3 p[6] = {a, b, c, a, c, b};
    for (u32 k = 0; k < 6; ++k) {
        const Vec3 nk = k < 3 ? n : -n;
        m.px[i + k] = p[k].x;
        m.py[i + k] = p[k].y;
        m.pz[i + k] = p[k].z;
        m.nx[i + k] = nk.x;
        m.ny[i + k] = nk.y;
        m.nz[i + k] = nk.z;
    }
    const usize f = m.indices.size();
    m.indices.resize(f + 6);
    for (u32 k = 0; k < 6; ++k) m.indices[f + k] = i + k;
}

// Box frustum: bottom half extents (bx, bz) at base.y, top (tx, tz) at base.y + h. No bottom face.
void add_frustum(Mesh& m, Vec3 base, float bx, float bz, float tx, float tz, float h) {
    const float y1 = base.y + h;
    const Vec3 b0{base.x - bx, base.y, base.z - bz}, b1{base.x + bx, base.y, base.z - bz};
    const Vec3 b2{base.x + bx, base.y, base.z + bz}, b3{base.x - bx, base.y, base.z + bz};
    const Vec3 t0{base.x - tx, y1, base.z - tz}, t1{base.x + tx, y1, base.z - tz};
    const Vec3 t2{base.x + tx, y1, base.z + tz}, t3{base.x - tx, y1, base.z + tz};
    add_quad(m, b3, b2, t2, t3, {0, 0, 1});
    add_quad(m, b2, b1, t1, t2, {1, 0, 0});
    add_quad(m, b1, b0, t0, t1, {0, 0, -1});
    add_quad(m, b0, b3, t3, t0, {-1, 0, 0});
    add_quad(m, t3, t2, t1, t0, {0, 1, 0});
}

void add_box(Mesh& m, Vec3 centre, Vec3 half, const Mat4& xf = Mat4::identity()) {
    append_mesh(m, make_box(half), xf * translate(centre));
}

// Appends src scaled per axis by s, then transformed by xf (rigid + uniform scale).
void append_scaled(Mesh& dst, const Mesh& src, Vec3 s, const Mat4& xf) {
    const u32 base = dst.vertex_count();
    dst.resize_vertices(base + src.vertex_count());
    for (u32 i = 0; i < src.vertex_count(); ++i) {
        const Vec3 p = transform_point(xf, {src.px[i] * s.x, src.py[i] * s.y, src.pz[i] * s.z});
        const Vec3 n = normalize(transform_dir(xf, {src.nx[i] / s.x, src.ny[i] / s.y, src.nz[i] / s.z}));
        dst.px[base + i] = p.x;
        dst.py[base + i] = p.y;
        dst.pz[base + i] = p.z;
        dst.nx[base + i] = n.x;
        dst.ny[base + i] = n.y;
        dst.nz[base + i] = n.z;
    }
    const usize first = dst.indices.size();
    dst.indices.resize(first + src.indices.size());
    for (usize i = 0; i < src.indices.size(); ++i) dst.indices[first + i] = src.indices[i] + base;
}

// Rotation taking +y to dir (unit).
Mat4 align_y(Vec3 dir) {
    const Vec3 ref = std::fabs(dir.z) < 0.9f ? Vec3{0, 0, 1} : Vec3{1, 0, 0};
    const Vec3 x = normalize(cross(dir, ref));
    const Vec3 z = cross(x, dir);
    Mat4 r = Mat4::identity();
    r(0, 0) = x.x;
    r(1, 0) = x.y;
    r(2, 0) = x.z;
    r(0, 1) = dir.x;
    r(1, 1) = dir.y;
    r(2, 1) = dir.z;
    r(0, 2) = z.x;
    r(1, 2) = z.y;
    r(2, 2) = z.z;
    return r;
}

// Lumpy closed blob around the origin (radius ~1, flattened underside): a crown of leaves.
// The same seed at lower resolution gives an inscribed shadow proxy.
float blob_radius(Vec3 d, u32 seed) {
    return 1.0f + 0.17f * value_noise(d.x * 1.9f + d.y * 0.7f + 3.0f, d.z * 1.9f - d.y * 1.1f, seed) +
           0.08f * value_noise(d.x * 4.1f - d.y * 1.3f, d.z * 4.1f + d.y * 2.3f + 5.0f, seed + 7u);
}

Mesh make_blob(u32 rings, u32 segs, u32 seed, float shrink) {
    Mesh m;
    const u32 nv = 2 + (rings - 1) * segs;
    m.resize_vertices(nv);
    auto put = [&](u32 i, Vec3 d) {
        Vec3 p = d * (blob_radius(d, seed) * shrink);
        if (p.y < -0.35f) p.y = -0.35f + (p.y + 0.35f) * 0.45f;
        m.px[i] = p.x;
        m.py[i] = p.y;
        m.pz[i] = p.z;
        m.nx[i] = m.ny[i] = m.nz[i] = 0.0f;
    };
    put(0, {0, 1, 0});
    for (u32 i = 1; i < rings; ++i) {
        const float phi = kPi * float(i) / float(rings);
        for (u32 j = 0; j < segs; ++j) {
            const float th = kTwoPi * (float(j) + 0.5f * float(i & 1u)) / float(segs);
            put(1 + (i - 1) * segs + j,
                {std::sin(phi) * std::cos(th), std::cos(phi), std::sin(phi) * std::sin(th)});
        }
    }
    put(nv - 1, {0, -1, 0});
    auto pos = [&](u32 i) { return Vec3{m.px[i], m.py[i], m.pz[i]}; };
    auto tri = [&](u32 a, u32 b, u32 c) {
        const Vec3 pa = pos(a), pb = pos(b), pc = pos(c);
        Vec3 n = cross(pb - pa, pc - pa);
        if (dot(n, pa + pb + pc) < 0.0f) {
            std::swap(b, c);
            n = -n;
        }
        const usize f = m.indices.size();
        m.indices.resize(f + 3);
        m.indices[f] = a;
        m.indices[f + 1] = b;
        m.indices[f + 2] = c;
        for (u32 v : {a, b, c}) {
            m.nx[v] += n.x;
            m.ny[v] += n.y;
            m.nz[v] += n.z;
        }
    };
    auto ring = [&](u32 i, u32 j) { return 1 + (i - 1) * segs + j % segs; };
    for (u32 j = 0; j < segs; ++j) {
        tri(0, ring(1, j), ring(1, j + 1));
        tri(nv - 1, ring(rings - 1, j), ring(rings - 1, j + 1));
    }
    for (u32 i = 1; i + 1 < rings; ++i)
        for (u32 j = 0; j < segs; ++j) {
            // Odd rings are rotated half a step: split each quad along its shorter diagonal.
            if (i & 1u) {
                tri(ring(i, j), ring(i, j + 1), ring(i + 1, j + 1));
                tri(ring(i, j), ring(i + 1, j + 1), ring(i + 1, j));
            } else {
                tri(ring(i, j), ring(i, j + 1), ring(i + 1, j));
                tri(ring(i, j + 1), ring(i + 1, j + 1), ring(i + 1, j));
            }
        }
    for (u32 i = 0; i < nv; ++i) {
        const Vec3 n = normalize(Vec3{m.nx[i], m.ny[i], m.nz[i]});
        m.nx[i] = n.x;
        m.ny[i] = n.y;
        m.nz[i] = n.z;
    }
    return m;
}

// Arched palm/fern frond along +x from the origin: the rachis rises and droops, the leaflets fold
// down into a V. Two-sided.
Mesh make_frond(float len, float width, float droop, u32 segs) {
    Mesh m;
    Vec3 pc{}, pl{}, pr{};
    for (u32 k = 0; k <= segs; ++k) {
        const float s = float(k) / float(segs);
        const float w = width * std::sin(kPi * std::min(1.0f, s * 1.08f)) * (1.0f - 0.25f * s);
        const Vec3 c{len * s, len * (0.38f * s - droop * s * s), 0.0f};
        const Vec3 l = c + Vec3{0.08f * w, -0.4f * w, -w}, r = c + Vec3{0.08f * w, -0.4f * w, w};
        if (k > 0) {
            add_two_sided(m, pc, c, l);
            add_two_sided(m, pc, l, pl);
            add_two_sided(m, pc, pr, r);
            add_two_sided(m, pc, r, c);
        }
        pc = c;
        pl = l;
        pr = r;
    }
    return m;
}

// ---------------------------------------------------------------------------------------------
// Vegetation.

constexpr u32 kBlobVariants = 4;

struct Kit {
    Mesh blob_hi[kBlobVariants], blob_lo[kBlobVariants], blob_far[kBlobVariants];
    Mesh blob_shadow[kBlobVariants], blob_shadow_small[kBlobVariants]; // proxies: hi / lo and far
    Mesh trunk;                                                        // unit frustum, scaled per tree
    Mesh frond[3];                                                     // palm fronds
    Mesh fern;
};

struct Forest {
    std::array<Mesh, JungleScene::kLeafKinds>& leaves;
    std::array<Mesh, JungleScene::kLeafKinds>& shadow;
    Mesh& bark;
    const Kit& kit;
    Rng rng;
};

// Detail of one leaf mass: large near masses, small near masses, anything far from the city.
enum class Lod { kBig, kSmall, kFar };

void add_blob(Forest& f, u32 kind, Vec3 c, Vec3 s, Lod lod) {
    const u32 v = u32(f.rng.next() * float(kBlobVariants)) % kBlobVariants;
    const Mat4 xf = translate(c) * rotate_y(f.rng.range(0.0f, kTwoPi));
    const Kit& k = f.kit;
    append_scaled(f.leaves[kind],
                  lod == Lod::kBig ? k.blob_hi[v] : (lod == Lod::kSmall ? k.blob_lo[v] : k.blob_far[v]), s,
                  xf);
    append_scaled(f.shadow[kind], lod == Lod::kBig ? k.blob_shadow[v] : k.blob_shadow_small[v], s, xf);
}

void add_limb(Forest& f, Vec3 a, Vec3 b, float r0) {
    const Vec3 d = b - a;
    const float len = length(d);
    append_scaled(f.bark, f.kit.trunk, {r0, len, r0}, translate(a) * align_y(d * (1.0f / len)));
}

// Rainforest tree: a trunk under a cauliflower crown of many small leaf masses on a dome, and an
// understory mass beneath it that hides the trunks and closes the forest wall. Far trees
// (`hi` false) get fewer, larger masses.
void add_broadleaf(Forest& f, Vec3 p, float size, u32 kind, bool hi) {
    Rng& rng = f.rng;
    const float h = size * rng.range(5.5f, 8.5f);
    const float cr = size * rng.range(2.7f, 3.6f);
    const float la = rng.range(0.0f, kTwoPi), lean = rng.range(0.0f, 0.12f);
    const Vec3 top = p + Vec3{std::sin(la) * lean * h, h, std::cos(la) * lean * h};
    add_limb(f, p - Vec3{0, 0.4f, 0}, top, size * rng.range(0.2f, 0.3f));
    add_blob(f, kind, top + Vec3{0, cr * 0.15f, 0}, {cr * 0.8f, cr * 0.5f, cr * 0.8f},
             hi ? Lod::kBig : Lod::kSmall);
    const u32 n = hi ? 6 + u32(rng.next() * 4.0f) : 3 + u32(rng.next() * 2.0f);
    for (u32 k = 0; k < n; ++k) {
        const float a = rng.range(0.0f, kTwoPi), t = rng.next();
        const float off = cr * 0.85f * std::sqrt(t);
        const float rr = cr * (hi ? rng.range(0.36f, 0.52f) : rng.range(0.5f, 0.66f));
        const float y = cr * (0.4f - 0.45f * t + rng.range(-0.12f, 0.12f));
        const Vec3 c = top + Vec3{std::sin(a) * off, y, std::cos(a) * off};
        add_blob(f, kind, c, {rr, rr * 0.78f, rr}, hi ? Lod::kSmall : Lod::kFar);
        if (hi && k < 3) add_limb(f, top - Vec3{0, h * 0.25f, 0}, c, size * 0.08f);
    }
    if (!hi) return; // far away, the canopy is seen from above only
    const float ru = size * rng.range(1.7f, 2.5f);
    add_blob(f, JungleScene::kLeafDark,
             p + Vec3{rng.range(-1.0f, 1.0f), h * rng.range(0.28f, 0.42f), rng.range(-1.0f, 1.0f)},
             {ru, ru * 0.75f, ru}, Lod::kSmall);
}

// Emergent kapok: tall straight trunk with buttress roots and a wide umbrella crown.
void add_emergent(Forest& f, Vec3 p, float size, u32 kind) {
    Rng& rng = f.rng;
    const float h = size * rng.range(14.0f, 17.0f);
    const Vec3 top = p + Vec3{0, h, 0};
    add_limb(f, p - Vec3{0, 0.5f, 0}, top, size * 0.55f);
    const float yaw = rng.range(0.0f, kTwoPi);
    for (u32 k = 0; k < 4; ++k) {
        const float a = yaw + float(k) * 0.5f * kPi;
        add_box(f.bark, {0, 0, size * 0.95f}, {size * 0.09f, size * 1.3f, size * 0.9f},
                translate(p) * rotate_y(a) * rotate_x(0.25f));
    }
    add_blob(f, kind, top + Vec3{0, size * 1.9f, 0}, Vec3{3.8f, 2.4f, 3.8f} * size, Lod::kBig);
    const u32 n = 6;
    for (u32 k = 0; k < n; ++k) {
        const float a = yaw + kTwoPi * float(k) / float(n) + rng.range(-0.3f, 0.3f);
        const float off = size * rng.range(3.0f, 4.0f);
        const Vec3 c = top + Vec3{std::sin(a) * off, size * rng.range(0.2f, 1.4f), std::cos(a) * off};
        const float r2 = size * rng.range(2.3f, 2.9f);
        add_blob(f, kind, c, {r2, r2 * 0.68f, r2}, Lod::kBig);
        add_limb(f, top - Vec3{0, size * 2.5f, 0}, c, size * 0.16f);
        for (u32 j = 0; j < 2; ++j) {
            const float rl = r2 * rng.range(0.45f, 0.6f);
            add_blob(f, kind, c + Vec3{rng.range(-1.5f, 1.5f), r2 * 0.3f, rng.range(-1.5f, 1.5f)} * size,
                     {rl, rl * 0.75f, rl}, Lod::kSmall);
        }
    }
}

void add_palm(Forest& f, Vec3 p, float size) {
    Rng& rng = f.rng;
    const float h = size * rng.range(6.0f, 9.0f);
    const float la = rng.range(0.0f, kTwoPi), lean = rng.range(0.12f, 0.35f);
    auto at = [&](float s) {
        const float off = h * lean * s * s;
        return p + Vec3{std::sin(la) * off, h * s, std::cos(la) * off};
    };
    constexpr u32 kSegs = 5;
    for (u32 k = 0; k < kSegs; ++k)
        add_limb(f, at(float(k) / kSegs) - Vec3{0, k == 0 ? 0.4f : 0.05f, 0}, at(float(k + 1) / kSegs),
                 size * (0.24f - 0.03f * float(k)));
    const Vec3 crown = at(1.0f);
    const u32 n = 10 + u32(rng.next() * 4.0f);
    const float yaw = rng.range(0.0f, kTwoPi);
    for (u32 k = 0; k < n; ++k) {
        const float a = yaw + kTwoPi * float(k) / float(n) + rng.range(-0.2f, 0.2f);
        const Mesh& fr = f.kit.frond[u32(rng.next() * 3.0f) % 3];
        append_mesh(f.leaves[JungleScene::kLeafPalm], fr,
                    translate(crown) * rotate_y(a) * rotate_z(rng.range(-0.45f, 0.35f)) *
                        scale(size * rng.range(0.85f, 1.1f)));
    }
}

void add_bush(Forest& f, Vec3 p, float size, u32 kind) {
    const u32 n = 1 + u32(f.rng.next() * 2.0f);
    for (u32 k = 0; k < n; ++k) {
        const float r = size * f.rng.range(0.7f, 1.0f);
        const Vec3 c = p + Vec3{f.rng.range(-0.6f, 0.6f) * size, r * 0.35f, f.rng.range(-0.6f, 0.6f) * size};
        add_blob(f, kind, c, {r, r * 0.7f, r}, Lod::kSmall);
    }
}

void add_fern(Forest& f, Vec3 p, float size) {
    const u32 n = 7 + u32(f.rng.next() * 4.0f);
    const float yaw = f.rng.range(0.0f, kTwoPi);
    for (u32 k = 0; k < n; ++k)
        append_mesh(f.leaves[JungleScene::kLeafLime], f.kit.fern,
                    translate(p) * rotate_y(yaw + kTwoPi * float(k) / float(n)) *
                        rotate_z(f.rng.range(0.35f, 0.8f)) * scale(size * f.rng.range(0.8f, 1.15f)));
}

// ---------------------------------------------------------------------------------------------
// Architecture.

struct Footprint {
    float x0, z0, x1, z1;
};

struct PyramidSpec {
    Vec3 pos;
    float yaw;
    u32 tiers;
    float tier_h, half, shrink, depth; // depth: z half extent relative to x
    float stair_half;                  // 0: no stairway
};

struct PyramidTop {
    float y;      // local height of the top platform
    float hx, hz; // its half extents
};

// Stepped pyramid with cornices, a stairway with balustrades on local +z and vines hanging
// down the tiers. Built in local space, then placed.
PyramidTop build_pyramid(Mesh& stone, Mesh& vine, Rng& rng, const PyramidSpec& s, float vine_chance) {
    Mesh loc, vloc;
    const float th = s.tier_h;
    for (u32 i = 0; i < s.tiers; ++i) {
        const float y0 = float(i) * th;
        const float hb = s.half - float(i) * s.shrink, ht = hb - kTalud * th / 2.1f;
        add_frustum(loc, {0, y0, 0}, hb, hb * s.depth, ht, ht * s.depth, th - 0.28f);
        add_box(loc, {0, y0 + th - 0.14f, 0}, {ht + 0.12f, 0.14f, ht * s.depth + 0.12f});
        // Vine curtains: strands hanging under the cornice, following the sloped tier wall.
        for (u32 face = 0; face < 4; ++face) {
            const float fh = face & 1u ? hb * s.depth : hb;  // half extent across this face
            const float fd = face & 1u ? hb : hb * s.depth;  // distance of the face at its foot
            const float fdt = face & 1u ? ht : ht * s.depth; // ... and at its top
            for (u32 c = 0; c < 3; ++c) {
                if (rng.next() >= vine_chance) continue;
                const float u0 = rng.range(-fh + 0.8f, fh - 2.5f);
                if (face == 0 && s.stair_half > 0.0f && u0 > -s.stair_half - 3.0f && u0 < s.stair_half + 1.5f)
                    continue;
                const u32 strands = 4 + u32(rng.next() * 9.0f);
                float u = u0;
                for (u32 k = 0; k < strands; ++k) {
                    const float w = rng.range(0.1f, 0.22f);
                    const float len = (th - 0.3f) * rng.range(0.25f, 0.95f);
                    const float ytop = y0 + th - 0.3f, ybot = ytop - len;
                    auto face_dist = [&](float y) {
                        return fdt + (fd - fdt) * (ytop - y) / (th - 0.28f) + 0.05f;
                    };
                    const float sway = rng.range(-0.15f, 0.15f);
                    // Local frame of this face: outward normal o, along-face axis t.
                    const float ang = float(face) * 0.5f * kPi;
                    const Vec3 o{std::sin(ang), 0, std::cos(ang)}, t{std::cos(ang), 0, -std::sin(ang)};
                    const Vec3 a = o * face_dist(ytop) + t * u + Vec3{0, ytop, 0};
                    const Vec3 b = o * face_dist(ybot) + t * (u + sway) + Vec3{0, ybot, 0};
                    add_quad(vloc, a, a + t * w, b + t * w, b, o);
                    u += w + rng.range(0.0f, 0.12f);
                }
            }
        }
    }
    const float top_y = float(s.tiers) * th;
    const float top_hx = s.half - float(s.tiers - 1) * s.shrink - kTalud * th / 2.1f;
    if (s.stair_half > 0.0f) {
        const float zb = s.half * s.depth + 1.5f, zt = top_hx * s.depth;
        const u32 n = std::max(3u, u32(top_y / 0.42f + 0.5f));
        const float rise = top_y / float(n), run = (zb - zt) / float(n);
        const float wx = s.stair_half + 0.7f;
        for (u32 k = 0; k < n; ++k) {
            const float zf = zb - float(k) * run, yt = float(k + 1) * rise;
            add_box(loc, {0, yt * 0.5f, zf - run * 0.5f}, {wx, yt * 0.5f, run * 0.5f});
        }
        // Balustrades along the stair edges, through the step noses.
        const float dz = zb - zt - run, dy = top_y - rise;
        const float slope = std::atan2(dy, dz), len = std::sqrt(dz * dz + dy * dy);
        const Vec3 mid{0, rise + dy * 0.5f + std::cos(slope) * 0.12f,
                       zb - dz * 0.5f + std::sin(slope) * 0.12f};
        for (float side : {-1.0f, 1.0f})
            add_box(loc, {}, {0.38f, 0.45f, len * 0.5f + 0.6f},
                    translate(mid + Vec3{side * (s.stair_half + 0.35f), 0, 0}) * rotate_x(slope));
    }
    const Mat4 xf = translate(s.pos) * rotate_y(s.yaw);
    append_mesh(stone, loc, xf);
    append_mesh(vine, vloc, xf);
    return {top_y, top_hx, top_hx * s.depth};
}

// Temple house on a platform: plinth, walls around a doorway on local +z, roof with cornice and,
// optionally, a roof comb. `ruined` drops the roof and part of the back wall.
void build_temple(Mesh& stone, Mesh& stucco, const Mat4& xf, float s, bool comb, bool ruined) {
    Mesh st, sc;
    add_box(st, {0, 0.3f * s, 0}, Vec3{3.9f, 0.3f, 3.1f} * s);
    const float yb = 0.6f * s + 2.0f * s;
    if (!ruined) {
        add_box(sc, Vec3{0, 0, -1.25f} * s + Vec3{0, yb, 0}, Vec3{3.2f, 2.0f, 0.95f} * s);
    } else {
        add_box(sc, Vec3{-1.6f, 0, -1.25f} * s + Vec3{0, yb, 0}, Vec3{1.6f, 2.0f, 0.95f} * s);
        add_box(sc, Vec3{1.6f, -0.9f, -1.25f} * s + Vec3{0, yb, 0}, Vec3{1.6f, 1.1f, 0.95f} * s);
    }
    for (float side : {-1.0f, 1.0f}) {
        add_box(sc, Vec3{2.4f * side, 0, 0.95f} * s + Vec3{0, yb, 0}, Vec3{0.8f, 2.0f, 1.25f} * s);
        add_box(sc, Vec3{1.15f * side, 0, 1.85f} * s + Vec3{0, yb, 0}, Vec3{0.45f, 2.0f, 0.35f} * s);
    }
    add_box(sc, Vec3{0, 1.4f, 1.85f} * s + Vec3{0, yb, 0}, Vec3{0.7f, 0.6f, 0.35f} * s);
    add_box(st, Vec3{0, 1.2f, 0} * s + Vec3{0, yb, 0}, Vec3{3.32f, 0.16f, 2.32f} * s);
    if (!ruined) {
        add_box(st, Vec3{0, 2.3f, 0} * s + Vec3{0, yb, 0}, Vec3{3.45f, 0.32f, 2.45f} * s);
        if (comb) {
            add_box(sc, Vec3{0, 4.1f, -1.2f} * s + Vec3{0, yb, 0}, Vec3{2.7f, 1.5f, 0.5f} * s);
            add_box(sc, Vec3{0, 6.7f, -1.2f} * s + Vec3{0, yb, 0}, Vec3{1.9f, 1.1f, 0.4f} * s);
            add_box(st, Vec3{0, 8.1f, -1.2f} * s + Vec3{0, yb, 0}, Vec3{1.0f, 0.3f, 0.45f} * s);
            add_box(st, Vec3{0, 5.6f, -1.2f} * s + Vec3{0, yb, 0}, Vec3{2.8f, 0.14f, 0.6f} * s);
        }
    }
    append_mesh(stone, st, xf);
    append_mesh(stucco, sc, xf);
}

void add_rubble(Mesh& stone, Rng& rng, Vec3 c, float spread, u32 n, float base_y) {
    for (u32 k = 0; k < n; ++k) {
        const float x = c.x + rng.range(-spread, spread), z = c.z + rng.range(-spread, spread);
        const Vec3 half{rng.range(0.25f, 0.6f), rng.range(0.18f, 0.35f), rng.range(0.25f, 0.5f)};
        add_box(stone, {}, half,
                translate({x, base_y + half.y * 0.6f, z}) * rotate_y(rng.range(0.0f, kTwoPi)) *
                    rotate_x(rng.range(-0.4f, 0.4f)) * rotate_z(rng.range(-0.4f, 0.4f)));
    }
}

// Long range building on a platform, facing local +z: a colonnade under a partly collapsed roof.
void build_palace(Mesh& stone, Mesh& stucco, Rng& rng, const Mat4& xf) {
    Mesh st, sc;
    add_box(st, {0, 1.1f, 0}, {18.0f, 1.1f, 5.5f});
    for (u32 k = 0; k < 3; ++k) {
        const float yt = float(k + 1) * 2.2f / 3.0f, zf = 5.5f + float(3 - k) * 0.6f;
        add_box(st, {0, yt * 0.5f, (zf + 5.4f) * 0.5f}, {7.0f, yt * 0.5f, (zf - 5.4f) * 0.5f});
    }
    const float y0 = 2.2f;
    add_box(sc, {0, y0 + 1.7f, -3.2f}, {17.0f, 1.7f, 0.9f});
    for (float side : {-1.0f, 1.0f}) add_box(sc, {side * 16.4f, y0 + 1.7f, -0.6f}, {0.6f, 1.7f, 2.0f});
    for (u32 i = 0; i < 9; ++i) {
        const float x = -14.4f + 3.6f * float(i);
        const float hgt = i == 4 ? 0.9f : (i == 5 ? 2.1f : 3.4f);
        add_box(sc, {x, y0 + hgt * 0.5f, 1.4f}, {0.55f, hgt * 0.5f, 0.55f});
    }
    for (float x0 : {-17.2f, 7.0f}) {
        const float x1 = x0 < 0.0f ? -2.2f : 17.2f;
        add_box(st, {(x0 + x1) * 0.5f, y0 + 3.4f + 0.3f, -0.9f}, {(x1 - x0) * 0.5f, 0.3f, 2.9f});
        add_box(st, {(x0 + x1) * 0.5f, y0 + 3.4f + 0.9f, -0.9f}, {(x1 - x0) * 0.5f - 0.3f, 0.3f, 2.6f});
    }
    add_rubble(st, rng, {2.0f, 0, 0.5f}, 3.5f, 22, y0);
    add_rubble(st, rng, {2.0f, 0, 6.8f}, 3.0f, 10, 0.0f);
    append_mesh(stone, st, xf);
    append_mesh(stucco, sc, xf);
}

// Ball court: two parallel platforms with sloped benches along local z, stone rings on the walls.
void build_ballcourt(Mesh& stone, const Mat4& xf) {
    Mesh st;
    for (float side : {-1.0f, 1.0f}) {
        add_box(st, {side * 6.0f, 1.6f, 0}, {2.5f, 1.6f, 12.0f});
        add_box(st, {side * 3.9f, 0.3f, 0}, {0.9f, 0.6f, 11.6f}, rotate_z(side * 0.5f));
        add_box(st, {side * 6.0f, 3.5f, 2.0f}, {1.8f, 0.3f, 4.5f});
        append_mesh(st, make_cylinder(0.75f, 0.75f, 0.25f, 14, true),
                    translate({side * 3.45f, 2.6f, 0}) * rotate_z(side * 0.5f * kPi));
    }
    append_mesh(stone, st, xf);
}

// ---------------------------------------------------------------------------------------------
// Birds: a red body with a long tail, blue two-sided wings hinged on the body axis.

Mesh make_bird_body() {
    Mesh m;
    append_mesh(m, make_bipyramid(4, 0.14f, 0.5f, 0.35f), rotate_x(0.5f * kPi));
    append_mesh(m, make_bipyramid(3, 0.06f, 0.05f, 0.85f), translate({0, 0, -0.25f}) * rotate_x(0.5f * kPi));
    return m;
}

Mesh make_wing(float side) {
    Mesh m;
    const Vec3 rf{0, 0, 0.18f}, rb{0, 0, -0.2f}, mid{side * 0.55f, 0.02f, 0.1f},
        tip{side * 1.05f, 0.0f, -0.3f};
    add_two_sided(m, rf, rb, mid);
    add_two_sided(m, mid, rb, tip);
    return m;
}

} // namespace

JungleScene::JungleScene()
    : terrain_(make_heightfield(kWorldHalf, 300, terrain_height)),
      // Coarse, slightly sunk copy: towers and gorges cast through it, at a sixth of the triangles.
      terrain_shadow_(
          make_heightfield(kWorldHalf, 120, [](float x, float z) { return terrain_height(x, z) - 1.0f; })),
      water_(make_ground_plane(kWorldHalf, 32)), bird_body_(make_bird_body()), bird_wing_l_(make_wing(-1.0f)),
      bird_wing_r_(make_wing(1.0f)) {
    for (u32 v = 0; v < water_.vertex_count(); ++v) water_.py[v] = kWaterY;

    Rng rng{0x10571c17ull};

    // --- Architecture -------------------------------------------------------------------------
    const PyramidSpec main_spec{{0, kGround, 0}, 0.0f,        kMainTiers, kMainTierH,
                                kMainHalf,       kMainShrink, 1.0f,       2.6f};
    const PyramidTop main_top = build_pyramid(stone_, vine_, rng, main_spec, 0.55f);
    build_temple(stone_, stucco_, translate({0, kGround + main_top.y, -0.9f}), 1.0f, true, false);

    // Flanking temples face the plaza across it.
    for (float side : {-1.0f, 1.0f}) {
        const PyramidSpec sp{
            {side * 30.0f, kGround, 34.0f}, -side * 0.5f * kPi, 5, 1.9f, 8.0f, 1.0f, 1.0f, 1.8f};
        const PyramidTop top = build_pyramid(stone_, vine_, rng, sp, 0.7f);
        build_temple(stone_, stucco_,
                     translate({side * 30.0f, kGround + top.y, 34.0f}) * rotate_y(-side * 0.5f * kPi) *
                         translate({0, 0, -0.4f}),
                     0.72f, false, side > 0.0f);
    }
    build_palace(stone_, stucco_, rng, translate({0, kGround, 70.0f}) * rotate_y(kPi));
    build_ballcourt(stone_, translate({36.0f, kGround, -6.0f}));

    // Plaza: paving, a low dance platform, stelae with round altars in front of the stairway.
    add_box(plaza_, {0, kGround + 0.05f, 37.0f}, {22.0f, 0.2f, 21.0f});
    add_frustum(plaza_, {0, kPlazaTop, 40.0f}, 3.4f, 3.4f, 2.9f, 2.9f, 0.9f);
    for (u32 i = 0; i < 5; ++i) {
        const float x = -8.0f + 4.0f * float(i), z = 22.0f;
        if (i == 3) {
            add_box(stone_, {}, {0.55f, 1.5f, 0.2f},
                    translate({x + 0.4f, kPlazaTop + 0.3f, z + 1.2f}) * rotate_y(0.4f) * rotate_x(1.45f));
        } else {
            add_box(stone_, {}, {0.55f, 1.5f, 0.2f},
                    translate({x, kPlazaTop + 1.45f, z}) * rotate_y(rng.range(-0.08f, 0.08f)) *
                        rotate_z(rng.range(-0.06f, 0.06f)));
        }
        append_mesh(stone_, make_cylinder(0.75f, 0.7f, 0.45f, 16, true), translate({x, kPlazaTop, z + 1.7f}));
    }
    add_rubble(stone_, rng, {14.0f, 0, 17.0f}, 2.5f, 12, kPlazaTop);
    add_rubble(stone_, rng, {-13.0f, 0, 15.5f}, 2.0f, 8, kGround);
    add_rubble(stone_, rng, {-25.0f, 0, 45.0f}, 3.0f, 10, kGround);

    // Overgrown mounds out in the forest: ruined, mossy tiers with trees on top.
    struct Mound {
        float x, z, half;
        u32 tiers;
    };
    const Mound mounds[] = {{-62.0f, -28.0f, 9.0f, 4}, {-18.0f, -66.0f, 7.0f, 4}, {-80.0f, 34.0f, 8.0f, 3}};
    for (const Mound& md : mounds) {
        const PyramidSpec sp{{md.x, base_height(md.x, md.z) - 0.8f, md.z},
                             rng.range(0.0f, kTwoPi),
                             md.tiers,
                             1.9f,
                             md.half,
                             1.6f,
                             1.0f,
                             0.0f};
        build_pyramid(plaza_, vine_, rng, sp, 0.9f);
    }

    // --- Vegetation ---------------------------------------------------------------------------
    Kit kit;
    for (u32 v = 0; v < kBlobVariants; ++v) {
        kit.blob_hi[v] = make_blob(7, 12, 100u + v, 1.0f);
        kit.blob_lo[v] = make_blob(5, 8, 100u + v, 1.0f);
        kit.blob_far[v] = make_blob(4, 7, 100u + v, 1.0f);
        kit.blob_shadow[v] = make_blob(4, 6, 100u + v, 0.93f);
        kit.blob_shadow_small[v] = make_blob(3, 5, 100u + v, 0.88f);
    }
    kit.trunk = make_cylinder(1.0f, 0.62f, 1.0f, 7, false);
    kit.frond[0] = make_frond(3.2f, 0.42f, 0.75f, 6);
    kit.frond[1] = make_frond(3.6f, 0.45f, 0.95f, 6);
    kit.frond[2] = make_frond(2.8f, 0.38f, 0.6f, 6);
    kit.fern = make_frond(1.3f, 0.22f, 0.7f, 4);
    Forest forest{leaves_, leaves_shadow_, bark_, kit, Rng{0xf0e57ull}};

    const Footprint keep_clear[] = {
        {-15.0f, -15.0f, 15.0f, 16.0f}, // main pyramid and stairway
        {-22.0f, 16.0f, 22.0f, 58.0f},  // plaza
        {20.5f, 25.0f, 39.0f, 43.0f},   // east temple
        {-39.0f, 25.0f, -20.5f, 43.0f}, // west temple
        {-18.5f, 62.0f, 18.5f, 76.0f},  // palace
        {27.5f, -18.5f, 44.5f, 6.5f},   // ball court
    };
    auto blocked = [&](float x, float z, float margin) {
        for (const Footprint& fp : keep_clear)
            if (x > fp.x0 - margin && x < fp.x1 + margin && z > fp.z0 - margin && z < fp.z1 + margin)
                return true;
        for (const Mound& md : mounds)
            if ((x - md.x) * (x - md.x) + (z - md.z) * (z - md.z) < (md.half + margin) * (md.half + margin))
                return true;
        const float dcx = x - kCenoteX, dcz = z - kCenoteZ;
        if (dcx * dcx + dcz * dcz < (kCenoteR + 2.5f + margin) * (kCenoteR + 2.5f + margin)) return true;
        return std::fabs(x - river_x(z)) < 9.5f + margin;
    };

    // Forest on a jittered grid: even, closed canopy. Crown colour follows broad patches.
    constexpr float kCell = 4.3f;
    const i32 cells = i32((kCanopyR + 8.0f) / kCell);
    for (i32 gz = -cells; gz <= cells; ++gz)
        for (i32 gx = -cells; gx <= cells; ++gx) {
            Rng& r = forest.rng;
            const float x = (float(gx) + r.range(-0.4f, 0.4f)) * kCell;
            const float z = (float(gz) + r.range(-0.4f, 0.4f)) * kCell;
            const float pick = r.next(), size = r.range(0.8f, 1.25f);
            const float d = std::sqrt(x * x + z * z);
            if (d > kCanopyR + 6.0f || blocked(x, z, 0.0f)) continue;
            if (terrain_normal_y(x, z) < 0.8f) continue;
            const Vec3 p{x, terrain_height(x, z), z};
            const bool hi = d < 75.0f;
            const float patch = fbm(x * 0.03f, z * 0.03f, 3, 71u);
            const u32 green = patch < -0.12f ? kLeafDark : (patch < 0.15f ? kLeafMid : kLeafLime);
            // Emergents tower over the canopy: none near the camera's orbit (radius ~45-65).
            if (pick < 0.02f && (d < 34.0f || d > 85.0f)) {
                add_emergent(forest, p, size * 0.95f, kLeafMid);
            } else if (pick < 0.06f) {
                const u32 bloom = pick < 0.035f ? kLeafPink : (pick < 0.048f ? kLeafGold : kLeafFlame);
                add_broadleaf(forest, p, size, bloom, hi);
            } else if (pick < 0.085f && d < 70.0f) {
                add_palm(forest, p, size);
            } else {
                add_broadleaf(forest, p, size, green, hi);
            }
        }

    // Palms along the river banks and around the cenote rim.
    for (float z = -110.0f; z < 110.0f; z += forest.rng.range(4.0f, 9.0f)) {
        const float side = forest.rng.next() < 0.5f ? -1.0f : 1.0f;
        const float x = river_x(z) + side * forest.rng.range(9.5f, 12.5f);
        if (x * x + z * z > (kCanopyR + 4.0f) * (kCanopyR + 4.0f) || blocked(x, z, -9.0f)) continue;
        add_palm(forest, {x, terrain_height(x, z), z}, forest.rng.range(0.8f, 1.2f));
    }
    for (u32 k = 0; k < 9; ++k) {
        const float a = kTwoPi * float(k) / 9.0f + forest.rng.range(-0.2f, 0.2f);
        const float x = kCenoteX + std::cos(a) * (kCenoteR + 2.2f),
                    z = kCenoteZ + std::sin(a) * (kCenoteR + 2.2f);
        if (k % 3 == 1)
            add_bush(forest, {x, kGround, z}, forest.rng.range(0.9f, 1.4f), kLeafMid);
        else
            add_palm(forest, {x, kGround, z}, forest.rng.range(0.75f, 1.05f));
    }

    // The city is losing to the forest: trees in the plaza and on the temples.
    add_broadleaf(forest, {-15.5f, kGround, 51.0f}, 1.15f, kLeafGold, true);
    add_broadleaf(forest, {17.0f, kGround, 27.0f}, 0.85f, kLeafLime, true);
    add_palm(forest, {-19.0f, kGround, 19.0f}, 0.9f);
    add_broadleaf(forest, {33.0f, kGround + 9.5f, 33.0f}, 0.65f, kLeafMid, true);  // east temple top
    add_broadleaf(forest, {-35.0f, kGround + 5.7f, 30.0f}, 0.6f, kLeafLime, true); // west temple ledge
    add_broadleaf(forest, {6.0f, kGround + 8.4f, -9.6f}, 0.7f, kLeafDark, true);   // main pyramid, back
    add_broadleaf(forest, {-9.0f, kGround + 4.2f, -11.7f}, 0.75f, kLeafMid, true);
    add_broadleaf(forest, {-12.0f, kGround + 6.8f, 71.0f}, 0.7f, kLeafPink, true); // palace roof
    for (const Mound& md : mounds) {
        const float y = base_height(md.x, md.z) - 0.8f;
        add_broadleaf(forest, {md.x + 1.0f, y + float(md.tiers) * 1.9f, md.z - 0.5f}, 0.9f, kLeafMid, true);
        add_broadleaf(forest, {md.x - md.half * 0.6f, y + 1.9f, md.z + md.half * 0.4f}, 0.8f, kLeafDark,
                      true);
        add_broadleaf(forest, {md.x + md.half * 0.5f, y + 3.8f, md.z + md.half * 0.3f}, 0.7f, kLeafLime,
                      true);
    }

    // Undergrowth: shrubs, flowering bushes and ferns along the edges of the clearings.
    for (u32 k = 0; k < 420; ++k) {
        Rng& r = forest.rng;
        const Footprint& fp = keep_clear[u32(r.next() * 6.0f) % 6];
        const float t = r.next(), edge = r.next();
        const float out = r.range(-1.2f, 2.2f);
        float x, z;
        if (edge < 0.5f) {
            x = fp.x0 + (fp.x1 - fp.x0) * t;
            z = edge < 0.25f ? fp.z0 - out : fp.z1 + out;
        } else {
            z = fp.z0 + (fp.z1 - fp.z0) * t;
            x = edge < 0.75f ? fp.x0 - out : fp.x1 + out;
        }
        if (std::fabs(x) < 4.0f && z > 14.0f && z < 22.0f) continue; // keep the foot of the stairs open
        if (blocked(x, z, -2.5f)) continue;
        const float y = out < 0.0f && &fp == &keep_clear[1] ? kPlazaTop : terrain_height(x, z);
        const float kind = r.next();
        if (kind < 0.35f)
            add_fern(forest, {x, y, z}, r.range(0.9f, 1.4f));
        else if (kind < 0.45f)
            add_bush(forest, {x, y, z}, r.range(0.5f, 0.9f), kind < 0.4f ? kLeafFlame : kLeafPink);
        else
            add_bush(forest, {x, y, z}, r.range(0.7f, 1.5f),
                     kind < 0.75f ? kLeafMid : (kind < 0.9f ? kLeafLime : kLeafDark));
    }
    // Ferns and shrubs on the pyramid ledges.
    for (u32 k = 0; k < 40; ++k) {
        Rng& r = forest.rng;
        const u32 tier = 1 + u32(r.next() * float(kMainTiers - 2));
        const float half = kMainHalf - float(tier) * kMainShrink + 0.25f;
        const float u = r.range(-half + 0.5f, half - 0.5f);
        const u32 face = u32(r.next() * 4.0f) % 4;
        if (face == 0 && std::fabs(u) < 4.0f) continue;
        const float ang = float(face) * 0.5f * kPi;
        const Vec3 p = Vec3{std::sin(ang), 0, std::cos(ang)} * half +
                       Vec3{std::cos(ang), 0, -std::sin(ang)} * u +
                       Vec3{0, kGround + float(tier) * kMainTierH, 0};
        if (r.next() < 0.5f)
            add_fern(forest, p, r.range(0.6f, 0.9f));
        else
            add_bush(forest, p, r.range(0.45f, 0.7f), r.next() < 0.5f ? kLeafMid : kLeafLime);
    }

    // --- Materials ----------------------------------------------------------------------------
    using SM = ShadingModel;
    materials_[kMatGround] = {
        SM::kJungleGround, {1.0f, 1.0f, 1.0f}, 0.35f, {}, 0.0f, {kWaterY, kCanopyR + 2.0f, 0, 0}};
    materials_[kMatWater] = {SM::kWater, {0.02f, 0.30f, 0.27f}, 2.5f, {}, 0.0f, {0.05f, 0, 0, 0}};
    materials_[kMatStone] = {SM::kMossyStone,
                             {0.42f, 0.40f, 0.35f},
                             0.12f,
                             {0.08f, 0.19f, 0.03f},
                             0.4f,
                             {0.55f, 1.25f, kGround + 1.5f, 1.0f}};
    materials_[kMatPlaza] = {SM::kMossyStone,
                             {0.44f, 0.42f, 0.37f},
                             0.1f,
                             {0.09f, 0.2f, 0.035f},
                             0.38f,
                             {1.05f, 1.5f, kGround - 3.0f, 1.0f}};
    materials_[kMatStucco] = {SM::kMossyStone,
                              {0.46f, 0.26f, 0.19f},
                              0.1f,
                              {0.08f, 0.19f, 0.03f},
                              0.3f,
                              {0.85f, 1.7f, kMainTop + 1.0f, 1.0f}};
    materials_[kMatBark] = {SM::kMatte, {0.21f, 0.18f, 0.14f}, 0.03f, {}, 0.0f, {}};
    materials_[kMatVine] = {SM::kFoliage, {0.07f, 0.21f, 0.03f}, 0.05f, {0.14f, 0.3f, 0.04f},
                            0.0f,         {0.6f, 0.5f, 0.0f, 0}};
    materials_[kMatMacawRed] = {SM::kMatte, {0.78f, 0.04f, 0.03f}, 0.4f, {}, 0.0f, {}};
    materials_[kMatMacawBlue] = {SM::kMatte, {0.05f, 0.2f, 0.75f}, 0.4f, {}, 0.0f, {}};
    const Vec3 leaf_green{0.07f, 0.19f, 0.03f};
    const MaterialDesc leaves[kLeafKinds] = {
        {SM::kFoliage, {0.03f, 0.11f, 0.02f}, 0.06f, {0.07f, 0.17f, 0.03f}, 0.0f, {0.7f, 0.6f, 0.8f, 0}},
        {SM::kFoliage, {0.06f, 0.19f, 0.03f}, 0.06f, {0.13f, 0.25f, 0.04f}, 0.0f, {0.7f, 0.6f, 0.8f, 0}},
        {SM::kFoliage, {0.15f, 0.30f, 0.04f}, 0.06f, {0.09f, 0.24f, 0.04f}, 0.0f, {0.8f, 0.5f, 0.8f, 0}},
        {SM::kFoliage, {0.14f, 0.27f, 0.04f}, 0.1f, {0.2f, 0.31f, 0.06f}, 0.0f, {0.9f, 0.5f, 0.0f, 0}},
        {SM::kFoliage, {0.62f, 0.12f, 0.36f}, 0.06f, leaf_green, 0.0f, {0.5f, 0.45f, 0.8f, 0}},
        {SM::kFoliage, {0.80f, 0.55f, 0.04f}, 0.06f, leaf_green, 0.0f, {0.5f, 0.4f, 0.8f, 0}},
        {SM::kFoliage, {0.78f, 0.18f, 0.03f}, 0.06f, leaf_green, 0.0f, {0.5f, 0.45f, 0.8f, 0}},
    };
    for (u32 k = 0; k < kLeafKinds; ++k) materials_[kMatLeaf0 + k] = leaves[k];

    // --- Instances ----------------------------------------------------------------------------
    instances_[kInstTerrain] = {&terrain_, Mat4::identity(), kMatGround, &terrain_shadow_};
    instances_[kInstWater] = {&water_, Mat4::identity(), kMatWater};
    instances_[kInstStone] = {&stone_, Mat4::identity(), kMatStone};
    instances_[kInstPlaza] = {&plaza_, Mat4::identity(), kMatPlaza};
    instances_[kInstStucco] = {&stucco_, Mat4::identity(), kMatStucco};
    instances_[kInstBark] = {&bark_, Mat4::identity(), kMatBark};
    instances_[kInstVine] = {&vine_, Mat4::identity(), kMatVine};
    for (u32 k = 0; k < kLeafKinds; ++k) {
        const Mesh* proxy = leaves_shadow_[k].vertex_count() ? &leaves_shadow_[k] : nullptr;
        instances_[kInstLeaf0 + k] = {&leaves_[k], Mat4::identity(), kMatLeaf0 + k, proxy};
    }
    for (u32 b = 0; b < kBirds; ++b) {
        instances_[kInstBird0 + 3 * b] = {&bird_body_, Mat4::identity(), kMatMacawRed};
        instances_[kInstBird0 + 3 * b + 1] = {&bird_wing_l_, Mat4::identity(), kMatMacawBlue};
        instances_[kInstBird0 + 3 * b + 2] = {&bird_wing_r_, Mat4::identity(), kMatMacawBlue};
    }

    // --- Lighting: bright humid morning ---------------------------------------------------------
    lighting_.key_dir = {-0.55f, 0.5f, 0.65f};
    lighting_.key_color = {2.0f, 1.7f, 1.15f};
    lighting_.fill_dir = {0.5f, 0.3f, -0.6f};
    lighting_.fill_color = {0.03f, 0.05f, 0.09f};
    lighting_.sky_zenith = {0.09f, 0.26f, 0.72f};
    lighting_.sky_horizon = {0.52f, 0.66f, 0.83f};
    lighting_.ground_ambient = {0.05f, 0.08f, 0.02f};
    lighting_.ambient_scale = 0.38f;
    lighting_.fog_density = 0.0035f;
    lighting_.fog_height_falloff = 0.05f;
    lighting_.fog_base_height = kGround;
    lighting_.fog_sun_scatter = 0.35f;
    lighting_.cloud_cover = 0.45f;
    lighting_.exposure = 0.85f;
    lighting_.materials = materials_;
    lighting_.shadow.cascades = 4;
    lighting_.shadow.resolution = 1024;
    lighting_.shadow.splits[0] = 22.0f;
    lighting_.shadow.splits[1] = 55.0f;
    lighting_.shadow.splits[2] = 120.0f;
    lighting_.shadow.splits[3] = 320.0f;
    lighting_.shadow.caster_reach = 80.0f;
    lighting_.ao.radius = 1.6f;
    lighting_.ao.intensity = 3.5f;

    camera_.fovy_radians = 55.0f * kPi / 180.0f;
    camera_.near_z = 0.05f;
    update(0.0);
}

void JungleScene::update(double t) {
    const float tf = static_cast<float>(t);
    lighting_.time = tf;

    // Macaws circling the temple, banking into the turn, flapping out of phase.
    for (u32 b = 0; b < kBirds; ++b) {
        const float fb = float(b);
        const float radius = 16.0f + 2.5f * fb;
        const float a = tf * (0.42f - 0.025f * fb) + fb * 0.9f;
        const Vec3 p{radius * std::cos(a),
                     kMainTop + 6.0f + 1.4f * fb * 0.5f + 1.2f * std::sin(tf * 0.7f + fb),
                     radius * std::sin(a) + 6.0f};
        const Mat4 body = translate(p) * rotate_y(-a) * rotate_z(0.35f) * scale(1.1f);
        const float flap = 0.65f * std::sin(tf * 7.5f + fb * 1.9f);
        instances_[kInstBird0 + 3 * b].model = body;
        instances_[kInstBird0 + 3 * b + 1].model = body * rotate_z(-flap);
        instances_[kInstBird0 + 3 * b + 2].model = body * rotate_z(flap);
    }

    const float orbit = 0.35f + tf * 0.045f;
    const float radius = 54.0f + 6.0f * std::sin(tf * 0.08f);
    camera_.position = {radius * std::sin(orbit), kGround + 29.0f + 4.0f * std::sin(tf * 0.12f + 0.3f),
                        radius * std::cos(orbit) + 10.0f};
    camera_.target = {0.0f, kGround + 13.0f, 10.0f};
}

} // namespace tw
