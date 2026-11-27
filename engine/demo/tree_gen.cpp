#include "demo/tree_gen.hpp"

#include "demo/procedural.hpp"
#include "math/mat4.hpp"

#include <algorithm>
#include <cmath>

namespace tw::demo {

namespace {

// 3D value noise in [-1, 1] (construction time only).
float lattice3(i32 x, i32 y, i32 z, u32 seed) {
    u32 h = u32(x) * 0x8DA6B343u ^ u32(y) * 0xD8163841u ^ u32(z) * 0xCB1AB31Fu ^ seed * 0x165667B1u;
    h ^= h >> 13;
    h *= 0x5BD1E995u;
    h ^= h >> 15;
    return float(h & 0xFFFFFFu) * (2.0f / 16777215.0f) - 1.0f;
}

float noise3(Vec3 p, u32 seed) {
    const float fx = std::floor(p.x), fy = std::floor(p.y), fz = std::floor(p.z);
    const i32 ix = i32(fx), iy = i32(fy), iz = i32(fz);
    auto fade = [](float t) { return t * t * (3.0f - 2.0f * t); };
    const float tx = fade(p.x - fx), ty = fade(p.y - fy), tz = fade(p.z - fz);
    float v[2];
    for (i32 k = 0; k < 2; ++k) {
        const float a = lattice3(ix, iy, iz + k, seed), b = lattice3(ix + 1, iy, iz + k, seed);
        const float c = lattice3(ix, iy + 1, iz + k, seed), d = lattice3(ix + 1, iy + 1, iz + k, seed);
        const float ab = a + (b - a) * tx, cd = c + (d - c) * tx;
        v[k] = ab + (cd - ab) * ty;
    }
    return v[0] + (v[1] - v[0]) * tz;
}

Vec3 any_perpendicular(Vec3 t) {
    const Vec3 ref = std::fabs(t.y) < 0.9f ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
    return normalize(cross(cross(t, ref), t));
}

// ---------------------------------------------------------------------------------------------
// Crown envelope.

struct Envelope {
    const TreeParams& p;
    u32 seed;

    Vec3 centre() const {
        const float yc = p.crown_base + p.crown_bulge * (p.height - p.crown_base);
        return Vec3{0, yc, 0} + p.crown_offset * p.crown_bulge;
    }
    // Radial position relative to the envelope's surface: < 1 inside, 1 on it.
    float relative(Vec3 q) const {
        const float h = (q.y - p.crown_base) / (p.height - p.crown_base);
        if (h <= 0.0f || h >= 1.0f) return 2.0f;
        const float b = p.crown_bulge;
        float prof;
        if (h < b) {
            const float t = (b - h) / b;
            prof = 0.3f + 0.7f * std::sqrt(std::max(0.0f, 1.0f - t * t));
        } else {
            const float t = (h - b) / (1.0f - b);
            prof = std::sqrt(std::max(0.0f, 1.0f - t * t));
        }
        const Vec3 axis = p.crown_offset * h;
        const float dx = q.x - axis.x, dz = q.z - axis.z;
        const float r = std::sqrt(dx * dx + dz * dz);
        const Vec3 dir = normalize(Vec3{dx, (q.y - centre().y) * 1.3f, dz} + Vec3{0, 1e-4f, 0});
        const float lobe = 1.0f + p.lobes * noise3(dir * 1.7f, seed) +
                           0.45f * p.lobes * noise3(dir * 3.6f + Vec3{5, 1, 3}, seed + 1);
        const float rad = p.crown_radius * prof * lobe;
        return rad > 1e-3f ? r / rad : 2.0f;
    }
    // Outward direction of the crown at q (for leaf shading normals).
    Vec3 outward(Vec3 q) const {
        const Vec3 c = centre();
        const float hu = p.height - c.y, hd = c.y - p.crown_base;
        const Vec3 d = q - c;
        const float ry = d.y > 0.0f ? hu : hd;
        return normalize(Vec3{d.x / p.crown_radius, d.y / ry, d.z / p.crown_radius} + Vec3{0, 0.25f, 0});
    }
};

// Uniform grid of attraction point indices (CSR), cell size = influence radius.
struct Grid {
    Vec3 lo;
    float inv_cell = 1.0f;
    i32 nx = 1, ny = 1, nz = 1;
    std::vector<u32> start, items;

    i32 cell_coord(float v, float l, i32 n) const { return std::clamp(i32((v - l) * inv_cell), 0, n - 1); }

    void build(const std::vector<Vec3>& pts, float cell) {
        Vec3 mn = pts[0], mx = pts[0];
        for (const Vec3& q : pts) {
            mn = {std::min(mn.x, q.x), std::min(mn.y, q.y), std::min(mn.z, q.z)};
            mx = {std::max(mx.x, q.x), std::max(mx.y, q.y), std::max(mx.z, q.z)};
        }
        lo = mn;
        inv_cell = 1.0f / cell;
        nx = i32((mx.x - mn.x) * inv_cell) + 1;
        ny = i32((mx.y - mn.y) * inv_cell) + 1;
        nz = i32((mx.z - mn.z) * inv_cell) + 1;
        const usize cells = usize(nx) * usize(ny) * usize(nz);
        std::vector<u32> cell_of(pts.size());
        start.assign(cells + 1, 0);
        for (usize i = 0; i < pts.size(); ++i) {
            const Vec3 q = pts[i];
            cell_of[i] = u32((cell_coord(q.z, lo.z, nz) * ny + cell_coord(q.y, lo.y, ny)) * nx +
                             cell_coord(q.x, lo.x, nx));
            ++start[cell_of[i] + 1];
        }
        for (usize c = 0; c < cells; ++c) start[c + 1] += start[c];
        items.resize(pts.size());
        std::vector<u32> fill(start.begin(), start.end() - 1);
        for (usize i = 0; i < pts.size(); ++i) items[fill[cell_of[i]]++] = u32(i);
    }

    template <class F>
    void query(Vec3 c, float r, F&& f) const {
        if (c.x + r < lo.x || c.y + r < lo.y || c.z + r < lo.z) return;
        const i32 x0 = cell_coord(c.x - r, lo.x, nx), x1 = cell_coord(c.x + r, lo.x, nx);
        const i32 y0 = cell_coord(c.y - r, lo.y, ny), y1 = cell_coord(c.y + r, lo.y, ny);
        const i32 z0 = cell_coord(c.z - r, lo.z, nz), z1 = cell_coord(c.z + r, lo.z, nz);
        for (i32 z = z0; z <= z1; ++z)
            for (i32 y = y0; y <= y1; ++y)
                for (i32 x = x0; x <= x1; ++x) {
                    const usize cell = usize((z * ny + y) * nx + x);
                    for (u32 k = start[cell]; k < start[cell + 1]; ++k) f(items[k]);
                }
    }
};

// ---------------------------------------------------------------------------------------------
// Meshing.

// Root flare and buttresses at the foot of the trunk, lumpy bark on thick limbs.
struct TubeShape {
    bool trunk = false;
    float flare = 0.0f;
    u32 lobes = 5;
    float lobe_phase = 0.0f;
    u32 seed = 0;
};

float ring_radius(const TubeShape& s, Vec3 centre, Vec3 dir, float r) {
    if (r > 0.06f) {
        // Long ridges and burls: noise stretched along the (mostly vertical) bark.
        const Vec3 q = dir * 2.2f + Vec3{centre.x * 0.9f, centre.y * 0.45f, centre.z * 0.9f};
        r *= 1.0f + 0.07f * noise3(q, s.seed) + 0.035f * noise3(q * 2.7f, s.seed + 3);
    }
    if (s.trunk) {
        const float h = std::max(0.0f, centre.y);
        const float az = std::atan2(dir.z, dir.x);
        const float lobe = 0.5f + 0.5f * std::cos(float(s.lobes) * az + s.lobe_phase +
                                                  0.6f * std::sin(2.0f * az + s.lobe_phase));
        r *=
            1.0f + s.flare * std::exp(-h / 0.5f) * (0.35f + 0.9f * lobe * lobe) + 0.12f * std::exp(-h / 1.6f);
    }
    return r;
}

// Generalized cylinder through pts (ring radius rad[i]) with rotation-minimizing frames, `sides`
// vertices per ring; closed by a cone at the end if `tip`. Normals from the faces.
void add_tube(Mesh& m, const std::vector<Vec3>& pts, const std::vector<float>& rad, u32 sides, bool tip,
              const TubeShape& shape) {
    const usize n = pts.size();
    if (n < 2) return;
    const u32 base = m.vertex_count();
    const u32 verts = u32(n) * sides + (tip ? 1u : 0u);
    m.resize_vertices(base + verts);
    Vec3 nrm{}, prev_t{};
    for (usize i = 0; i < n; ++i) {
        const Vec3 a = pts[i == 0 ? 0 : i - 1], b = pts[i + 1 < n ? i + 1 : n - 1];
        const Vec3 t = normalize(b - a);
        if (i == 0) {
            nrm = any_perpendicular(t);
        } else {
            // Parallel transport: rotate the previous normal by the change of tangent.
            nrm = normalize(nrm - t * dot(nrm, t));
        }
        prev_t = t;
        const Vec3 bin = cross(t, nrm);
        for (u32 j = 0; j < sides; ++j) {
            const float th = kTwoPi * float(j) / float(sides);
            const Vec3 dir = nrm * std::cos(th) + bin * std::sin(th);
            const Vec3 p = pts[i] + dir * ring_radius(shape, pts[i], dir, rad[i]);
            const u32 v = base + u32(i) * sides + j;
            m.px[v] = p.x;
            m.py[v] = p.y;
            m.pz[v] = p.z;
            m.nx[v] = m.ny[v] = m.nz[v] = 0.0f;
        }
    }
    const u32 apex = base + u32(n) * sides;
    if (tip) {
        const Vec3 p = pts[n - 1] + prev_t * std::max(rad[n - 1] * 3.0f, 0.02f);
        m.px[apex] = p.x;
        m.py[apex] = p.y;
        m.pz[apex] = p.z;
        m.nx[apex] = m.ny[apex] = m.nz[apex] = 0.0f;
    }
    auto pos = [&](u32 v) { return Vec3{m.px[v], m.py[v], m.pz[v]}; };
    auto tri = [&](u32 a, u32 b, u32 c) {
        const usize f = m.indices.size();
        m.indices.resize(f + 3);
        m.indices[f] = a;
        m.indices[f + 1] = b;
        m.indices[f + 2] = c;
        const Vec3 fn = cross(pos(b) - pos(a), pos(c) - pos(a));
        for (const u32 v : {a, b, c}) {
            m.nx[v] += fn.x;
            m.ny[v] += fn.y;
            m.nz[v] += fn.z;
        }
    };
    for (usize i = 0; i + 1 < n; ++i)
        for (u32 j = 0; j < sides; ++j) {
            const u32 a = base + u32(i) * sides + j, b = base + u32(i) * sides + (j + 1) % sides;
            const u32 c = b + sides, d = a + sides;
            tri(a, b, c);
            tri(a, c, d);
        }
    if (tip)
        for (u32 j = 0; j < sides; ++j)
            tri(base + u32(n - 1) * sides + j, base + u32(n - 1) * sides + (j + 1) % sides, apex);
    for (u32 v = base; v < base + verts; ++v) {
        const Vec3 nv = normalize(Vec3{m.nx[v], m.ny[v], m.nz[v]} + Vec3{0, 1e-12f, 0});
        m.nx[v] = nv.x;
        m.ny[v] = nv.y;
        m.nz[v] = nv.z;
    }
}

// One folded leaf blade from `base` along `d`, upper side towards `up` (both unit, d ⟂ up):
// an elongated hexagon folded into a shallow V along the midrib, the tip curling down.
// Shading normals lean towards `outward` by `bend` so the crown shades as a volume.
void add_leaf(Mesh& m, Mesh& shadow, Vec3 base, Vec3 d, Vec3 up, float len, float wid, float fold, float curl,
              Vec3 outward, float bend) {
    const Vec3 s = cross(d, up);
    const float w = 0.5f * wid;
    const Vec3 b = base;
    const Vec3 l1 = b + d * (0.22f * len) + s * (0.78f * w) + up * (fold * 0.78f * w);
    const Vec3 l2 = b + d * (0.6f * len) + s * w + up * (fold * w) - up * (0.3f * curl * len);
    const Vec3 r1 = b + d * (0.22f * len) - s * (0.78f * w) + up * (fold * 0.78f * w);
    const Vec3 r2 = b + d * (0.6f * len) - s * w + up * (fold * w) - up * (0.3f * curl * len);
    const Vec3 t = b + d * len - up * (curl * len);
    const Vec3 p[6] = {b, l1, l2, t, r2, r1};
    // Upper-side normals of the two halves.
    Vec3 hl = normalize(cross(l2 - b, t - b));
    if (dot(hl, up) < 0.0f) hl = -hl;
    Vec3 hr = normalize(cross(t - b, r2 - b));
    if (dot(hr, up) < 0.0f) hr = -hr;
    const Vec3 o = dot(up, outward) >= 0.0f ? outward : -outward;
    auto bent = [&](Vec3 h) { return normalize(h * (1.0f - bend) + o * bend); };
    const Vec3 nrm[6] = {bent(up), bent(hl), bent(hl), bent(up), bent(hr), bent(hr)};
    const u32 i = m.vertex_count();
    m.resize_vertices(i + 6);
    for (u32 k = 0; k < 6; ++k) {
        m.px[i + k] = p[k].x;
        m.py[i + k] = p[k].y;
        m.pz[i + k] = p[k].z;
        m.nx[i + k] = nrm[k].x;
        m.ny[i + k] = nrm[k].y;
        m.nz[i + k] = nrm[k].z;
    }
    // Fan from the base, wound so the upper side is the front face.
    const u32 fan[4][3] = {{0, 1, 2}, {0, 2, 3}, {0, 3, 4}, {0, 4, 5}};
    for (const auto& f : fan) {
        u32 a = f[0], c1 = f[1], c2 = f[2];
        if (dot(cross(p[c1] - p[a], p[c2] - p[a]), up) < 0.0f) std::swap(c1, c2);
        const usize at = m.indices.size();
        m.indices.resize(at + 3);
        m.indices[at] = i + a;
        m.indices[at + 1] = i + c1;
        m.indices[at + 2] = i + c2;
    }
    // Shadow proxy: one inscribed triangle across the blade, both windings.
    const u32 j = shadow.vertex_count();
    shadow.resize_vertices(j + 3);
    const Vec3 q[3] = {l1, t, r1};
    for (u32 k = 0; k < 3; ++k) {
        shadow.px[j + k] = q[k].x;
        shadow.py[j + k] = q[k].y;
        shadow.pz[j + k] = q[k].z;
        shadow.nx[j + k] = up.x;
        shadow.ny[j + k] = up.y;
        shadow.nz[j + k] = up.z;
    }
    const u32 st[2][3] = {{0, 1, 2}, {0, 2, 1}};
    const usize at = shadow.indices.size();
    shadow.indices.resize(at + 6);
    for (u32 k = 0; k < 2; ++k)
        for (u32 e = 0; e < 3; ++e) shadow.indices[at + k * 3 + e] = j + st[k][e];
}

} // namespace

Tree grow_tree(const TreeParams& P) {
    Rng rng{P.seed * 0x9E3779B97F4A7C15ull + 0x1234567ull};
    const u32 seed = u32(P.seed * 2654435761ull);
    const Envelope env{P, seed};
    const Vec3 up{0, 1, 0};

    // --- Attraction points, denser towards the envelope's surface. ----------------------------
    std::vector<Vec3> attr;
    attr.reserve(P.attractors);
    const float ext = P.crown_radius * (1.0f + 1.5f * P.lobes);
    for (u32 tries = 0; tries < P.attractors * 200 && attr.size() < P.attractors; ++tries) {
        const Vec3 q{rng.range(-ext, ext) + P.crown_offset.x, rng.range(P.crown_base, P.height),
                     rng.range(-ext, ext) + P.crown_offset.z};
        const float rel = env.relative(q);
        if (rel > 1.0f) continue;
        // Gaps and clumps: a few metres of open sky here and there through the crown.
        const float gap = smoothstep(-0.45f, 0.05f, noise3(q * 0.32f, seed + 9));
        const float keep = ((1.0f - P.shell) + P.shell * smoothstep(0.3f, 0.92f, rel)) * gap;
        if (rng.next() > keep) continue;
        attr.push_back(q);
    }
    if (attr.empty()) attr.push_back({P.crown_offset.x, P.height, P.crown_offset.z}); // degenerate envelope
    Grid grid;
    grid.build(attr, P.influence);
    std::vector<u8> alive(attr.size(), 1);
    std::vector<i32> best(attr.size(), -1);
    std::vector<float> best_d2(attr.size(), 1e30f);

    // --- Skeleton. ------------------------------------------------------------------------------
    std::vector<Vec3> pos;
    std::vector<i32> parent;
    std::vector<Vec3> pull;
    std::vector<u32> pulls;
    std::vector<u8> nchild;
    std::vector<Vec3> last_dir;
    auto add_node = [&](Vec3 p, i32 par) {
        pos.push_back(p);
        parent.push_back(par);
        pull.push_back({});
        pulls.push_back(0);
        nchild.push_back(0);
        last_dir.push_back({});
        if (par >= 0) {
            ++nchild[usize(par)];
            last_dir[usize(par)] = normalize(p - pos[usize(par)]);
        }
        return i32(pos.size() - 1);
    };

    // Trunk: straight up with a slight wander towards the crown, ignoring the crown's pull.
    {
        Vec3 p{0, -0.5f, 0};
        i32 prev = add_node(p, -1);
        const float top = std::max(P.crown_base - 0.4f * P.step, P.trunk_height);
        const float wander_a = rng.range(0.0f, kTwoPi);
        while (p.y < top) {
            const float h = p.y / std::max(top, 1.0f);
            Vec3 d = up + P.crown_offset * (0.6f / std::max(P.height, 1.0f)) +
                     Vec3{std::cos(wander_a + 3.0f * h), 0, std::sin(wander_a + 2.3f * h)} * P.trunk_wander;
            p = p + normalize(d) * P.step;
            prev = add_node(p, prev);
        }
    }
    const float infl2 = P.influence * P.influence, kill2 = P.kill * P.kill;
    auto visit = [&](u32 node) {
        const Vec3 np = pos[node];
        grid.query(np, P.influence, [&](u32 a) {
            if (!alive[a]) return;
            const Vec3 d = attr[a] - np;
            const float d2 = dot(d, d);
            if (d2 < kill2) {
                alive[a] = 0;
            } else if (d2 < infl2 && d2 < best_d2[a]) {
                best_d2[a] = d2;
                best[a] = i32(node);
            }
        });
    };
    for (u32 i = 0; i < pos.size(); ++i) visit(i);

    std::vector<u32> fresh;
    for (u32 round = 0; round < 600; ++round) {
        for (usize a = 0; a < attr.size(); ++a) {
            if (!alive[a] || best[a] < 0) continue;
            const usize b = usize(best[a]);
            pull[b] += normalize(attr[a] - pos[b]);
            ++pulls[b];
        }
        fresh.clear();
        const usize count = pos.size();
        for (usize i = 0; i < count; ++i) {
            if (!pulls[i]) continue;
            Vec3 d = normalize(pull[i] + Vec3{0, 1e-6f, 0});
            pull[i] = {};
            pulls[i] = 0;
            // Apical control: shoots keep some of their heading, so branches run straight and
            // fork at acute angles instead of zig-zagging between attraction points.
            if (parent[i] >= 0) d = normalize(d + normalize(pos[i] - pos[usize(parent[i])]) * P.straightness);
            d = normalize(d + up * P.tropism);
            if (P.wobble > 0.0f)
                d = normalize(d +
                              Vec3{rng.range(-1.0f, 1.0f), rng.range(-1.0f, 1.0f), rng.range(-1.0f, 1.0f)} *
                                  P.wobble);
            if (nchild[i] >= 4 || (nchild[i] > 0 && dot(d, last_dir[i]) > 0.97f)) continue;
            fresh.push_back(u32(add_node(pos[i] + d * P.step, i32(i))));
        }
        if (fresh.empty()) break;
        for (const u32 f : fresh) visit(f);
    }

    const usize N = pos.size();
    // Children (CSR); every child was created after its parent.
    std::vector<u32> cstart(N + 1, 0), clist(N);
    for (usize i = 1; i < N; ++i) ++cstart[usize(parent[i]) + 1];
    for (usize i = 0; i < N; ++i) cstart[i + 1] += cstart[i];
    {
        std::vector<u32> fill(cstart.begin(), cstart.end() - 1);
        for (usize i = 1; i < N; ++i) clist[fill[usize(parent[i])]++] = u32(i);
    }
    auto children = [&](usize i) {
        return std::pair<const u32*, const u32*>{&clist[cstart[i]], &clist[cstart[i + 1]]};
    };

    // Pipe model radii and internodes to the nearest tip.
    std::vector<float> rad(N);
    std::vector<u32> to_tip(N, 0);
    u32 tips = 0;
    for (usize k = N; k-- > 0;) {
        auto [c0, c1] = children(k);
        if (c0 == c1) {
            rad[k] = P.tip_radius;
            ++tips;
            continue;
        }
        float sum = 0.0f;
        u32 nearest = ~0u;
        for (const u32* c = c0; c != c1; ++c) {
            sum += std::pow(rad[*c], P.pipe_exponent);
            nearest = std::min(nearest, to_tip[*c] + 1);
        }
        rad[k] = std::pow(sum, 1.0f / P.pipe_exponent);
        to_tip[k] = nearest;
    }

    // Smooth the polyline kinks (keep the root and forks in place).
    for (int pass = 0; pass < 3; ++pass) {
        std::vector<Vec3> next = pos;
        for (usize i = 1; i < N; ++i) {
            auto [c0, c1] = children(i);
            if (c1 - c0 != 1) continue;
            next[i] = pos[i] * 0.5f + (pos[usize(parent[i])] + pos[*c0]) * 0.25f;
        }
        pos.swap(next);
    }

    // --- Wind groups. ---------------------------------------------------------------------------
    // The trunk runs from the root while it does not split into comparable limbs.
    std::vector<u8> is_trunk(N, 0);
    auto main_child = [&](usize i) -> i32 {
        auto [c0, c1] = children(i);
        i32 m = -1;
        for (const u32* c = c0; c != c1; ++c)
            if (m < 0 || rad[*c] > rad[usize(m)]) m = i32(*c);
        return m;
    };
    {
        usize i = 0;
        is_trunk[0] = 1;
        for (;;) {
            const i32 m = main_child(i);
            if (m < 0 || rad[usize(m)] < 0.82f * rad[i]) break;
            i = usize(m);
            is_trunk[i] = 1;
        }
    }
    std::vector<i32> limb_of(N, -1);
    struct Limb {
        Vec3 pivot, dir;
        u32 size = 0;
        Vec3 centroid{};
    };
    std::vector<Limb> limbs;
    for (usize i = 1; i < N; ++i) {
        if (is_trunk[i]) continue;
        const usize par = usize(parent[i]);
        if (is_trunk[par]) {
            limb_of[i] = i32(limbs.size());
            limbs.push_back({pos[par], normalize(pos[i] - pos[par])});
        } else {
            limb_of[i] = limb_of[par];
        }
        Limb& l = limbs[usize(limb_of[i])];
        ++l.size;
        l.centroid += pos[i];
    }
    std::vector<u32> order(limbs.size());
    for (u32 i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](u32 a, u32 b) { return limbs[a].size > limbs[b].size; });
    const u32 big = std::min<u32>(u32(limbs.size()), P.max_groups > 0 ? P.max_groups - 1 : 0);
    std::vector<i32> group_of_limb(limbs.size(), 0);
    for (u32 k = 0; k < big; ++k) group_of_limb[order[k]] = i32(k + 1);
    for (u32 k = big; k < order.size(); ++k) {
        // Small limbs ride with the nearest large one.
        const Limb& l = limbs[order[k]];
        const Vec3 c = l.centroid * (1.0f / float(std::max(l.size, 1u)));
        float bd = 1e30f;
        for (u32 g = 0; g < big; ++g) {
            const Limb& o = limbs[order[g]];
            const Vec3 oc = o.centroid * (1.0f / float(o.size));
            const Vec3 d = oc - c;
            if (dot(d, d) < bd) {
                bd = dot(d, d);
                group_of_limb[order[k]] = i32(g + 1);
            }
        }
    }
    std::vector<u32> group(N, 0);
    for (usize i = 0; i < N; ++i) group[i] = limb_of[i] < 0 ? 0u : u32(group_of_limb[usize(limb_of[i])]);

    Tree tree;
    tree.groups.resize(1 + big);
    for (u32 k = 0; k < big; ++k) {
        TreeGroup& g = tree.groups[k + 1];
        g.pivot = limbs[order[k]].pivot;
        g.dir = limbs[order[k]].dir;
    }
    for (usize i = 0; i < N; ++i) {
        TreeGroup& g = tree.groups[group[i]];
        g.reach = std::max(g.reach, length(pos[i] - g.pivot));
    }

    // --- Bark: one tube per branch chain. ----------------------------------------------------
    // A chain follows the thickest child; the other children start chains of their own at the
    // fork (inside the parent), as does a child that belongs to another wind group.
    std::vector<Vec3> pts;
    std::vector<float> rr;
    std::vector<u32> stack{0};
    const TubeShape plain{false, 0.0f, 5, 0.0f, seed};
    while (!stack.empty()) {
        const u32 first = stack.back();
        stack.pop_back();
        pts.clear();
        rr.clear();
        const bool root_chain = first == 0;
        usize i = first;
        if (!root_chain) {
            pts.push_back(pos[usize(parent[i])]);
            rr.push_back(rad[i]);
        }
        const u32 g = group[i];
        for (;;) {
            pts.push_back(pos[i]);
            rr.push_back(rad[i]);
            const i32 m = main_child(i);
            auto [c0, c1] = children(i);
            for (const u32* c = c0; c != c1; ++c)
                if (i32(*c) != m || group[*c] != g) stack.push_back(*c);
            if (m < 0 || group[usize(m)] != g) break;
            i = usize(m);
        }
        const bool tip = children(i).first == children(i).second;
        const float r0 = rr[root_chain ? 0 : 1];
        const u32 sides = u32(
            std::clamp(float(int(2.6f + 46.0f * r0 * P.sides_scale)), 3.0f, 26.0f * P.sides_scale + 3.0f));
        TubeShape shape = plain;
        if (root_chain) shape = {true, P.flare, 4 + u32(rng.next() * 3.0f), rng.range(0.0f, kTwoPi), seed};
        add_tube(tree.groups[g].bark, pts, rr, std::max(sides, 3u), tip, shape);
    }

    // Surface roots radiating from the foot of the trunk and diving into the soil.
    const float r_trunk = rad[0];
    tree.trunk_radius = r_trunk;
    for (u32 k = 0; k < P.roots; ++k) {
        const float a = kTwoPi * (float(k) + rng.range(-0.3f, 0.3f)) / float(P.roots);
        const float len = r_trunk * rng.range(4.5f, 7.5f);
        pts.clear();
        rr.clear();
        const Vec3 out{std::cos(a), 0, std::sin(a)};
        for (u32 s = 0; s <= 7; ++s) {
            const float t = float(s) / 7.0f;
            const float wob = 0.15f * std::sin(t * 5.0f + a * 3.0f) * t;
            const Vec3 side{-out.z, 0, out.x};
            pts.push_back(out * (r_trunk * 0.3f + len * t) + side * (wob * len * 0.3f) +
                          Vec3{0, r_trunk * 0.55f * (1.0f - t) - 0.25f * t * t - 0.05f, 0});
            rr.push_back(r_trunk * (0.42f * (1.0f - t) + 0.05f) * (1.0f - 0.35f * t));
        }
        add_tube(tree.groups[0].bark, pts, rr,
                 u32(std::clamp(float(int(4.0f + 20.0f * r_trunk * P.sides_scale)), 4.0f, 12.0f)), true,
                 plain);
    }

    // --- Leaves. ------------------------------------------------------------------------------
    const float leaf_r = P.tip_radius * 4.5f;
    u32 leaves = 0;
    auto put_leaf = [&](u32 node, Vec3 at, Vec3 twig, bool cluster) {
        // Blade direction: away from the twig, a little forward and drooping.
        const Vec3 side = any_perpendicular(twig);
        const Vec3 side2 = cross(twig, side);
        const float a = rng.range(0.0f, kTwoPi);
        const Vec3 radial = side * std::cos(a) + side2 * std::sin(a);
        Vec3 d = cluster ? twig * rng.range(0.2f, 1.0f) + radial : twig * rng.range(0.3f, 0.7f) + radial;
        d.y -= rng.range(0.1f, 0.45f);
        d = normalize(d);
        // Upper side faces the light: up and out of the crown, with scatter.
        const Vec3 out = env.outward(at);
        Vec3 u = up * 0.9f + out * 0.7f +
                 Vec3{rng.range(-0.6f, 0.6f), rng.range(-0.3f, 0.5f), rng.range(-0.6f, 0.6f)};
        u = u - d * dot(u, d);
        if (dot(u, u) < 1e-6f) u = any_perpendicular(d);
        u = normalize(u);
        const float s = rng.range(0.75f, 1.25f);
        const float petiole = P.leaf_length * rng.range(0.12f, 0.3f);
        // Shade leaves inside the crown are darker; sun leaves on the outside paler.
        const float outer = std::clamp(env.relative(at), 0.0f, 1.0f);
        const float pick = rng.next();
        const u32 kind = pick < 0.55f - 0.35f * outer ? 0u : (pick < 0.9f - 0.2f * outer ? 1u : 2u);
        TreeGroup& g = tree.groups[group[node]];
        add_leaf(g.leaves[kind], g.leaf_shadow[kind], at + d * petiole, d, u, P.leaf_length * s,
                 P.leaf_width * s, P.leaf_fold * rng.range(0.5f, 1.3f), rng.range(0.05f, 0.25f), out,
                 P.normal_bend);
        ++leaves;
    };
    for (usize i = 1; i < N; ++i) {
        if (to_tip[i] > P.leaf_depth || rad[i] > leaf_r) continue;
        const Vec3 pp = pos[usize(parent[i])];
        const Vec3 seg = pos[i] - pp;
        const Vec3 twig = normalize(seg);
        auto [c0, c1] = children(i);
        if (c0 == c1)
            for (u32 k = 0; k < P.tip_leaves; ++k)
                put_leaf(u32(i), pos[i] - twig * (rng.next() * 0.25f * P.step), twig, true);
        for (u32 k = 0; k < P.side_leaves; ++k) {
            const float t = (float(k) + rng.range(0.2f, 0.8f)) / float(P.side_leaves);
            put_leaf(u32(i), pp + seg * t, twig, false);
        }
    }

    tree.nodes = u32(N);
    tree.tips = tips;
    tree.leaves = leaves;
    return tree;
}

void merge_tree(const Tree& tree, Vec3 at, float yaw, Mesh& bark, std::array<Mesh, kTreeLeafKinds>& leaves,
                std::array<Mesh, kTreeLeafKinds>& leaf_shadow) {
    const Mat4 xf = translate(at) * rotate_y(yaw);
    for (const TreeGroup& g : tree.groups) {
        append_mesh(bark, g.bark, xf);
        for (u32 k = 0; k < kTreeLeafKinds; ++k) {
            append_mesh(leaves[k], g.leaves[k], xf);
            append_mesh(leaf_shadow[k], g.leaf_shadow[k], xf);
        }
    }
}

} // namespace tw::demo
