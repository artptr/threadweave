#include "demo/fir_gen.hpp"

#include "core/assert.hpp"
#include "demo/geometry.hpp"
#include "demo/procedural.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace tw::demo {

namespace {

u32 push_vertex(Mesh& m, Vec3 p, Vec3 n) {
    const u32 i = m.vertex_count();
    m.resize_vertices(i + 1);
    m.set_vertex(i, p, n);
    return i;
}

void push_tri(Mesh& m, u32 a, u32 b, u32 c) {
    const usize at = m.indices.size();
    m.indices.resize(at + 3);
    m.indices[at] = a;
    m.indices[at + 1] = b;
    m.indices[at + 2] = c;
}

// Tube through pts with ring radii rad, `sides` vertices per ring, frames from a fixed reference
// (fine for the near-vertical trunk). Closed by a point at the end.
void add_trunk(Mesh& m, const std::vector<Vec3>& pts, const std::vector<float>& rad, u32 sides) {
    const u32 first = m.vertex_count();
    for (usize i = 0; i < pts.size(); ++i) {
        const Vec3 d = normalize(i + 1 < pts.size() ? pts[i + 1] - pts[i] : pts[i] - pts[i - 1]);
        const Vec3 x = normalize(cross(d, Vec3{0, 0, 1}));
        const Vec3 z = cross(x, d);
        for (u32 s = 0; s < sides; ++s) {
            const float a = kTwoPi * float(s) / float(sides);
            const Vec3 n = x * std::cos(a) + z * std::sin(a);
            push_vertex(m, pts[i] + n * rad[i], n);
        }
    }
    for (u32 i = 0; i + 1 < u32(pts.size()); ++i)
        for (u32 s = 0; s < sides; ++s) {
            const u32 a = first + i * sides + s, b = first + i * sides + (s + 1) % sides;
            const u32 c = a + sides, d = b + sides;
            push_tri(m, a, c, b); // counter-clockwise seen from outside
            push_tri(m, b, c, d);
        }
    const u32 tip = push_vertex(m, pts.back() + normalize(pts.back() - pts[pts.size() - 2]) * 0.05f, {0, 1, 0});
    const u32 last = first + u32(pts.size() - 1) * sides;
    for (u32 s = 0; s < sides; ++s) push_tri(m, last + s, tip, last + (s + 1) % sides);
}

// Needles around a shoot from `base` along `d` (unit, `up` ⟂ d its upper side), `len` long,
// `per_step` of them every `step` in a spiral (golden-angle turns), leaving the twig forwards at
// ~50 degrees, `nl` long. Each is a flat ribbon of two triangles, `width` wide at the twig and a
// third of that at its blunt tip, turned to face away from the twig. Needles below the twig turn
// sideways and up, as on a spruce, so the underside is thin and the top bristles. They shorten
// towards the shoot's tip. Shading normals point away from the twig and lean towards `outward`.
void add_needles(Mesh& m, Vec3 base, Vec3 d, Vec3 up, float len, float nl, float step, u32 per_step,
                 float width, Vec3 outward, float bend) {
    const Vec3 s = cross(d, up);
    const Vec3 o = dot(up, outward) >= 0.0f ? outward : -outward;
    u32 k = 0;
    for (float t = 0.0f; t < len - 0.3f * step; t += step, ++k) {
        const float u = t / len;
        const float taper = (1.0f - 0.45f * smoothstep(0.6f, 1.0f, u)) * nl;
        for (u32 j = 0; j < per_step; ++j) {
            const float phi = 2.39996f * float(k) + kTwoPi * float(j) / float(per_step);
            Vec3 r = up * std::cos(phi) + s * std::sin(phi);
            if (dot(r, up) < 0.0f) r = normalize(r + up * (-1.2f * dot(r, up) + 0.2f));
            const Vec3 dir = normalize(d * 0.65f + r * 0.76f);
            const Vec3 face = normalize(r + up * 0.6f);
            // Across the needle, in the plane facing away from the twig.
            Vec3 across = cross(dir, face);
            const float l2 = dot(across, across);
            across = l2 > 1e-8f ? across * (0.5f / std::sqrt(l2)) : s * 0.5f;
            const Vec3 root = base + d * (t + step * float(j) / float(per_step)) + r * 0.003f;
            const Vec3 tip = root + dir * taper;
            const Vec3 wb = across * width, wt = across * (0.35f * width);
            const Vec3 n = normalize(face * (1.0f - bend) + o * bend);
            const u32 i = m.vertex_count();
            push_vertex(m, root - wb, n);
            push_vertex(m, root + wb, n);
            push_vertex(m, tip + wt, n);
            push_vertex(m, tip - wt, n);
            push_tri(m, i, i + 1, i + 2);
            push_tri(m, i, i + 2, i + 3);
        }
    }
}

// A card standing in for a shoot (and what it carries): from `base` along `d`, `len` long and
// `wid` wide, lying roughly flat (`up` its upper side), folded into a roof: the edges hang below
// the midrib. 4 triangles; shading normals lean towards `outward`.
void add_card(Mesh& m, Vec3 base, Vec3 d, Vec3 up, float len, float wid, Vec3 outward, float bend) {
    const Vec3 s = cross(d, up);
    const float w = 0.5f * wid, roof = 0.35f * w;
    auto edge = [&](float t, float side) { return base + d * (t * len) + s * (side * w) - up * roof; };
    const Vec3 o = dot(up, outward) >= 0.0f ? outward : -outward;
    auto bent = [&](Vec3 h) { return normalize(h * (1.0f - bend) + o * bend); };
    const u32 i0 = m.vertex_count();
    const Vec3 p[5] = {base, base + d * (0.5f * len), base + d * len, edge(0.45f, 1.0f), edge(0.45f, -1.0f)};
    const Vec3 nm = bent(up);
    const Vec3 n[5] = {nm, nm, nm, bent(normalize(up + s * 0.35f)), bent(normalize(up - s * 0.35f))};
    for (u32 k = 0; k < 5; ++k) push_vertex(m, p[k], n[k]);
    const u32 tris[4][3] = {{0, 3, 1}, {1, 3, 2}, {0, 1, 4}, {1, 2, 4}};
    for (const auto& t : tris) {
        u32 a = t[0], b = t[1], c = t[2];
        if (dot(cross(p[b] - p[a], p[c] - p[a]), up) < 0.0f) std::swap(b, c);
        push_tri(m, i0 + a, i0 + b, i0 + c);
    }
}

// A cutout card showing a baked shoot picture (ShootPictures layout): from `base` along `d`,
// `len` long, lying in the plane of d and cross(d, up), front face towards `up`. 2 triangles.
void add_picture_card(Mesh& m, Vec3 base, Vec3 d, Vec3 up, float len, const float rect[4], Vec3 outward,
                      float bend) {
    const Vec3 s = cross(d, up);
    const Vec3 o = dot(up, outward) >= 0.0f ? outward : -outward;
    const Vec3 n = normalize(up * (1.0f - bend) + o * bend);
    const Vec3 b0 = base - d * (kCardBack * len), b1 = base + d * (kCardFront * len);
    const float hw = kCardHalfWidth * len;
    // u along d; v from the shoot's left (-s, seen from above) to its right (+s).
    const Vec3 p[4] = {b0 - s * hw, b1 - s * hw, b1 + s * hw, b0 + s * hw};
    const float u[4] = {rect[0], rect[2], rect[2], rect[0]}, v[4] = {rect[1], rect[1], rect[3], rect[3]};
    const u32 i0 = m.vertex_count();
    for (u32 k = 0; k < 4; ++k) {
        push_vertex(m, p[k], n);
        m.set_uv(i0 + k, u[k], v[k]);
    }
    // Counter-clockwise seen from +up.
    const bool ccw = dot(cross(p[1] - p[0], p[2] - p[0]), up) > 0.0f;
    if (ccw) {
        push_tri(m, i0, i0 + 1, i0 + 2);
        push_tri(m, i0, i0 + 2, i0 + 3);
    } else {
        push_tri(m, i0, i0 + 2, i0 + 1);
        push_tri(m, i0, i0 + 3, i0 + 2);
    }
}

// Shadow proxy of a shoot with its needles: one triangle inside its outline, both windings.
void add_shoot_shadow(Mesh& shadow, Vec3 base, Vec3 d, Vec3 up, float len, float wid) {
    const Vec3 s = cross(d, up);
    const float w = 0.35f * wid;
    const Vec3 q[3] = {base + d * (0.1f * len), base + d * (0.6f * len) + s * w,
                       base + d * (0.6f * len) - s * w};
    const u32 j = shadow.vertex_count();
    for (const Vec3& v : q) push_vertex(shadow, v, up);
    push_tri(shadow, j, j + 1, j + 2);
    push_tri(shadow, j, j + 2, j + 1);
}

} // namespace

Fir grow_fir(const FirParams& P) {
    Fir fir;
    Rng rng{P.seed * 0x9e3779b97f4a7c15ull + 0x1234ull};
    const float H = P.height;

    // --- Trunk: nearly straight, tapering to the spire; flared at the foot. -------------------
    std::vector<Vec3> tp;
    std::vector<float> tr;
    const u32 rings = std::max(6u, u32(H / 1.2f));
    Vec3 lean{rng.range(-0.01f, 0.01f), 1.0f, rng.range(-0.01f, 0.01f)};
    for (u32 i = 0; i <= rings; ++i) {
        const float u = float(i) / float(rings);
        const float y = H * u;
        const float wander = 0.06f * std::sin(y * 0.7f + float(P.seed));
        tp.push_back({lean.x * y + wander, y, lean.z * y + 0.6f * wander});
        const float flare = 1.0f + 0.45f * std::exp(-y * 3.0f);
        tr.push_back(std::max(0.015f, P.trunk_radius * (1.0f - 0.97f * u)) * flare);
    }
    tp.front().y = -0.3f; // into the ground
    auto trunk_at = [&](float y) {
        const float f = std::clamp(y / H, 0.0f, 1.0f) * float(rings);
        const u32 i = std::min(u32(f), rings - 1);
        const float t = f - float(i);
        return std::pair<Vec3, float>{tp[i] + (tp[i + 1] - tp[i]) * t, tr[i] + (tr[i + 1] - tr[i]) * t};
    };
    add_trunk(fir.bark, tp, tr, P.trunk_sides);

    // --- Dead twigs below the crown. -----------------------------------------------------------
    if (P.dead_twigs)
        for (float y = 1.6f; y < P.crown_base; y += rng.range(0.45f, 1.2f)) {
            const auto [c, r] = trunk_at(y);
            const float a = rng.range(0.0f, kTwoPi);
            const Vec3 d = normalize(Vec3{std::cos(a), rng.range(-0.35f, 0.05f), std::sin(a)});
            const float len = rng.range(0.25f, 0.9f);
            add_limb(fir.bark, c, c + d * (r + len), 0.014f, 0.004f, 3);
        }

    // --- Whorls. ---------------------------------------------------------------------------------
    // Every random draw below happens at every detail level, so the levels share one skeleton
    // and differ only in what they emit for it.
    const float span = H - P.crown_base;
    const float nl = P.needle_length;
    auto spray_kind = [&](float along, float u) { // along the branch 0..1, u: 0 at the top
        const float outer = std::clamp(along + 0.35f * (1.0f - u), 0.0f, 1.2f);
        const float pick = rng.next();
        return pick < 0.65f - 0.45f * outer ? 0u : (pick < 0.92f - 0.3f * outer ? 1u : 2u);
    };
    // Upper side of a shoot along d: towards the sky, rolled a little at random.
    auto shoot_up = [&](Vec3 d) {
        Vec3 up = Vec3{0, 1, 0} - d * d.y;
        up = dot(up, up) < 1e-4f ? Vec3{1, 0, 0} : normalize(up);
        return normalize(up + cross(d, up) * rng.range(-0.3f, 0.3f));
    };
    TW_CHECK(P.detail != 1 || P.pictures != nullptr);
    if (P.detail == 1)
        for (Mesh& m : fir.needles) m.enable_uv();
    // A shoot that carries needles itself: needles (detail 0), its picture, or a card as wide as
    // they reach.
    auto put_shoot = [&](Vec3 at, Vec3 d, Vec3 up, float len, Vec3 outward, u32 kind) {
        if (P.detail == 0)
            add_needles(fir.needles[kind], at, d, up, len, nl, P.needle_step, P.needles_per_step, P.needle_width, outward,
                        P.normal_bend);
        else if (P.detail == 1)
            add_picture_card(fir.needles[kind], at, d, up, len, P.pictures->plain_rect, outward, P.normal_bend);
        else
            add_card(fir.needles[kind], at, d, up, len, 1.6f * nl, outward, P.normal_bend);
        add_shoot_shadow(fir.needle_shadow[kind], at, d, up, len, 1.6f * nl);
        ++fir.sprays;
    };

    struct SubShoot {
        Vec3 at, d, up;
        float len;
        u32 kind;
    };
    std::vector<SubShoot> subs;
    for (float y = P.crown_base; y < H - 0.3f; y += P.whorl_step * rng.range(0.8f, 1.2f)) {
        const float u = (H - y) / span; // 0 at the top, 1 at the crown base
        // Narrow cone, a touch convex; the lowest whorls die back in the shade.
        const float reach = P.crown_radius * std::pow(std::clamp(u, 0.0f, 1.0f), 0.85f) *
                            (1.0f - 0.25f * smoothstep(0.85f, 1.0f, u));
        const u32 nb = P.whorl_branches - (rng.next() < 0.3f ? 1u : 0u);
        const float a0 = rng.range(0.0f, kTwoPi);
        const auto [centre, trunk_r] = trunk_at(y);
        for (u32 b = 0; b < nb; ++b) {
            const float a = a0 + kTwoPi * (float(b) + rng.range(-0.25f, 0.25f)) / float(nb);
            const float L = std::max(0.25f, reach * rng.range(0.8f, 1.1f));
            const Vec3 radial{std::cos(a), 0.0f, std::sin(a)};
            // Pitch: rising near the top, falling below; the branch then sags along its length
            // and turns its tip up.
            const float pitch0 = 0.55f * (1.0f - u) - 0.12f * u + rng.range(-0.08f, 0.08f);
            const u32 segs = 5;
            std::vector<Vec3> bp{centre + radial * (trunk_r * 0.5f)};
            std::vector<Vec3> bd;
            for (u32 s = 0; s < segs; ++s) {
                const float t = (float(s) + 0.5f) / float(segs);
                const float pitch = pitch0 - P.droop * u * t * t + 0.35f * smoothstep(0.7f, 1.0f, t) * u;
                const Vec3 d = normalize(radial * std::cos(pitch) + Vec3{0, std::sin(pitch), 0});
                bd.push_back(d);
                bp.push_back(bp.back() + d * (L / float(segs)));
            }
            ++fir.branches;
            if (P.branch_sides > 0) {
                const float r0 = std::min(trunk_r * 0.5f, 0.008f + 0.012f * L);
                for (u32 s = 0; s < segs; ++s) {
                    const float ra = r0 * (1.0f - 0.8f * float(s) / float(segs));
                    const float rb = r0 * (1.0f - 0.8f * float(s + 1) / float(segs));
                    add_limb(fir.bark, bp[s], bp[s + 1], ra, rb, P.branch_sides);
                }
            }
            const Vec3 outward = normalize(radial + Vec3{0, 0.35f, 0});
            // Side shoots (second order) in pairs, shorter towards the branch tip; each carries
            // pairs of third-order shoots, spread in its plane like the barbs of a feather.
            for (float s = 0.12f * L; s < L - 0.1f; s += P.shoot_step * rng.range(0.8f, 1.2f)) {
                const float t = s / L;
                const u32 seg = std::min(segs - 1, u32(t * float(segs)));
                const Vec3 d = bd[seg];
                const Vec3 at = bp[seg] + d * (s - float(seg) * L / float(segs));
                const Vec3 side = normalize(cross(Vec3{0, 1, 0}, d) + Vec3{0, 0.001f, 0});
                const float len = std::min(0.75f, 0.14f + 0.45f * (L - s)) * rng.range(0.75f, 1.15f);
                for (float sign : {1.0f, -1.0f}) {
                    const Vec3 sd = normalize(d * 0.75f + side * (sign * 0.66f) + Vec3{0, -0.12f * u, 0});
                    const Vec3 sup = shoot_up(sd);
                    const Vec3 sside = cross(sd, sup);
                    const u32 kind = spray_kind(t, u);
                    subs.clear();
                    float spread = 0.0f; // how far the third-order shoots reach sideways
                    for (float s2 = 0.15f * len; s2 < len - 0.05f; s2 += P.sub_step * rng.range(0.8f, 1.2f)) {
                        const float l2 = std::min(0.24f, 0.06f + 0.4f * (len - s2)) * rng.range(0.75f, 1.15f);
                        for (float sign2 : {1.0f, -1.0f}) {
                            const Vec3 d2 = normalize(sd * 0.7f + sside * (sign2 * 0.7f) + sup * 0.12f);
                            const Vec3 up2 = shoot_up(d2);
                            const u32 kind2 = spray_kind(t + 0.3f * s2 / len, u);
                            subs.push_back({at + sd * s2, d2, up2, l2, kind2});
                            spread = std::max(spread, 0.7f * l2);
                        }
                    }
                    if (P.detail == 0) {
                        put_shoot(at, sd, sup, len, outward, kind);
                        for (const SubShoot& q : subs) put_shoot(q.at, q.d, q.up, q.len, outward, q.kind);
                        add_limb(fir.bark, at, at + sd * (0.85f * len), 0.006f, 0.0025f, 3);
                    } else if (P.detail == 1) { // the picture of the nearest length, scaled to fit
                        const ShootPictures& pics = *P.pictures;
                        u32 v = 0;
                        for (u32 k = 1; k < ShootPictures::kVariants; ++k)
                            if (std::fabs(pics.length[k] - len) < std::fabs(pics.length[v] - len)) v = k;
                        add_picture_card(fir.needles[kind], at, sd, sup, len, pics.rect[v], outward, P.normal_bend);
                        add_shoot_shadow(fir.needle_shadow[kind], at, sd, sup, len, 2.0f * spread + nl);
                        ++fir.sprays;
                    } else { // one card for the shoot and everything on it
                        const float wid = std::max(1.6f * nl, 2.0f * spread + nl) * P.card_scale;
                        add_card(fir.needles[kind], at, sd, sup, len, wid, outward, P.normal_bend);
                        add_shoot_shadow(fir.needle_shadow[kind], at, sd, sup, len, wid);
                        ++fir.sprays;
                    }
                }
            }
            // Needles along the branch itself, beyond its bare, shaded inner part, and its tip.
            for (u32 sg = 1; sg < segs; ++sg) {
                const Vec3 up = shoot_up(bd[sg]);
                put_shoot(bp[sg], bd[sg], up, 1.05f * L / float(segs), outward,
                          spray_kind((float(sg) + 0.5f) / float(segs), u));
            }
            const float lead = std::min(0.5f, 0.2f + 0.2f * L);
            const Vec3 up = shoot_up(bd[segs - 1]);
            put_shoot(bp[segs] - bd[segs - 1] * (0.6f * lead), bd[segs - 1], up, lead, outward, spray_kind(1.0f, u));
        }
    }
    // The spire: the leader with a few shoots around it.
    for (u32 k = 0; k < 5; ++k) {
        const float a = kTwoPi * float(k) / 5.0f + rng.range(-0.3f, 0.3f);
        const auto [c, r] = trunk_at(H - 0.9f + 0.15f * float(k));
        const Vec3 d = normalize(Vec3{0.45f * std::cos(a), 1.0f, 0.45f * std::sin(a)});
        put_shoot(c, d, shoot_up(d), 0.5f, normalize(Vec3{std::cos(a), 1.0f, std::sin(a)}), 2u);
    }
    return fir;
}

Mesh side_shoot_needles(const FirParams& P, float len, u64 seed, bool plain) {
    Rng rng{seed * 0x9e3779b97f4a7c15ull + 0x77ull};
    Mesh m;
    const Vec3 sd{1, 0, 0}, sup{0, 1, 0}, sside = cross(sd, sup);
    const float nl = P.needle_length;
    auto shoot_up = [&](Vec3 d) {
        Vec3 up = Vec3{0, 1, 0} - d * d.y;
        up = normalize(up);
        return normalize(up + cross(d, up) * rng.range(-0.3f, 0.3f));
    };
    add_needles(m, {0, 0, 0}, sd, sup, len, nl, P.needle_step, P.needles_per_step, P.needle_width, sup,
                P.normal_bend);
    if (plain) return m;
    // The same third-order shoots as grow_fir's.
    for (float s2 = 0.15f * len; s2 < len - 0.05f; s2 += P.sub_step * rng.range(0.8f, 1.2f)) {
        const float l2 = std::min(0.24f, 0.06f + 0.4f * (len - s2)) * rng.range(0.75f, 1.15f);
        for (float sign2 : {1.0f, -1.0f}) {
            const Vec3 d2 = normalize(sd * 0.7f + sside * (sign2 * 0.7f) + sup * 0.12f);
            add_needles(m, sd * s2, d2, shoot_up(d2), l2, nl, P.needle_step, P.needles_per_step, P.needle_width,
                        sup, P.normal_bend);
        }
    }
    return m;
}

} // namespace tw::demo
