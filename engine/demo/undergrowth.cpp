#include "demo/undergrowth.hpp"

#include "demo/geometry.hpp"
#include "demo/procedural.hpp"

#include <algorithm>
#include <cmath>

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

// Smooth 3D noise in [-1, 1] from the 2D fbm of two planes (construction time only).
float noise3(Vec3 p, u32 seed) {
    return 0.5f * (fbm(p.x + 0.37f * p.y, p.z, 3, seed) + fbm(p.y, p.x - 0.53f * p.z, 3, seed + 101u));
}

} // namespace

Mesh make_boulder(u64 seed, float radius, bool smooth) {
    const u32 rings = smooth ? 30 : 14, segs = smooth ? 44 : 20;
    Mesh m = make_uv_sphere(1.0f, rings, segs);
    const u32 s = u32(seed * 2654435761ull);
    Rng rng{seed * 0x9e3779b97f4a7c15ull + 11u};
    // Granite blocks weather from cuboids into rounded loaves: stretch along a random horizontal
    // axis, then push the shape towards a rounded box (superellipsoid) before the swells.
    const float stretch = smooth ? rng.range(1.15f, 1.6f) : 1.0f;
    const float squash = smooth ? rng.range(0.72f, 0.9f) : 0.72f;
    for (u32 v = 0; v < m.vertex_count(); ++v) {
        Vec3 d{m.px[v], m.py[v], m.pz[v]};
        float bump;
        if (smooth) {
            // Rounded box: |x|^4 + |y|^4 + |z|^4 = 1 along the direction d.
            const float q = std::pow(d.x * d.x * d.x * d.x + d.y * d.y * d.y * d.y + d.z * d.z * d.z * d.z, -0.25f);
            d = d * (0.45f + 0.55f * q);
            bump = 0.12f * noise3(d * 0.9f, s) + 0.035f * noise3(d * 3.0f, s + 7u) + 0.01f * noise3(d * 9.0f, s + 9u);
        } else {
            bump = 0.22f * noise3(d * 1.3f, s) + 0.07f * noise3(d * 4.0f, s + 7u);
        }
        const Vec3 p = d * (radius * (1.0f + bump));
        m.px[v] = p.x * stretch;
        // Squashed, resting with its lower part sunk (deeper for the big blocks).
        m.py[v] = p.y * squash + radius * (smooth ? 0.3f : 0.25f);
        m.pz[v] = p.z;
    }
    for (u32 v = 0; v < m.vertex_count(); ++v) m.nx[v] = m.ny[v] = m.nz[v] = 0.0f;
    for (usize t = 0; t < m.indices.size(); t += 3) {
        const u32 a = m.indices[t], b = m.indices[t + 1], c = m.indices[t + 2];
        const Vec3 pa{m.px[a], m.py[a], m.pz[a]}, pb{m.px[b], m.py[b], m.pz[b]}, pc{m.px[c], m.py[c], m.pz[c]};
        const Vec3 fn = cross(pb - pa, pc - pa); // area-weighted
        for (const u32 k : {a, b, c}) {
            m.nx[k] += fn.x;
            m.ny[k] += fn.y;
            m.nz[k] += fn.z;
        }
    }
    for (u32 v = 0; v < m.vertex_count(); ++v) {
        const Vec3 n = normalize(Vec3{m.nx[v], m.ny[v], m.nz[v]});
        m.nx[v] = n.x;
        m.ny[v] = n.y;
        m.nz[v] = n.z;
    }
    return m;
}

Mesh make_log(u64 seed, float length, float radius) {
    Rng rng{seed * 0x9e3779b97f4a7c15ull + 3u};
    Mesh m;
    // The trunk, capped at both ends: a cylinder along +y turned onto +x.
    const Mat4 along_x = rotate_z(-0.5f * kPi);
    append_mesh(m, make_cylinder(radius, radius * rng.range(0.6f, 0.8f), length, 12, true), along_x);
    // Snapped-off branches, mostly on the upper side (the lower ones broke as it fell).
    const u32 stubs = 2 + u32(rng.next() * 4.0f);
    for (u32 k = 0; k < stubs; ++k) {
        const float x = rng.range(0.2f, 0.9f) * length;
        const float a = rng.range(-1.2f, 1.2f) + (rng.next() < 0.5f ? 0.0f : kPi);
        const Vec3 out = normalize(Vec3{rng.range(0.2f, 0.6f), std::cos(a) + 0.6f, std::sin(a)});
        const float r = radius * (1.0f - 0.35f * x / length);
        const Vec3 base{x, 0.0f, 0.0f};
        add_limb(m, base + out * (0.5f * r), base + out * (r + rng.range(0.15f, 0.7f)), 0.25f * r, 0.12f * r, 5);
    }
    return m;
}

Mesh fern_frond(u64 seed) {
    Rng rng{seed * 0x9e3779b97f4a7c15ull + 5u};
    Mesh m;
    const Vec3 up{0, 1, 0};
    // Rachis: a thin strip.
    demo::add_quad(m, {0.0f, 0.0f, -0.006f}, {1.0f, 0.0f, -0.002f}, {1.0f, 0.0f, 0.002f}, {0.0f, 0.0f, 0.006f}, up);
    // Pinnae in pairs from 8% to the tip, longest a third of the way out.
    const u32 pairs = 22;
    for (u32 i = 0; i < pairs; ++i) {
        const float t = 0.08f + 0.9f * (float(i) + 0.5f) / float(pairs);
        const float len = 0.24f * std::sin(kPi * std::pow(std::min(t * 1.15f, 1.0f), 0.75f)) + 0.015f;
        const float wid = 0.022f + 0.018f * (1.0f - t);
        for (const float side : {1.0f, -1.0f}) {
            const Vec3 root{t, 0.0f, side * 0.004f};
            const Vec3 dir = normalize(Vec3{0.45f + 0.15f * t, 0.0f, side});
            const Vec3 across = normalize(cross(up, dir));
            // A lobed leaf: along the pinna the width swells and pinches in rounded lobes (the
            // pinnules) and tapers to the tip.
            const u32 lobes = 6, steps = lobes * 5;
            const float jitter = 0.9f + 0.2f * rng.next();
            Vec3 prev_l = root, prev_r = root;
            for (u32 k = 1; k <= steps; ++k) {
                const float s = float(k) / float(steps);
                const float lobe = 0.85f + 0.15f * std::cos(kTwoPi * float(lobes) * s);
                const float w = wid * lobe * (1.0f - 0.85f * s) * jitter;
                const Vec3 c = root + dir * (len * s);
                const Vec3 l = c + across * w, r = c - across * w;
                demo::add_quad(m, prev_l, l, r, prev_r, up);
                prev_l = l;
                prev_r = r;
            }
        }
    }
    return m;
}

Mesh make_fern(u64 seed, u32 fronds, float size, const float rect[4]) {
    Rng rng{seed * 0x9e3779b97f4a7c15ull + 9u};
    Mesh m;
    m.enable_uv();
    const float a0 = rng.range(0.0f, kTwoPi);
    for (u32 f = 0; f < fronds; ++f) {
        const float a = a0 + kTwoPi * (float(f) + rng.range(-0.3f, 0.3f)) / float(fronds);
        const Vec3 out{std::cos(a), 0.0f, std::sin(a)};
        const Vec3 side = normalize(cross(Vec3{0, 1, 0}, out)) * -1.0f; // the picture's +z, seen from above
        const float len = size * rng.range(0.75f, 1.1f);
        // The arch: rising steeply, levelling out, the tip drooping.
        const float rise = rng.range(0.9f, 1.3f);
        Vec3 p[4];
        float u[4];
        for (u32 k = 0; k < 4; ++k) {
            const float t = float(k) / 3.0f;
            const float horiz = len * (0.15f + 0.85f * t) * t;
            const float h = len * (0.8f * std::sin(kPi * 0.62f * t * rise) - 0.3f * t * t * t);
            p[k] = out * horiz + Vec3{0.0f, h, 0.0f};
            u[k] = rect[0] + (rect[2] - rect[0]) * ((0.05f + t) / 1.1f);
        }
        // Each segment: a card across the frond, half-width as in the picture (0.275 of length).
        const float hw = 0.275f * len;
        for (u32 k = 0; k < 3; ++k) {
            const Vec3 d = normalize(p[k + 1] - p[k]);
            const Vec3 n = normalize(cross(side, d)) * -1.0f;
            const Vec3 nn = n.y < 0.0f ? -n : n;
            const u32 i0 = m.vertex_count();
            const Vec3 q[4] = {p[k] - side * hw, p[k + 1] - side * hw, p[k + 1] + side * hw, p[k] + side * hw};
            const float uu[4] = {u[k], u[k + 1], u[k + 1], u[k]};
            const float vv[4] = {rect[1], rect[1], rect[3], rect[3]};
            for (u32 j = 0; j < 4; ++j) {
                push_vertex(m, q[j], nn);
                m.set_uv(i0 + j, uu[j], vv[j]);
            }
            push_tri(m, i0, i0 + 1, i0 + 2);
            push_tri(m, i0, i0 + 2, i0 + 3);
        }
    }
    return m;
}

} // namespace tw::demo
