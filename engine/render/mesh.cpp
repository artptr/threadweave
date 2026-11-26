#include "render/mesh.hpp"

#include "core/assert.hpp"
#include "math/vec.hpp"

namespace tw {

void Mesh::resize_vertices(u32 n) {
    px.resize(n); py.resize(n); pz.resize(n);
    nx.resize(n); ny.resize(n); nz.resize(n);
}

namespace {

Vec3 knot_point(float t, int p, int q, float radius) {
    const float r = radius * (2.0f + std::cos(float(q) * t)) / 3.0f;
    return {r * std::cos(float(p) * t), radius * std::sin(float(q) * t) / 3.0f, r * std::sin(float(p) * t)};
}

} // namespace

Mesh make_torus_knot(int p, int q, float radius, float tube_radius, u32 segments, u32 sides) {
    TW_CHECK(segments >= 3 && sides >= 3);
    Mesh m;
    m.resize_vertices(segments * sides);
    m.indices.resize(usize(segments) * sides * 6);

    const float dt = 2.0f * kPi / float(segments);
    for (u32 s = 0; s < segments; ++s) {
        const float t = float(s) * dt;
        const Vec3 c = knot_point(t, p, q, radius);
        const Vec3 tangent = normalize(knot_point(t + 0.01f, p, q, radius) - knot_point(t - 0.01f, p, q, radius));
        // Frame from the curve's second difference: stable for torus knots (never straight).
        const Vec3 accel = knot_point(t + 0.01f, p, q, radius) + knot_point(t - 0.01f, p, q, radius) - c * 2.0f;
        const Vec3 normal = normalize(accel - tangent * dot(accel, tangent));
        const Vec3 binormal = cross(tangent, normal);
        for (u32 k = 0; k < sides; ++k) {
            const float a = float(k) / float(sides) * 2.0f * kPi;
            const Vec3 dir = normal * std::cos(a) + binormal * std::sin(a);
            const Vec3 pos = c + dir * tube_radius;
            const u32 v = s * sides + k;
            m.px[v] = pos.x; m.py[v] = pos.y; m.pz[v] = pos.z;
            m.nx[v] = dir.x; m.ny[v] = dir.y; m.nz[v] = dir.z;
        }
    }

    u32* idx = m.indices.data();
    for (u32 s = 0; s < segments; ++s) {
        const u32 s1 = (s + 1) % segments;
        for (u32 k = 0; k < sides; ++k) {
            const u32 k1 = (k + 1) % sides;
            const u32 a = s * sides + k, b = s1 * sides + k, c = s1 * sides + k1, d = s * sides + k1;
            // CCW seen from outside the tube (normal = dir).
            *idx++ = a; *idx++ = c; *idx++ = b;
            *idx++ = a; *idx++ = d; *idx++ = c;
        }
    }
    return m;
}

Mesh make_ground_plane(float half_extent, u32 cells) {
    TW_CHECK(cells >= 1);
    const u32 n = cells + 1;
    Mesh m;
    m.resize_vertices(n * n);
    m.indices.resize(usize(cells) * cells * 6);
    for (u32 z = 0; z < n; ++z)
        for (u32 x = 0; x < n; ++x) {
            const u32 v = z * n + x;
            m.px[v] = -half_extent + 2.0f * half_extent * float(x) / float(cells);
            m.py[v] = 0.0f;
            m.pz[v] = -half_extent + 2.0f * half_extent * float(z) / float(cells);
            m.nx[v] = 0.0f; m.ny[v] = 1.0f; m.nz[v] = 0.0f;
        }
    u32* idx = m.indices.data();
    for (u32 z = 0; z < cells; ++z)
        for (u32 x = 0; x < cells; ++x) {
            const u32 a = z * n + x, b = a + 1, c = a + n + 1, d = a + n;
            // CCW seen from +Y.
            *idx++ = a; *idx++ = d; *idx++ = c;
            *idx++ = a; *idx++ = c; *idx++ = b;
        }
    return m;
}

} // namespace tw
