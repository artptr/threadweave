#include "render/mesh.hpp"

#include "core/assert.hpp"
#include "math/vec.hpp"

namespace tw {

void Mesh::resize_vertices(u32 n) {
    const u32 before = vertex_count();
    px.resize(n); py.resize(n); pz.resize(n);
    nx.resize(n); ny.resize(n); nz.resize(n);
    if (uv_enabled_) {
        u.resize(n);
        v.resize(n);
        for (u32 i = before; i < n; ++i) u[i] = v[i] = 0.0f;
    }
}

void Mesh::enable_uv() {
    if (uv_enabled_) return;
    uv_enabled_ = true;
    u.resize(vertex_count());
    v.resize(vertex_count());
    u.fill(0.0f);
    v.fill(0.0f);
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

Mesh make_heightfield(float half_extent, u32 cells, const std::function<float(float, float)>& height) {
    Mesh m = make_ground_plane(half_extent, cells);
    const float eps = half_extent / float(cells) * 0.5f;
    for (u32 v = 0; v < m.vertex_count(); ++v) {
        const float x = m.px[v], z = m.pz[v];
        m.py[v] = height(x, z);
        const float dx = (height(x + eps, z) - height(x - eps, z)) / (2.0f * eps);
        const float dz = (height(x, z + eps) - height(x, z - eps)) / (2.0f * eps);
        const Vec3 n = normalize(Vec3{-dx, 1.0f, -dz});
        m.nx[v] = n.x; m.ny[v] = n.y; m.nz[v] = n.z;
    }
    return m;
}

namespace {

// Incremental builder for the primitives below (construction time only).
struct Builder {
    Mesh& m;
    u32 add(Vec3 p, Vec3 n) {
        const u32 i = m.vertex_count();
        m.resize_vertices(i + 1);
        m.set_vertex(i, p, n);
        return i;
    }
    void tri(u32 a, u32 b, u32 c) {
        const usize i = m.indices.size();
        m.indices.resize(i + 3);
        m.indices[i] = a; m.indices[i + 1] = b; m.indices[i + 2] = c;
    }
    // Flat-shaded triangle with its own vertices; winding (a, b, c) must be CCW from outside.
    void flat_tri(Vec3 a, Vec3 b, Vec3 c) {
        const Vec3 n = normalize(cross(b - a, c - a));
        const u32 i = add(a, n);
        add(b, n);
        add(c, n);
        tri(i, i + 1, i + 2);
    }
};

Vec3 ring_dir(u32 k, u32 segments) {
    const float a = 2.0f * kPi * float(k % segments) / float(segments);
    return {std::cos(a), 0.0f, std::sin(a)};
}

} // namespace

Mesh make_uv_sphere(float radius, u32 rings, u32 segments) {
    TW_CHECK(rings >= 2 && segments >= 3);
    Mesh m;
    Builder b{m};
    for (u32 i = 0; i <= rings; ++i) {
        const float phi = kPi * float(i) / float(rings);
        for (u32 j = 0; j < segments; ++j) {
            const Vec3 d = ring_dir(j, segments);
            const Vec3 n{d.x * std::sin(phi), std::cos(phi), d.z * std::sin(phi)};
            b.add(n * radius, n);
        }
    }
    for (u32 i = 0; i < rings; ++i)
        for (u32 j = 0; j < segments; ++j) {
            const u32 j1 = (j + 1) % segments;
            const u32 up0 = i * segments + j, up1 = i * segments + j1;
            const u32 lo0 = up0 + segments, lo1 = up1 + segments;
            if (i + 1 < rings) b.tri(lo0, up0, lo1); // skip the degenerate fan at the south pole
            if (i > 0) b.tri(lo1, up0, up1);         // ... and at the north pole
        }
    return m;
}

Mesh make_cylinder(float r_bottom, float r_top, float height, u32 segments, bool caps) {
    TW_CHECK(segments >= 3 && height > 0.0f);
    Mesh m;
    Builder b{m};
    // Side normal tilts by the slope of the frustum.
    const float slope = (r_bottom - r_top) / height;
    for (u32 k = 0; k < segments; ++k) {
        const Vec3 d = ring_dir(k, segments);
        const Vec3 n = normalize(Vec3{d.x, slope, d.z});
        b.add(d * r_bottom, n);
        b.add(d * r_top + Vec3{0.0f, height, 0.0f}, n);
    }
    for (u32 k = 0; k < segments; ++k) {
        const u32 k1 = (k + 1) % segments;
        const u32 b0 = 2 * k, t0 = 2 * k + 1, b1 = 2 * k1, t1 = 2 * k1 + 1;
        b.tri(b0, t0, b1);
        if (r_top > 0.0f) b.tri(b1, t0, t1);
    }
    if (caps) {
        const u32 cb = b.add({}, {0.0f, -1.0f, 0.0f});
        for (u32 k = 0; k < segments; ++k) b.add(ring_dir(k, segments) * r_bottom, {0.0f, -1.0f, 0.0f});
        for (u32 k = 0; k < segments; ++k) b.tri(cb, cb + 1 + k, cb + 1 + (k + 1) % segments);
        if (r_top > 0.0f) {
            const u32 ct = b.add({0.0f, height, 0.0f}, {0.0f, 1.0f, 0.0f});
            for (u32 k = 0; k < segments; ++k)
                b.add(ring_dir(k, segments) * r_top + Vec3{0.0f, height, 0.0f}, {0.0f, 1.0f, 0.0f});
            for (u32 k = 0; k < segments; ++k) b.tri(ct, ct + 1 + (k + 1) % segments, ct + 1 + k);
        }
    }
    return m;
}

Mesh make_box(Vec3 h) {
    Mesh m;
    Builder b{m};
    struct Face { Vec3 n, u, v; };
    const Face faces[6] = {
        {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}},  {{-1, 0, 0}, {0, 0, 1}, {0, 1, 0}},
        {{0, 1, 0}, {0, 0, 1}, {1, 0, 0}},  {{0, -1, 0}, {1, 0, 0}, {0, 0, 1}},
        {{0, 0, 1}, {1, 0, 0}, {0, 1, 0}},  {{0, 0, -1}, {0, 1, 0}, {1, 0, 0}},
    };
    for (const Face& f : faces) {
        auto corner = [&](float su, float sv) { return (f.n + f.u * su + f.v * sv) * h; };
        const u32 i = b.add(corner(-1, -1), f.n);
        b.add(corner(1, -1), f.n);
        b.add(corner(1, 1), f.n);
        b.add(corner(-1, 1), f.n);
        b.tri(i, i + 1, i + 2);
        b.tri(i, i + 2, i + 3);
    }
    return m;
}

Mesh make_bipyramid(u32 sides, float radius, float top, float bottom) {
    TW_CHECK(sides >= 3);
    Mesh m;
    Builder b{m};
    const Vec3 apex_top{0.0f, top, 0.0f}, apex_bottom{0.0f, -bottom, 0.0f};
    for (u32 k = 0; k < sides; ++k) {
        const Vec3 e0 = ring_dir(k, sides) * radius, e1 = ring_dir(k + 1, sides) * radius;
        b.flat_tri(e0, apex_top, e1);
        b.flat_tri(e0, e1, apex_bottom);
    }
    return m;
}

void append_mesh(Mesh& dst, const Mesh& src, const Mat4& xform, Vec3 s) {
    const u32 base = dst.vertex_count();
    if (src.has_uv()) dst.enable_uv();
    dst.resize_vertices(base + src.vertex_count());
    if (src.has_uv())
        for (u32 i = 0; i < src.vertex_count(); ++i) dst.set_uv(base + i, src.u[i], src.v[i]);
    for (u32 i = 0; i < src.vertex_count(); ++i) {
        // Scaling by 1 (the default) is exact: the plain rigid transform.
        const Vec3 p = transform_point(xform, {src.px[i] * s.x, src.py[i] * s.y, src.pz[i] * s.z});
        const Vec3 n = normalize(transform_dir(xform, {src.nx[i] / s.x, src.ny[i] / s.y, src.nz[i] / s.z}));
        dst.set_vertex(base + i, p, n);
    }
    const usize first = dst.indices.size();
    dst.indices.resize(first + src.indices.size());
    for (usize i = 0; i < src.indices.size(); ++i) dst.indices[first + i] = src.indices[i] + base;
}

} // namespace tw
