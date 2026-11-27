#pragma once

#include "math/mat4.hpp"
#include "render/mesh.hpp"

#include <cmath>
#include <utility>

// Construction-time mesh building helpers shared by the demo scenes.
namespace tw::demo {

// Flat quad a-b-c-d; the winding is flipped if needed so the face points along `out`.
inline void add_quad(Mesh& m, Vec3 a, Vec3 b, Vec3 c, Vec3 d, Vec3 out) {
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
inline void add_two_sided(Mesh& m, Vec3 a, Vec3 b, Vec3 c) {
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
inline void add_frustum(Mesh& m, Vec3 base, float bx, float bz, float tx, float tz, float h) {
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

inline void add_box(Mesh& m, Vec3 centre, Vec3 half, const Mat4& xf = Mat4::identity()) {
    append_mesh(m, make_box(half), xf * translate(centre));
}

// Appends src scaled per axis by s, then transformed by xf (rigid + uniform scale).
inline void append_scaled(Mesh& dst, const Mesh& src, Vec3 s, const Mat4& xf) {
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
inline Mat4 align_y(Vec3 dir) {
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

// Tapered round bar from a (radius ra) to b (radius rb), open ends.
inline void add_limb(Mesh& m, Vec3 a, Vec3 b, float ra, float rb, u32 segments) {
    const Vec3 d = b - a;
    const float len = length(d);
    append_mesh(m, make_cylinder(ra, rb, len, segments, false), translate(a) * align_y(d * (1.0f / len)));
}

} // namespace tw::demo
