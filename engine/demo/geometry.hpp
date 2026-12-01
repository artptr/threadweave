#pragma once

#include "math/mat4.hpp"
#include "render/mesh.hpp"

#include <cmath>
#include <utility>

// Construction-time mesh building helpers shared by the demo scenes.
namespace tw::demo {

// One vertex appended; returns its index.
inline u32 push_vertex(Mesh& m, Vec3 p, Vec3 n) {
    const u32 i = m.vertex_count();
    m.resize_vertices(i + 1);
    m.set_vertex(i, p, n);
    return i;
}

inline void push_tri(Mesh& m, u32 a, u32 b, u32 c) {
    const usize at = m.indices.size();
    m.indices.resize(at + 3);
    m.indices[at] = a;
    m.indices[at + 1] = b;
    m.indices[at + 2] = c;
}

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
    for (u32 k = 0; k < 4; ++k) m.set_vertex(i + k, p[k], n);
    const usize f = m.indices.size();
    m.indices.resize(f + 6);
    const u32 idx[6] = {i, i + 1, i + 2, i, i + 2, i + 3};
    for (u32 k = 0; k < 6; ++k) m.indices[f + k] = idx[k];
}

// Flat triangle; the winding is flipped if needed so the face points along `out`.
inline void add_tri(Mesh& m, Vec3 a, Vec3 b, Vec3 c, Vec3 out) {
    Vec3 n = normalize(cross(b - a, c - a));
    if (dot(n, out) < 0.0f) {
        std::swap(b, c);
        n = -n;
    }
    const u32 i = m.vertex_count();
    m.resize_vertices(i + 3);
    const Vec3 p[3] = {a, b, c};
    for (u32 k = 0; k < 3; ++k) m.set_vertex(i + k, p[k], n);
    const usize f = m.indices.size();
    m.indices.resize(f + 3);
    for (u32 k = 0; k < 3; ++k) m.indices[f + k] = i + k;
}

// Triangle visible from both sides (leaves): two copies with opposite windings and normals.
inline void add_two_sided(Mesh& m, Vec3 a, Vec3 b, Vec3 c) {
    const Vec3 n = normalize(cross(b - a, c - a));
    const u32 i = m.vertex_count();
    m.resize_vertices(i + 6);
    const Vec3 p[6] = {a, b, c, a, c, b};
    for (u32 k = 0; k < 6; ++k) m.set_vertex(i + k, p[k], k < 3 ? n : -n);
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
    append_mesh(dst, src, xf, s);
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
