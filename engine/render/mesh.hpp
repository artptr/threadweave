#pragma once

#include "core/aligned_array.hpp"
#include "core/types.hpp"
#include "math/mat4.hpp"

#include <functional>

namespace tw {

// Indexed triangle mesh in structure-of-arrays layout: each attribute component is its own
// contiguous float stream so the vertex transform loop auto-vectorizes without gathers.
// Winding: counter-clockwise front faces (right-handed).
struct Mesh {
    AlignedArray<float> px, py, pz;
    AlignedArray<float> nx, ny, nz;
    AlignedArray<u32> indices; // 3 per triangle
    // Optional texture coordinates (textured materials only): empty, or one (u, v) per vertex.
    // Texture space has u to the right and v down the image, both 0..1 across it.
    AlignedArray<float> u, v;

    u32 vertex_count() const { return static_cast<u32>(px.size()); }
    bool has_uv() const { return uv_enabled_; }
    // Gives the mesh texture coordinates, (0, 0) for the vertices it has so far.
    void enable_uv();
    u32 triangle_count() const { return static_cast<u32>(indices.size() / 3); }
    void resize_vertices(u32 n);
    void set_vertex(u32 i, Vec3 p, Vec3 n) { // i < vertex_count()
        px[i] = p.x;
        py[i] = p.y;
        pz[i] = p.z;
        nx[i] = n.x;
        ny[i] = n.y;
        nz[i] = n.z;
    }
    void set_uv(u32 i, float tu, float tv) { // i < vertex_count(), has_uv()
        u[i] = tu;
        v[i] = tv;
    }

private:
    bool uv_enabled_ = false;
};

// (p, q) torus knot: tube of `tube_radius` swept along a knot winding p times around the axis
// and q times through the hole. `segments` along the curve, `sides` around the tube.
Mesh make_torus_knot(int p, int q, float radius, float tube_radius, u32 segments, u32 sides);

// Flat grid in the XZ plane centred at the origin, normal +Y, `cells` x `cells` quads.
Mesh make_ground_plane(float half_extent, u32 cells);

// Grid like make_ground_plane, displaced to y = height(x, z); normals by central differences.
Mesh make_heightfield(float half_extent, u32 cells, const std::function<float(float, float)>& height);

// Smooth UV sphere centred at the origin.
Mesh make_uv_sphere(float radius, u32 rings, u32 segments);

// Open or capped frustum along +Y from y = 0 to y = height. r_top = 0 gives a cone (no top cap).
Mesh make_cylinder(float r_bottom, float r_top, float height, u32 segments, bool caps);

// Axis-aligned box centred at the origin with flat faces.
Mesh make_box(Vec3 half_extent);

// Faceted double pyramid (crystal): `sides`-gon of `radius` at y = 0, apexes at +top and -bottom.
Mesh make_bipyramid(u32 sides, float radius, float top, float bottom);

// Appends `src` scaled per axis by `prescale`, then transformed by `xform` (rotation, translation,
// uniform scale), to `dst`. Texture coordinates are copied; if only one of the two meshes has
// them, the other's vertices get (0, 0).
void append_mesh(Mesh& dst, const Mesh& src, const Mat4& xform, Vec3 prescale = {1.0f, 1.0f, 1.0f});

} // namespace tw
