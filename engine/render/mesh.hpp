#pragma once

#include "core/aligned_array.hpp"
#include "core/types.hpp"

namespace tw {

// Indexed triangle mesh in structure-of-arrays layout: each attribute component is its own
// contiguous float stream so the vertex transform loop auto-vectorizes without gathers.
// Winding: counter-clockwise front faces (right-handed).
struct Mesh {
    AlignedArray<float> px, py, pz;
    AlignedArray<float> nx, ny, nz;
    AlignedArray<u32> indices; // 3 per triangle

    u32 vertex_count() const { return static_cast<u32>(px.size()); }
    u32 triangle_count() const { return static_cast<u32>(indices.size() / 3); }
    void resize_vertices(u32 n);
};

// (p, q) torus knot: tube of `tube_radius` swept along a knot winding p times around the axis
// and q times through the hole. `segments` along the curve, `sides` around the tube.
Mesh make_torus_knot(int p, int q, float radius, float tube_radius, u32 segments, u32 sides);

// Flat grid in the XZ plane centred at the origin, normal +Y, `cells` x `cells` quads.
Mesh make_ground_plane(float half_extent, u32 cells);

} // namespace tw
