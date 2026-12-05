#pragma once

#include "core/aligned_array.hpp"
#include "core/types.hpp"

namespace tw {

// One grid of heights over x, z, optionally turned (rows along (ax, az)): node (i, j) lies at
// (x0, z0) + cell * (i * (ax, az) + j * (-az, ax)), row-major, nx per row.
struct HeightGrid {
    float x0 = 0.0f, z0 = 0.0f, cell = 1.0f;
    float ax = 1.0f, az = 0.0f;
    u32 nx = 0, nz = 0;
    AlignedArray<float> h;
    void resize(u32 width, u32 depth) {
        nx = width;
        nz = depth;
        h.resize(usize(width) * depth);
    }
    // World position of node (i, j).
    float node_x(u32 i, u32 j) const { return x0 + cell * (float(i) * ax - float(j) * az); }
    float node_z(u32 i, u32 j) const { return z0 + cell * (float(i) * az + float(j) * ax); }
};

// Ground heights for meshes that move (MeshInstance::height_field): the pipeline's transform puts
// each vertex of such a mesh at the height here, at its world x, z, so a grid of fine triangles can
// follow the camera over terrain that was sampled once. Grids are nested, finest first; a point
// takes the finest that holds it, and, like mip levels, blends to coarser ones as the footprint (the
// mesh's vertex spacing there) outgrows a grid's cells, so distant ground does not shimmer as the
// vertices slide over it. Off every grid: `fallback`.
struct HeightField {
    static constexpr u32 kMaxGrids = 4;
    HeightGrid grids[kMaxGrids];
    u32 count = 0;
    float fallback = 0.0f;

    // Height at (x, z) and its slope (central differences one cell apart, so normals are smooth).
    float sample(float x, float z, float footprint, float& gx, float& gz) const;
};

} // namespace tw
