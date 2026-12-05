#include "render/heightfield.hpp"

#include "math/vec.hpp"

#include <algorithm>
#include <cmath>

namespace tw {

namespace {

// Bilinear height of grid g at (x, z); false off the grid (one cell kept clear of its border for
// the central differences). `border`: distance to the grid's border, in cells.
bool grid_height(const HeightGrid& g, float x, float z, float& out, float* border = nullptr) {
    if (g.nx < 4 || g.nz < 4) return false;
    const float inv = 1.0f / g.cell;
    const float rx = x - g.x0, rz = z - g.z0;
    const float u = (rx * g.ax + rz * g.az) * inv, w = (rz * g.ax - rx * g.az) * inv;
    if (!(u >= 1.0f && w >= 1.0f && u < float(g.nx - 2) && w < float(g.nz - 2))) return false;
    const float fu = std::floor(u), fw = std::floor(w);
    const usize a = usize(fw) * g.nx + usize(fu), b = a + 1, c = a + g.nx, d = c + 1;
    const float tu = u - fu, tw = w - fw;
    const float ab = g.h[a] + (g.h[b] - g.h[a]) * tu, cd = g.h[c] + (g.h[d] - g.h[c]) * tu;
    out = ab + (cd - ab) * tw;
    if (border) *border = std::min(std::min(u, w), std::min(float(g.nx - 1) - u, float(g.nz - 1) - w));
    return true;
}

// Height and central-difference slope of grid g; false off it.
bool grid_sample(const HeightGrid& g, float x, float z, float& h, float& gx, float& gz, float* border = nullptr) {
    if (!grid_height(g, x, z, h, border)) return false;
    const float e = g.cell;
    float xp, xm, zp, zm;
    if (!grid_height(g, x + e, z, xp) || !grid_height(g, x - e, z, xm) || !grid_height(g, x, z + e, zp) ||
        !grid_height(g, x, z - e, zm))
        return false;
    gx = (xp - xm) / (2.0f * e);
    gz = (zp - zm) / (2.0f * e);
    return true;
}

} // namespace

float HeightField::sample(float x, float z, float footprint, float& gx, float& gz) const {
    gx = gz = 0.0f;
    u32 i = 0;
    float h = fallback;
    float border = 0.0f;
    for (; i < count; ++i)
        if (grid_sample(grids[i], x, z, h, gx, gz, &border)) break;
    if (i == count) return fallback;
    // Where the footprint exceeds two cells of the grid in use, blend into the next coarser one
    // that holds the point, and so on; near a grid's border too, so no seam shows where it ends.
    float cell = grids[i].cell;
    for (u32 k = i + 1; k < count; ++k) {
        const float blend = std::max(smoothstep(2.0f, 4.0f, footprint / cell), 1.0f - smoothstep(2.0f, 10.0f, border));
        border = 1e9f;
        if (blend <= 0.0f) break;
        float h2, sx2, sz2;
        if (!grid_sample(grids[k], x, z, h2, sx2, sz2)) continue;
        h += (h2 - h) * blend;
        gx += (sx2 - gx) * blend;
        gz += (sz2 - gz) * blend;
        cell = grids[k].cell;
    }
    return h;
}

} // namespace tw
