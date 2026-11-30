#pragma once

#include "core/types.hpp"
#include "render/mesh.hpp"

// Construction-time meshes for a forest floor: boulders, fallen logs and ferns.
namespace tw::demo {

// A boulder of about `radius` resting on y = 0 (its lower part below it, to sit sunk into uneven
// ground): a sphere displaced by noise and squashed. `smooth`: a large, rounded granite block
// (finer mesh, broad swells instead of lumps); otherwise a small, lumpy stone.
Mesh make_boulder(u64 seed, float radius, bool smooth = false);

// A fallen trunk along +x from x = 0 to `length`, axis at y = 0, tapering from `radius`, with
// capped (broken) ends and a few snapped-off branch stubs.
Mesh make_log(u64 seed, float length, float radius);

// One fern frond for baking a picture of it: along +x from the origin, 1 long, lying flat with its
// upper side to +y: a rachis with pairs of pinnae (each a narrow, lobed leaf), longest a third of
// the way out, shrinking to the tip. Fits [-0.05, 1.05] x [-0.275, 0.275] in x, z.
Mesh fern_frond(u64 seed);

// A fern: `fronds` fronds rising from the origin in a rosette and arching over, `size` long, each
// three cutout cards in a row showing the frond picture at texture rectangle `rect` (u0, v0, u1,
// v1; u along the frond, picture laid out as fern_frond's from above). Two-sided material.
Mesh make_fern(u64 seed, u32 fronds, float size, const float rect[4]);

} // namespace tw::demo
