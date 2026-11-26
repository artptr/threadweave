# Performance

## Rules of thumb (portable, no intrinsics)

- **Shape loops for the auto-vectorizer**: SoA data, fixed trip counts, `TW_RESTRICT` pointers,
  branch-free `c ? a : b` selects, and *unconditional* loads before a select (a select whose
  false arm is a load becomes a branch around a conditional load and kills vectorization).
- **Copy struct fields to locals before hot loops.** Stores through `u32*` may alias `i32` fields
  (signed/unsigned variants alias), forcing reloads every iteration.
- **Prefer 32-bit lanes** in inner loops; 64-bit integer math halves vector width (and NEON has no
  64-bit multiply). Prove bounds and narrow (see `BlockEdges` in `raster.cpp`).
- Verify with the `vecreport` preset. Fixed-trip inner loops are often fully unrolled and then
  handled by the SLP vectorizer, which `-Rpass=loop-vectorize` does not report. Check the assembly
  too (Apple syntax prints NEON as `fmla.4s v0, ...`, not `v0.4s`).
- Work partitioned per tile / per chunk, consumed in a fixed order: no atomics in hot paths,
  deterministic output.

## Measurements

Benchmark: `tw_bench`, demo scene (148,608 triangles submitted, ~68k after culling/clipping),
1280×720, 150 frames after 20 warmup, `release` preset (portable flags, LTO).
Machine: Apple Silicon, 10 hardware threads, macOS 15.6, Apple clang 17.

### 2026-11-27 — initial pipeline (milestone 1)

| threads | frame ms | xform | setup | raster+shade | fps   | speedup |
|--------:|---------:|------:|------:|-------------:|------:|--------:|
| 1       | 36.95    | 0.25  | 5.64  | 31.05        | 27.1  | 1.00×   |
| 2       | 19.07    | 0.15  | 2.99  | 15.92        | 52.4  | 1.94×   |
| 4       | 10.13    | 0.11  | 1.75  | 8.26         | 98.8  | 3.65×   |
| 8       | 5.52     | 0.10  | 1.08  | 4.34         | 181.2 | 6.69×   |
| 10      | 5.42     | 0.10  | 1.05  | 4.28         | 184.5 | 6.82×   |

Scaling flattens past 8 threads, consistent with the remaining cores being efficiency cores.

### 2026-11-27 — raster block kernel in 32-bit lanes, unconditional loads

Edges that cross an 8×8 block are narrowed to `int32`, block constants are hoisted to locals, and
depth/id are loaded unconditionally before the select. NEON instructions in `raster.cpp`: 9 → 74.

| threads | frame ms | raster+shade | before |
|--------:|---------:|-------------:|-------:|
| 1       | 35.06    | 29.19        | 31.05  |
| 8       | 5.16     | 4.00         | 4.34   |

The SLP vectorizer still only partly vectorizes the unrolled 8-wide row (first lane scalar, tail
2-wide). Next step: block-linear tile layout so the block becomes one 64-iteration loop (see ROADMAP).
Shading dominates raster+shade now.

### 2026-11-27 — block-linear tiles: raster block is one 64-trip loop

Depth and visibility planes are now stored per tile in block-linear order (each 8×8 block is 64
consecutive elements), so `raster_block` is one flat loop. Clang's loop vectorizer now takes it at
full width (`vectorized loop (vectorization width: 4)` on NEON). NEON instructions in `raster.cpp`:
74 → 190. Output unchanged: the last-frame hash of the 120-frame headless run is identical before and after.

`tw_bench` now also reports CPU time summed over tile jobs, split into raster (including the tile
clear) and shade. Before = one run, after = mean of two runs:

| threads | frame ms (before → after) | raster+shade wall | rast cpu      | shade cpu |
|--------:|--------------------------:|------------------:|--------------:|----------:|
| 1       | 35.36 → 33.03             | 29.48 → 27.17     | 6.90 → 4.10   | ~23       |
| 4       | 9.45 → 8.74               | 7.69 → 7.02       | 7.24 → 4.20   | ~23.5     |
| 8       | 5.18 → 4.83 (207 fps)     | 4.02 → 3.68       | 7.54 → 4.33   | ~24       |

Raster CPU time −40%. Shading is now ~85% of the raster+shade stage and is the next target
(SoA packets, cheaper sky, avoiding per-pixel `exp`/`normalize` where possible).

### 2026-11-27 — material table, point lights, height fog; `sanctuary` scene

Shading now looks up a per-scene `MaterialDesc` and switches on its `ShadingModel`, adds point
lights and optional height fog. The knot scene renders bit-identically (last-frame hash of the
120-frame headless run unchanged), but the more general shader costs some time. A/B on the knot
scene, 200 frames, same session:

| threads | frame ms (before → after) | raster+shade wall | shade cpu     |
|--------:|--------------------------:|------------------:|--------------:|
| 1       | 33.30 → 34.97             | 27.38 → 28.98     | 23.23 → 24.76 |
| 8       | 4.86 → 5.03               | 3.70 → 3.87       | 24.56 → 25.99 |

Shade CPU +6%. Shading in SoA packets grouped by material (ROADMAP) should recover this.

New `sanctuary` scene (`tw_bench --scene sanctuary`, 244,060 triangles submitted, ~56k after
culling/clipping, 6 point lights), 150 frames:

| threads | frame ms | xform | setup | raster+shade | rast cpu | shade cpu | fps   | speedup |
|--------:|---------:|------:|------:|-------------:|---------:|----------:|------:|--------:|
| 1       | 66.91    | 0.56  | 7.18  | 59.18        | 6.82     | 52.34     | 14.9  | 1.00×   |
| 2       | 34.22    | 0.38  | 3.91  | 29.93        | 6.94     | 52.83     | 29.2  | 1.96×   |
| 4       | 17.98    | 0.34  | 2.19  | 15.45        | 7.13     | 54.41     | 55.6  | 3.72×   |
| 8       | 9.59     | 0.33  | 1.25  | 8.01         | 7.40     | 56.00     | 104.3 | 6.98×   |
| 10      | 9.53     | 0.37  | 1.22  | 7.94         | 9.11     | 66.54     | 104.9 | 7.02×   |

Shading is ~88% of tile CPU time here (most pixels are lit by several point lights and use
`sin`/`atan2`-based procedural patterns), so shading is the clear next optimization target.
