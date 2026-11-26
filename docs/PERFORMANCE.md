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
