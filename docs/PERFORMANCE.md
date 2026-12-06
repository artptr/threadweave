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

### 2026-11-27 — cascaded sun shadow maps

Both scenes now render dynamic sun shadows: `sanctuary` 4 cascades, `knot` 3 cascades, 1024²
each, re-rendered every frame by the tiled rasterizer (depth only), 4×4-texel PCF in shading.
`tw_bench` gained a `shadow` column (wall time of shadow setup + raster) and `--shadows 0|1`.
Measured with the `headless` preset (Release, same flags as `release` minus SDL), 150 frames
after 20 warmup, all runs in one session. "off" = new build with `--shadows 0`. It matches the
previous build within noise. Its last-frame hash for sanctuary is identical; on the knot scene 3
pixels differ by 1 LSB from changed FMA contraction in the checker shader.

Knot scene (frame ms):

| threads | before | off   | on    | shadow | shade cpu (off → on) | fps on |
|--------:|-------:|------:|------:|-------:|---------------------:|-------:|
| 1       | 34.13  | 34.26 | 59.62 | 11.96  | 24.37 → 37.46        | 16.8   |
| 4       | 9.02   | 9.05  | 15.69 | 3.39   | 25.11 → 37.95        | 63.8   |
| 8       | 4.90   | 4.93  | 9.06  | 2.43   | 25.27 → 38.36        | 110.4  |
| 10      | 4.89   | 4.77  | 8.68  | 2.34   | 30.09 → 44.81        | 115.1  |

Sanctuary scene (frame ms; the "before" run at 8/10 threads was disturbed, compare with "off"):

| threads | before | off   | on     | shadow | shade cpu (off → on) | fps on |
|--------:|-------:|------:|-------:|-------:|---------------------:|-------:|
| 1       | 66.49  | 67.42 | 101.59 | 21.62  | 52.60 → 64.79        | 9.8    |
| 2       | 34.43  | 34.23 | 51.00  | 11.27  | 52.78 → 63.66        | 19.6   |
| 4       | 17.88  | 17.57 | 26.37  | 6.04   | 53.39 → 64.19        | 37.9   |
| 8       | 11.49  | 9.68  | 14.81  | 3.66   | 56.30 → 67.75        | 67.5   |
| 10      | 12.15  | 9.44  | 15.32  | 3.85   | 65.30 → 83.66        | 65.3   |

Shadows cost ~+55% frame time on sanctuary, ~+85% on knot (where the whole 148k-triangle knot
lands in all three cascades). Where it goes, sanctuary, 1 thread:

- **Shadow setup + bin** (~134k depth setups over 4 cascades vs ~58k main setups): 16.3 ms
  with per-cascade culling, **10.9 ms** after deciding facing once per triangle in light space
  before any cascade (orthographic, so it is the same in all of them).
- **Shadow raster** (4 × 1M texels incl. clear): ~10.5 ms, roughly proportional to setups.
- **PCF in shading**: +12 ms shade CPU. Restricting lookups to pixels the sun can reach
  (n·l > 0, foliage wrap, water) instead of n·l > −0.45 saved ~2 ms of it.

The depth-only raster block is still one vectorized 64-trip loop (`vecreport`: width 4 for all
four `raster_block` instantiations), and the light-space transform vectorizes (width 4).
Scaling of the shadow stage: 5.9× at 8 threads. Follow-ups in ROADMAP (PCF in SoA packets,
caster culling per cascade, cheaper far cascades).

### 2026-11-27 — orb point-light shadows, shadow proxies, small-triangle raster path

The six sanctuary orbs now shadow their light: one cube map per orb (6 faces × 256²), rendered in
the same shadow pass as the sun cascades. Two changes keep the cost down:

- **Shadow proxies** (`MeshInstance::shadow_mesh`): the 65k-triangle gold knot casts through a
  6k-triangle stand-in (same curve and tube radius, 256×12 instead of 1024×32). Without it,
  every knot triangle went through setup in up to 6 cube maps plus the cascades: shadow pass
  45 ms single-thread, against 24.6 ms with it. The image differs only along a few shadow-edge
  pixels.
- **Small-triangle raster path**: a triangle whose bbox in the tile is ≤ 3×3 pixels is tested
  per pixel instead of per 8×8 block. Same edge functions, same depth expression: the knot
  scene's last-frame hash is unchanged. Shadow raster 22.8 → 16.3 ms single-thread with orb
  cubes (most shadow-map triangles cover a texel or two), main raster CPU −7..15%.

`headless` preset, 150 frames after 20 warmup, one session. "before" = previous commit (sun
shadows only), "off" = `--shadows 0` (bit-identical to the pre-shadow renderer).

Sanctuary (frame ms):

| threads | off   | before | after  | shadow (before → after) | shade cpu (before → after) | fps after |
|--------:|------:|-------:|-------:|------------------------:|---------------------------:|----------:|
| 1       | 66.74 | 94.58  | 111.32 | 19.46 → 24.81           | 61.23 → 71.85              | 9.0       |
| 2       | 34.07 | 49.47  | 57.94  | 10.51 → 13.75           | 62.90 → 72.80              | 17.3      |
| 4       | 17.76 | 26.08  | 31.26  | 5.71 → 8.20             | 64.70 → 74.76              | 32.0      |
| 8       | 9.49  | 14.24  | 16.76  | 3.50 → 4.75             | 64.96 → 74.88              | 59.7      |
| 10      | 9.08  | 13.76  | 15.98  | 3.46 → 4.51             | 76.15 → 88.20              | 62.6      |

Orb shadows cost +18% frame time at 8 threads. The larger half is shading: up to six cube
lookups (one bilinear 2×2 each) per lit plaza pixel, +10.6 ms shade CPU. The shadow pass adds
~1.2 ms wall (the proxy also makes the knot cheaper in the sun cascades). Single-thread shadow
pass split: setup 11.9 ms, raster 12.7 ms.

Knot scene (no point lights; gains from the small-triangle path):

| threads | frame ms (before → after) | shadow        | rast cpu    |
|--------:|--------------------------:|--------------:|------------:|
| 1       | 58.22 → 56.73             | 11.60 → 9.44  | 3.92 → 3.30 |
| 8       | 9.02 → 8.70               | 2.42 → 2.01   | 4.24 → 3.58 |
| 10      | 8.98 → 8.31 (120 fps)     | 2.40 → 1.94   | 5.34 → 4.22 |

Knot shade CPU reads ~3% higher (36.70 → 38.07 single-thread) although that scene's shading does
the same work (no point lights, identical output); likely code layout from the templated PCF.
Watch it in the next shading change.

### 2026-11-27 — screen-space ambient occlusion

Half-resolution SSAO between raster and shade (see ARCHITECTURE 3c): 12 depth samples per texel,
5×5 depth-aware blur, depth-aware bilinear upsample in shading. Enabled in both scenes
(`sanctuary`: radius 1.5, intensity 4; `knot`: radius 1.0, intensity 3, screen cap 0.15).
`tw_bench` gained `ao` (wall time of the two AO passes, part of raster+shade) and `ao cpu`
columns and `--ao 0|1`. With AO off the tile stage runs fused as before. Sanctuary's AO-off
last-frame hash is identical to the previous commit. On knot 3 pixels differ by 1 LSB: the fill
term now goes through the AO factor, which changes FMA contraction in the checker shader.

`headless` preset, 150 frames after 20 warmup, all runs back to back in one session. "before" =
previous commit, "off" = `--ao 0`, "on" = default.

Sanctuary (frame ms):

| threads | before | off    | on     | ao wall | ao cpu | shade cpu (off → on) | fps on |
|--------:|-------:|-------:|-------:|--------:|-------:|---------------------:|-------:|
| 1       | 111.35 | 112.84 | 127.93 | 11.35   | 11.33  | 72.39 → 76.53        | 7.8    |
| 4       | 31.40  | 31.85  | 35.45  | 3.04    | 11.81  | 74.78 → 77.61        | 28.2   |
| 8       | 17.00  | 17.39  | 19.20  | 1.66    | 12.13  | 78.39 → 80.25        | 52.1   |
| 10      | 16.37  | 16.51  | 18.57  | 1.59    | 14.03  | 90.85 → 94.44        | 53.8   |

Knot (frame ms):

| threads | before | off   | on    | ao wall | ao cpu | shade cpu (off → on) | fps on |
|--------:|-------:|------:|------:|--------:|-------:|---------------------:|-------:|
| 1       | 57.56  | 57.64 | 67.47 | 8.62    | 8.60   | 38.49 → 39.94        | 14.8   |
| 4       | 15.76  | 15.60 | 18.23 | 2.33    | 8.97   | 39.04 → 40.37        | 54.9   |
| 8       | 8.90   | 8.81  | 10.35 | 1.29    | 9.20   | 40.34 → 41.70        | 96.6   |
| 10      | 8.57   | 8.49  | 10.09 | 1.25    | 10.83  | 47.12 → 48.98        | 99.1   |

AO costs +10% frame time on sanctuary at 8 threads, +17% on knot (a light scene where the fixed
per-pixel cost weighs more). Raster CPU barely changes even though depth and visibility are now
re-read by a later pass instead of staying hot in the tile job. Single-thread sanctuary split:
raw AO 8.1 ms (2.8M depth samples, ~3 ns each), blur 3.3 ms (25 scalar taps per texel),
upsample in shading +4 ms (4 taps and two divides per pixel). The AO passes scale like the rest
of the tile stage (6.8× at 8 threads). `vecreport`: the sample-offset and occlusion-term loops of
`ssao_tile` vectorize (width 4, the sum keeps its order); the blur does not (FP reduction).
Follow-ups in ROADMAP.

### 2026-11-27 — 4x MSAA

4x rotated-grid MSAA in the visibility buffer (see ARCHITECTURE 3d), on by default in the app
and `tw_bench` (`--msaa 1|4`). Raster writes four sample planes; shading evaluates a pixel once
when its four samples see one triangle, otherwise once per distinct triangle at the centroid of
its samples, and averages after tonemapping. `tw_bench` gained `--msaa` and a `shade/px` column
(shading evaluations per pixel). With `--msaa 1` both scenes' last-frame hashes are identical to
the previous commit.

`headless` preset, 150 frames after 20 warmup, all runs back to back in one session. "before" =
previous commit, "1x" = `--msaa 1`, "4x" = default.

Sanctuary (frame ms):

| threads | before | 1x     | 4x     | rast cpu (1x → 4x) | shade cpu (1x → 4x) | shade/px | fps 4x |
|--------:|-------:|-------:|-------:|-------------------:|--------------------:|---------:|-------:|
| 1       | 126.98 | 130.69 | 169.10 | 5.96 → 22.22       | 78.93 → 100.50      | 1.203    | 5.9    |
| 4       | 35.41  | 36.07  | 46.35  | 6.60 → 23.99       | 80.36 → 102.73      | 1.203    | 21.6   |
| 8       | 19.22  | 19.83  | 24.77  | 7.30 → 25.08       | 83.17 → 105.69      | 1.203    | 40.4   |
| 10      | 19.30  | 19.29  | 24.51  | 8.33 → 29.79       | 98.10 → 128.38      | 1.203    | 40.8   |

Knot (frame ms):

| threads | before | 1x    | 4x    | rast cpu (1x → 4x) | shade cpu (1x → 4x) | shade/px | fps 4x |
|--------:|-------:|------:|------:|-------------------:|--------------------:|---------:|-------:|
| 1       | 67.86  | 68.87 | 90.37 | 3.41 → 14.36       | 41.24 → 51.39       | 1.136    | 11.1   |
| 4       | 18.78  | 18.61 | 23.95 | 3.77 → 14.76       | 42.05 → 50.93       | 1.136    | 41.8   |
| 8       | 10.53  | 10.45 | 13.33 | 3.93 → 15.68       | 42.15 → 52.70       | 1.136    | 75.0   |
| 10      | 10.08  | 10.95 | 13.07 | 4.63 → 18.13       | 51.62 → 61.52       | 1.136    | 76.5   |

4x MSAA costs +25% frame time on sanctuary at 8 threads (19.8 → 24.8 ms) and +28% on knot.
Single-thread sanctuary: raster CPU ×3.7 (+16.3 ms; four 64-trip kernels per block, the block
setup is shared), shading +21.6 ms (+27%) for 20% more evaluations: edge pixels also pay for the
grouping, a second triangle's cold setup and the float resolve. Setup +0.3 ms (wider bboxes).
The extra work scales like the rest of the tile stage (6.8× at 8 threads). `vecreport`: the
8×8 block kernel still vectorizes at width 4 in both variants.

The 1x path renders the same pixels but its shade CPU reads +3–4% (75.7 → 78.9 single-thread,
reproduced across alternating runs); the shading body moved into a function shared with the edge
resolve. Frame time at 8–10 threads is within noise.

Rejected: shading same-surface edge pixels once. Merging sample groups whose triangles share the
material, view depth (within 1%) and interpolated normal (within ~10°) cut sanctuary to 1.04
evaluations/px and 23.4 ms at 8 threads (−7%; knot unchanged at 8 threads), but visibly
re-aliased the knot's rim light, snow lines on the ridges and the checker floor, whose colour
edges follow triangle edges. Tolerances tight enough to keep the rim and snow (0.3%, ~0.6°)
gave 1.08 evaluations/px and still merged the coplanar checker floor; limiting merges to small
triangles (≤ 8 px) kept the floor but saved nothing (1.19). Exact per-triangle resolve stays.

### 2026-11-27 — `jungle` scene; procedural masonry, ground and leaf shading; clouds

New scene `jungle` (see README). Engine additions, all opt-in: `ShadingModel::kMossyStone` and
`kJungleGround`, `kFoliage` params for blotches / clump shading / normal jitter / translucency,
`Lighting::cloud_cover` and `Lighting::ambient_scale`. The new material code and the cloudy sky
are out of line (`TW_NOINLINE`), so `shade_point` for the existing materials is barely touched.
Sanctuary's last-frame hash is unchanged. Knot's differs in 3 of 921,600 pixels by one code value
(distant fogged ground): `-ffp-contract=fast` fuses a different multiply-add in the shared fog
tail of the now larger function. Hashes are compared within one build, so this is only rounding.

`headless` preset, 150 frames after 20 warmup, 4x MSAA, back to back. Existing scenes, "before" =
previous commit, frame ms:

| scene     | threads | before | after  | shade cpu before → after |
|-----------|--------:|-------:|-------:|-------------------------:|
| knot      | 1       | 90.93  | 92.08  | 51.66 → 52.63            |
| knot      | 8       | 13.98  | 13.85  | 55.63 → 55.58            |
| knot      | 10      | 14.56  | 13.57  | 69.25 → 64.56            |
| sanctuary | 1       | 172.54 | 172.95 | 102.47 → 103.33          |
| sanctuary | 8       | 27.60  | 25.00  | 117.44 → 107.13          |
| sanctuary | 10      | 25.07  | 24.20  | 129.18 → 127.05          |

Single-thread within 1.3% (noise level here); multi-thread rows vary more between runs than that.

Jungle (918k triangles submitted, ~250k rasterized, ~340k shadow setups):

| threads | frame ms | xform | shadow | setup | raster+shade | rast cpu | shade cpu | shade/px | fps  |
|--------:|---------:|------:|-------:|------:|-------------:|---------:|----------:|---------:|-----:|
| 1       | 327.23   | 3.62  | 47.08  | 29.56 | 246.97       | 91.32    | 144.63    | 1.269    | 3.1  |
| 4       | 87.93    | 1.55  | 14.66  | 8.51  | 63.20        | 94.23    | 146.40    | 1.269    | 11.4 |
| 8       | 48.67    | 1.30  | 8.85   | 5.14  | 33.38        | 99.42    | 152.42    | 1.269    | 20.5 |
| 10      | 46.19    | 1.38  | 8.35   | 4.89  | 31.57        | 115.24   | 177.72    | 1.269    | 21.6 |
| 10, 1x  | 32.67    | 1.39  | 8.31   | 4.86  | 18.11        | 31.64    | 129.78    | 1.000    | 30.6 |

About twice sanctuary's frame time. Raster CPU is 4× sanctuary's (3.6× the rasterized triangles,
mostly small leaf masses, and their many edge pixels: 1.27 evaluations/px). Shading CPU +40%:
leaves take six value-noise lookups per pixel (blotch, two clump octaves, three for the normal
jitter), masonry four plus hashes. Transform and setup scale with the 0.9M submitted triangles,
most of them foliage that is off-screen or under the canopy; per-cluster culling (ROADMAP) is the
obvious next step. Shadow casting already goes through low-detail proxies: foliage masses at
36 or 20 triangles each, the terrain at 120² cells sunk by one unit (151k fewer shadow-casting
triangles than the 300² terrain).

### 2026-11-27 — `castle` scene; bump-mapped masonry, polished metal, halos; tiled light culling

New scene `castle` (see README). Engine additions, all opt-in: `ShadingModel::kMasonry` (bump
mapping from an analytic height-field gradient), `kPolished`, `kWood`, `kFlame`; a night sky
(`Lighting::stars`); point-light halos (`Lighting::point_scatter`); `kMaxPointLights` 8 → 16; and
per-tile point-light culling, which applies to every scene with point lights. Last-frame hashes of
the 120-frame headless runs are unchanged for knot (0d1df73d22521969), sanctuary
(d0a287c3f9cb7711) and jungle (c682ad1294225e14); castle frames with culling forced off hash the
same as with it on.

Existing scenes, `headless` preset, 150 frames after 20 warmup, 4x MSAA, back to back, frame ms
(before = previous commit):

| scene     | threads | before | after  | shade cpu before → after |
|-----------|--------:|-------:|-------:|-------------------------:|
| knot      | 1       | 91.94  | 92.38  | 52.57 → 53.01            |
| knot      | 10      | 13.44  | 13.57  | 64.25 → 64.83            |
| sanctuary | 1       | 172.39 | 171.04 | 103.22 → 102.01          |
| sanctuary | 10      | 24.38  | 24.22  | 128.42 → 126.79          |

Within noise; knot has no point lights, sanctuary's six orbs each reach most of the plaza.

Castle (~235k triangles submitted, ~42k rasterized, ~130k shadow setups for 4 cascades and 16
cube maps), same settings:

| threads | frame ms | xform | shadow | setup | raster+shade | rast cpu | shade cpu | shade/px | fps  |
|--------:|---------:|------:|-------:|------:|-------------:|---------:|----------:|---------:|-----:|
| 1       | 293.94   | 1.19  | 36.04  | 6.15  | 250.55       | 20.09    | 230.43    | 1.068    | 3.4  |
| 4       | 76.12    | 0.62  | 10.24  | 1.79  | 63.46        | 20.53    | 232.87    | 1.068    | 13.1 |
| 8       | 40.52    | 0.59  | 6.07   | 1.03  | 32.82        | 21.30    | 240.10    | 1.068    | 24.7 |
| 10      | 42.30    | 0.65  | 6.10   | 1.07  | 34.47        | 28.89    | 309.80    | 1.068    | 23.6 |
| 10, 1x  | 35.02    | 0.63  | 5.86   | 0.92  | 27.61        | 6.82     | 264.22    | 1.000    | 28.6 |

Few triangles reach the screen, so raster is cheap; shading is ~90% of the frame. Where it goes,
single thread, shade CPU averaged over eight camera times along the loop (hall, dais, courtyard,
walls), before culling: everything 239.4 ms; without halos 175.2; without point-light shadows
189.9; without point lights (and so halos) 118.6; without moon shadows 218.3. Halos and point
lights are each about a quarter, half of that in cube-map lookups.

- Halos with one polynomial `fast_atan2` instead of two `std::atan`: 239.4 → 233.9 ms.
- Tiled light culling: 233.9 → 222.1 ms (−5%). Small because in the hall most torches reach most
  of what is in view; the bench frames (the opening shot down the whole hall, every light in view)
  gain least. Its cost, the depth min/max over a tile's four sample planes, is an integer
  reduction (`vectorized loop (vectorization width: 4, interleaved count: 4)`), well under 1% of
  shade CPU. The per-tile frustum test is 16 sphere-plane tests.

Kept as `ROADMAP` items: halos at half resolution, cube-map lookups in packets.

### 2026-11-27 — transparency (per-pixel k-buffer); stained glass and additive flames in `castle`

Scenes without transparent materials take the unchanged opaque path: the hashes of sanctuary,
knot, jungle and castle (before glass was added) at t = 50 s are bit-identical before and after.
`cover_block`, the transparent coverage kernel, is loop-vectorized at full width
(`vectorized loop (vectorization width: 16)`: byte masks, float compares); `raster_block` is
unchanged (width 4). `headless` preset, 1280×720, 4x MSAA, Apple M1 Pro (10 threads).

Knot (`tw_bench`, 200 frames, no transparency), two runs each, before → after:

| threads |        | frame ms      | raster+shade  | rast cpu      | shade cpu     |
|--------:|--------|--------------:|--------------:|--------------:|--------------:|
| 1       | before | 88.34, 90.66  | 73.14, 75.05  | 13.87, 14.23  | 50.70, 51.89  |
| 1       | after  | 86.25, 88.92  | 70.97, 73.24  | 13.94, 14.33  | 48.42, 49.88  |
| 8       | before | 13.40, 14.48  | 10.13, 11.04  | 15.50, 16.95  | 53.28, 57.90  |
| 8       | after  | 13.10, 13.30  | 9.84, 10.01   | 15.51, 15.86  | 50.81, 52.18  |

Within noise: one more pointer test per pixel and the tile-slot lookup.

Castle (`tw_bench --scene castle`, 60 frames; after = with stained-glass windows and additive
flames), before → after:

| threads | frame ms        | shadow        | raster+shade    | rast cpu      | shade cpu       | shade/px      |
|--------:|----------------:|--------------:|----------------:|--------------:|----------------:|--------------:|
| 1       | 281.62 → 281.10 | 34.79 → 34.02 | 239.63 → 239.85 | 19.49 → 19.43 | 220.11 → 220.41 | 1.068 → 1.078 |
| 8       | 40.03 → 39.59   | 6.08 → 5.90   | 32.30 → 32.05   | 21.31 → 21.17 | 235.62 → 233.53 | 1.068 → 1.078 |

The bench frames see little glass; the flames were already shaded. Where glass fills the view (the
headless app at t = 36 s, a south window close up, 30 frames, 10 threads): 39.74 → 43.23 ms
(+9%), 49 tiles with fragment lists, 78,885 fragments (8.6% of the pixels). Glass costs more than
an opaque surface: it runs its own point-light loop lit from both sides, with cube-map lookups on
whichever side each light is.

### 2026-11-27 — `sanctuary`: semi-transparent crystals and orbs

Crystal clusters, spires and the shard ring (`kCrystal`, two-sided, opacity 0.45, still casting
through their own mesh as shadow proxy) and the six orbs (`kEmissive`, opacity 0.6, no longer
casting) are blended. ~30–55k fragments per frame in ~55–65 tiles. `tw_bench --scene sanctuary`,
60 frames, 1280×720, 4x MSAA, two runs each, before → after:

| threads |        | frame ms        | shadow        | raster+shade    | rast cpu      | shade cpu       | shade/px |
|--------:|--------|----------------:|--------------:|----------------:|--------------:|----------------:|---------:|
| 1       | before | 168.22, 165.77  | 25.86, 25.21  | 133.49, 131.86  | 22.07, 21.78  | 99.82, 98.68    | 1.200    |
| 1       | after  | 166.90, 168.84  | 23.83, 24.28  | 135.07, 136.47  | 22.63, 22.90  | 101.19, 102.15  | 1.234    |
| 8       | before | 25.10, 24.85    | 4.85, 4.86    | 18.42, 18.17    | 25.35, 24.83  | 107.25, 105.34  | 1.200    |
| 8       | after  | 24.91, 25.26    | 4.69, 4.78    | 18.45, 18.67    | 25.69, 25.97  | 106.88, 108.42  | 1.234    |

Frame time within noise: fragment raster (+~1 ms rast cpu) and fragment shading (+~2% shade cpu,
+0.034 evaluations per pixel) are paid for by the orbs leaving the shadow maps (−1.5 ms shadow).

### 2026-11-27 — `engine/` cleanup pass (shared helpers, hoisted per-frame constants)

Mostly structural: shared smoothstep / integer hash / kTwoPi, one point-light falloff helper for
the three surface loops, one MSAA sample grouping and centroid helper for both resolve paths,
shared raster tile span and block classification for the opaque and fragment rasterizers, one
binning helper for the main and shadow passes, and `MeshInstance::casts_shadow` instead of the
castle's degenerate no-shadow proxies. Small hoists: the half vector is computed once per shaded
point (masonry, water and polished metal recomputed it), the height-fog camera term and the
per-light halo fade once per tile, and distant leaves / jungle ground skip noise whose weight has
faded to exactly zero. All four scenes keep their headless last-frame hash (`--frames 1 --start 7`).
Kept as they were because they would change bits under `-ffp-contract=fast`: wood's faded grain
noise, and a precomputed |camera → light|² in the halo integral.

`tw_bench --scene <s> --threads 1,8 --frames 60`, 1280×720, 4x MSAA, two interleaved runs each,
before → after (frame ms / shade cpu ms):

| scene     | threads | frame ms                       | shade cpu                      |
|-----------|--------:|-------------------------------:|-------------------------------:|
| castle    | 1       | 291.15, 290.94 → 280.32, 301.68 | 227.38, 227.47 → 218.09, 234.61 |
| castle    | 8       | 40.19, 40.20 → 39.06, 41.81     | 237.44, 237.30 → 228.91, 243.42 |
| jungle    | 1       | 335.05, 331.36 → 324.13, 330.64 | 144.86, 144.84 → 141.89, 144.81 |
| jungle    | 8       | 49.88, 51.02 → 47.59, 49.24     | 154.49, 156.04 → 147.07, 151.32 |
| sanctuary | 1       | 173.56, 192.90* → 186.13, 172.51 | 104.96, 109.97* → 114.07, 105.13 |
| sanctuary | 8       | 25.73, 38.19* → 25.24, 27.06    | 110.66, 143.54* → 109.51, 117.74 |

\* a system hiccup during that run. Net: within run-to-run noise (±5%); castle and jungle lean a
few percent faster, nothing regressed. Raster CPU unchanged (the 64-trip block kernels are
untouched).

### 2026-11-27 — `tree` scene; procedural tree generator, bark and meadow shading, thin leaves

New scene `tree` (see README) and generator `demo/tree_gen.*`: space-colonization skeleton
(attraction points in a lobed crown envelope with gaps, nearest-node search through a uniform grid,
only newly grown nodes re-tested per round), pipe-model radii, chains meshed as generalized
cylinders with parallel-transport frames, individual leaf blades (4 triangles, single-sided,
two-sided material) with a 1-triangle, both-windings shadow proxy each. The hero oak has ~15k
nodes, ~2.9k tips and ~68k leaves and grows in well under a second, single-threaded. Its 15
largest limbs are separate instances that sway about where they leave the trunk.
Engine additions, all opt-in: `ShadingModel::kBark`, `kMeadow`, and `kFoliage` `param[3]`
(light transmitted through thin blades, shadow looked up on the lit side). The transmission term
is added in `shade_point` after `shade_leaves` returns rather than inside it: with
`-ffp-contract=fast` the extra code in `shade_leaves` changed FMA fusion and one jungle pixel by
one LSB. Last-frame hashes at t = 50 s are unchanged against the previous commit for sanctuary
(9927e2f404dc46bd), knot (a24fda43217851f6), jungle (43894e399e6a14c4) and castle
(8baff585dd3daf7c).

Sanctuary, 10 threads, 150 frames after 20 warmup, 4x MSAA (before = previous commit; machine
under load from other jobs): 24.92 → 24.26 ms, shade cpu 131.57 → 130.00 ms. Within noise.

Tree (~801k triangles submitted, ~406k rasterized, ~273k shadow setups for 4 cascades), same
settings:

| threads | frame ms | xform | shadow | setup | raster+shade | ao   | rast cpu | shade cpu | shade/px | fps  |
|--------:|---------:|------:|-------:|------:|-------------:|-----:|---------:|----------:|---------:|-----:|
| 1       | 287.99   | 5.83  | 33.92  | 30.96 | 217.28       | 9.40 | 61.20    | 146.64    | 1.436    | 3.5  |
| 10      | 46.00    | 4.86  | 6.29   | 6.09  | 28.75        | 1.36 | 77.27    | 183.32    | 1.436    | 21.7 |

Raster cpu is a larger share than in the other scenes: most leaf blades cover a few pixels, so
each costs a setup and a small-triangle raster for little shading. Leaf shadow proxies were cut
from 4 to 2 triangles per leaf during tuning (shadow ≈ 15 → 7 ms at 10 threads, single frames).

### 2026-11-28 — `tree` scene: a grass meadow

New generator `demo/grass.*`: a square tile of tufted grass (jittered-grid tufts of 5–10 curved,
tapered blades leaning out of the tuft; a fifth of the tufts send up a stalk with a seed head) in
4 layers of 1/8, 1/8, 1/4 and 1/2 of the tufts (random tuft order, so every layer covers the tile
evenly). The scene lays ~650 patches of 4 m over the knoll as instances of 4 tile variants (quarter
turns, per-patch height, tilted onto the ground's slope by a shear), one instance per layer for the
blades and one for the stalks. Each frame (`TreeScene::update_grass`) a patch out of a
conservative view cone or beyond 56 m draws nothing; otherwise each blade layer's height follows a
smoothstep of the distance, so the meadow thins out by its layers shrinking into the ground one
after another (8–20 m, 15–29 m, 24–40 m, 38–56 m), and the gusts lean it (a shear along the wind).
Stalks stay at full height out to the last band. Grass casts no shadows (the maps cannot resolve
blades, and it would double their cost) but receives them. New `ShadingModel::kGrass` shares the
meadow's colouring with `kMeadow` (`meadow_tone`). Last-frame hashes at t = 7 s and 50 s are
unchanged against the previous commit for sanctuary, knot, jungle and castle.

A first version switched each patch between meshes with fewer tufts (and wider, coarser blades) at
distance thresholds: 57–59 ms at 10 threads, but whole 4 m squares visibly changed texture as the
camera passed a threshold. Shrinking layers never switch a visible mesh (a layer is dropped below
2% of its height), and the bands are 12–18 m wide, three or more patches, so neighbouring patches
differ little. It costs more because a shrinking layer still draws all its blades: the layers seen
furthest off (the first three) have blades of 3 triangles instead of 5 to make up some of that
(−0.8 ms). Stalks needed to be wider than life (9 mm, heads 32 mm) to stay visible at 10–30 m;
the switching version had got that from its widened far blades.

`tw_bench --scene tree --threads 1,10 --frames 150` (+20 warmup), 1280×720, 4x MSAA, two runs each
(machine under load from other jobs, load average 5–7); before = previous commit:

| threads |        | frame ms       | xform      | setup        | raster+shade   | rast cpu       | shade cpu      | shade/px | fps        |
|--------:|--------|---------------:|-----------:|-------------:|---------------:|---------------:|---------------:|---------:|-----------:|
| 1       | before | 280.26, 286.61 | 5.71, 5.82 | 29.44, 30.12 | 213.05, 217.56 | 60.07, 61.16   | 143.77, 146.89 | 1.436    | 3.6, 3.5   |
| 1       | after  | 394.44, 396.83 | 9.39, 9.33 | 46.24, 46.59 | 305.40, 307.36 | 96.49, 97.23   | 197.68, 198.75 | 1.779    | 2.5, 2.5   |
| 10      | before | 45.06, 45.13   | 4.67, 4.72 | 5.78, 5.79   | 28.41, 28.43   | 74.98, 75.26   | 179.42, 179.30 | 1.436    | 22.2, 22.2 |
| 10      | after  | 64.43, 64.52   | 8.63, 8.51 | 8.78, 8.82   | 40.43, 40.54   | 124.18, 125.15 | 248.49, 250.21 | 1.779    | 15.5, 15.5 |

~1.26M triangles submitted (+~460k), ~630k rasterized (+~230k); shadow setups unchanged. Most of
the cost is per pixel: blades about a pixel wide make most meadow pixels MSAA edge pixels, so they
are shaded ~1.78 times instead of ~1.44, and the raster walks many small triangles.

### 2026-11-28 — shadow PCF: texel weights without a weight array

A shade-stage profile (sampling plus temporary counters, all four lit scenes) put sun shadow
filtering (`sun_visibility`, a 4×4-texel tent) at 11–19% of shade CPU in every scene. Part of it
was `shadow_pcf`'s weight arrays: the loop that filled `wx`/`wy` with ones compiled to two
`memset_pattern16` library calls per lookup, and the taps then reloaded the weights from the stack.
The weights are now a select on the constant texel index (`1 - f`, `1`, …, `f`), which folds into
the unrolled taps. Same weights, same summation order: all 25 headless hashes (sanctuary, knot,
jungle, castle, tree at t = 7, 50 and 80 s; `--msaa 1` at t = 36 s; 3 threads at t = 20 s) are
unchanged, and `sun_visibility` contains no calls any more.

Microbenchmark of the filter alone (2M scanline-coherent lookups, best of 7): 4×4 sun tent
16.4 → 14.0 ns, 2×2 cube-map lookup 6.1 → 5.8 ns, results bit-identical.

`tw_bench --scene <s> --threads 1,8 --frames 60` (+20 warmup), 1280×720, 4x MSAA, `headless`
preset, before/after interleaved, median of 3 runs (frame ms / shade cpu ms):

| scene     | threads | before          | after           | shade cpu |
|-----------|--------:|----------------:|----------------:|----------:|
| castle    | 1       | 280.57 / 218.62 | 275.76 / 213.74 | −2.2%     |
| castle    | 8       | 39.05 / 228.26  | 39.11 / 227.91  | noise     |
| jungle    | 1       | 321.11 / 140.14 | 318.11 / 137.63 | −1.8%     |
| jungle    | 8       | 47.71 / 147.65  | 48.24 / 147.12  | noise     |
| sanctuary | 1       | 172.70 / 105.11 | 167.18 / 101.03 | −3.9%     |
| sanctuary | 8       | 26.58 / 109.84  | 25.04 / 106.96  | −2.6%     |
| tree      | 1       | 392.61 / 196.69 | 388.20 / 192.88 | −1.9%     |
| tree      | 8       | 64.14 / 201.92  | 64.34 / 201.58  | noise     |

Raster cpu and the shadow pass are unchanged. Tried and dropped: when a 2×2 cube-map footprint
lies within one 8-texel block row (7 times in 8), derive the second column index from the first.
1.2 ns faster per lookup in the microbenchmark, but castle shade cpu went 213.7 → 223.0 ms
(1 thread, all 3 runs), likely a mispredicted branch on real cube-map lookups. The same branch for
the 4×4 tent (fits a block 5 times in 8) gained nothing even in the microbenchmark.

### 2026-11-28 — `castle` point lights: where the time goes; halo lookups without a normal offset

Castle's point lights cost 44% of its shading. Measured by switching parts off (1 thread, shade cpu
208 ms): point lighting 56 ms, of which cube-map lookups 31 ms (~2.7 per shaded point, ~11.6 ns
each); halos 35 ms, of which lookups 22 ms (~1.4 per shaded point, ~16 ns each). The lookups are
bound by their dependency chain (face selection, two divides, the 2×2 filter), not by memory:
pointing every lookup at one 1.5 MB cube map instead of 16 saves only ~1.5%.

Kept: halo lookups (`point_scatter`) call `point_visibility_at`, which skips the normal offset that
`point_visibility` applies to surface points; halos passed a zero normal, three multiply-adds on
the lookup's critical path for nothing. All 25 headless hashes are unchanged.

`tw_bench --scene <s> --threads 1,8 --frames 60` (+20 warmup), 1280×720, 4x MSAA, `headless`
preset, before/after interleaved, median of 3 runs (frame ms / shade cpu ms):

| scene     | threads | before          | after           |
|-----------|--------:|----------------:|----------------:|
| castle    | 1       | 273.47 / 211.22 | 270.18 / 208.10 |
| castle    | 8       | 38.43 / 222.62  | 37.68 / 217.32  |
| sanctuary | 1       | 164.39 / 98.77  | 167.44 / 100.69 |
| sanctuary | 8       | 24.66 / 104.86  | 24.56 / 104.55  |

Jungle and tree (no point lights) are within ±1%. Sanctuary at 1 thread is 1–2% slower in all
three runs and level at 8 threads; the change shortens code it runs, so this is likely code
placement, the size of effect seen elsewhere in this pass.

Tried and dropped, all bit-identical (castle, 1 thread, shade cpu, interleaved):
- In-range light mask first, without branches, then loop over those lights: +4%. Neighbouring
  pixels see the same lights in range, so the range branch predicts well.
- Face coordinates by selects instead of the `kCubeFaces` table and three dot products (each face
  axis is a signed unit vector, so the values are the same): +7% in place, although a
  microbenchmark of the lookup alone shows no difference (12.3 ns both). Not explained.
- No early exit on a shadow lookup that returns 0 (multiply by it instead): no change.
- Leaving lights whose halo is faded to zero (camera inside it) out of the tile's halo mask: exact,
  but castle's flythrough never brings the camera that close, so it never triggers.
- Halo shadows at a quarter of the pixel rate (changes pixels). When the surface lies beyond the
  view ray's closest point to the light, the halo's shadow lookup depends on the ray alone, so it
  was taken on a per-tile lattice at every other pixel corner (filled on demand, shared values on
  tile edges, deterministic) and interpolated. Plain interpolation stair-stepped sharp shaft edges
  next to a near torch (up to 194 levels in a few hundred pixels); falling back to the exact lookup
  where the four corners differ by more than 1/256 left at most 12 changed pixels per frame. It
  removed 54% of halo lookups (1.22M → 0.56M per frame: 0.21M lattice fills, 0.34M rays ending in
  front of the closest point, 5k edge fallbacks), yet castle shade cpu went 205 → 215 ms (with the
  fallback; 214 ms without). Switching the lookups off had suggested ~16 ns each, but in place they
  overlap with the surrounding work, while the lattice's corner checks and interpolation sit on
  every far-case evaluation.

### 2026-11-28 — `tree`: edge pixels shade a surface's adjacent triangles once (opt-in)

In `tree` 70% of shading evaluations came from MSAA edge pixels (451k edge pixels at t = 50 s,
2.7 evaluations each), because blades, leaves and the finely tessellated ground put a triangle
edge in most pixels. Half the same-pixel triangle pairs share a material, and when they also
share depth and normal at the pixel centre they are adjacent triangles of one surface: 68% of
those pairs shade within one code value of each other.

New `MaterialDesc::merge_edges` (off by default): `resolve_edge_pixel` shades a sample group
with an earlier group of the same material when their triangles agree at the pixel centre in
depth (0.2%, from the screen-linear depth planes) and normal (~8°, from the unnormalized normal
planes; no divide or square root), weighting it by both coverages. Silhouettes, crossings and
material boundaries stay supersampled. This is the merge rejected under "4x MSAA" above, made
opt-in: everywhere it re-aliased the knot's rim light, sanctuary's snow lines and the checker
floor (it did again here at these tolerances), while in `tree` no difference is visible at
normal scale. `tree` enables it for all its materials; per frame it saves ground 115k, leaves
67k, grass and stalks 37k, bark 19k evaluations. Every other scene, and `tree` with `--msaa 1`,
keeps its headless hashes; `tree` renders the same for 1, 3 and 10 threads.

`tw_bench --scene <s> --threads 1,8 --frames 60` (+20 warmup), 1280×720, 4x MSAA, `headless`
preset, before/after interleaved, median of 3 runs (frame ms / shade cpu ms):

| scene     | threads | before          | after           | shade/px      |
|-----------|--------:|----------------:|----------------:|--------------:|
| tree      | 1       | 390.96 / 194.16 | 370.24 / 173.21 | 1.777 → 1.520 |
| tree      | 8       | 64.92 / 203.48  | 61.34 / 179.02  | 1.777 → 1.520 |
| castle    | 1       | 272.87 / 209.46 | 274.39 / 210.47 |               |
| castle    | 8       | 38.05 / 219.15* | 37.83 / 218.09* |               |
| jungle    | 1       | 322.36 / 139.00 | 321.35 / 139.46 |               |
| jungle    | 8       | 48.33 / 146.91  | 48.18 / 147.44  |               |
| sanctuary | 1       | 169.15 / 101.19 | 169.57 / 101.45 |               |
| sanctuary | 8       | 26.04 / 110.79  | 25.77 / 109.68  |               |

\* Castle at 8 threads: median of a separate 4-round interleaved rerun (frame ms before 38.07,
38.02, 38.69, 38.00; after 38.00, 37.65, 42.89, 37.42). In the main run two "after" rounds came
out 8% slower with raster cpu, which this change does not touch, 8% slower too. Raster cpu and
the shadow pass are unchanged in every scene.

### 2026-11-28 — raster: block kernel over the bounding box's rows only

Tree rasterizes ~693k triangle-tile pairs per frame at 4x MSAA. 36% take the small-triangle path
(bounding box ≤ 3×3 pixels); the rest ran the 64-pixel block kernel 3.0M times (per block and
sample), only 4.3k of them on a block fully inside the triangle: bounding boxes are mostly 5–25
pixels, so each run tested 64 pixels for a triangle a few rows tall. `raster_block` now takes the
rows of the block inside the triangle's bounding box (the bound the small path already relies on)
and loops over just those rows' elements. It stays one flat loop with x and y derived from the
index: nested row/column loops let the compiler round `dzdy * y` once per row instead of fusing it
into a multiply-add, which changed depth bits (one of 25 headless hashes differed). As written,
all 25 hashes are unchanged. `vecreport`: the kernel is vectorized at width 4 in all six variants
(as a counted loop instead of fully unrolled, so fewer NEON instructions in the binary). Shadow
maps use the same kernel (depth only) and gain a little too.

`tw_bench --scene <s> --threads 1,8 --frames 60` (+20 warmup), 1280×720, 4x MSAA, `headless`
preset, before/after interleaved, median of 3 runs (frame ms / raster cpu ms):

| scene     | threads | before         | after          | frame  |
|-----------|--------:|---------------:|---------------:|-------:|
| tree      | 1       | 363.27 / 94.84 | 330.21 / 63.29 | −9.1%  |
| tree      | 8       | 61.12 / 101.40 | 56.68 / 69.02  | −7.3%  |
| jungle    | 1       | 313.36 / 89.16 | 284.49 / 63.26 | −9.2%  |
| jungle    | 8       | 46.41 / 95.97  | 42.53 / 69.03  | −8.4%  |
| knot      | 1       | 84.18 / 14.05  | 79.13 / 8.98   | −6.0%  |
| knot      | 8       | 12.68 / 15.72  | 11.99 / 10.47  | −5.4%  |
| sanctuary | 1       | 164.74 / 22.74 | 160.22 / 19.16 | −2.7%  |
| sanctuary | 8       | 24.36 / 25.71  | 23.73 / 21.82  | −2.6%  |
| castle    | 1       | 267.42 / 19.76 | 264.01 / 16.54 | −1.3%  |
| castle    | 8       | 37.32 / 21.27  | 36.81 / 17.87  | −1.4%  |

Shade cpu unchanged everywhere; shadow 0 to −7% (jungle 8.53 → 8.05 ms at 8 threads).

### 2026-11-28 — setup: exact frustum reject before gathering; no false sharing on setup arrays

Tree submits 1.26M triangles per frame and sets up 632k. 534k are trivially rejected (all three
vertices outside one frustum plane), 80k are back faces, 12k have zero area. Each rejected
triangle still gathered its three vertices' ten attributes (30 indexed loads) before
`clip_and_setup` looked at its positions.

- The transform stage now writes each main-view vertex's outcode (`vertex_outcodes`: the trivial
  reject's own comparisons; NaN is never outside) to a byte per vertex, and ANDs them per range
  through per-chunk slots (chunk boundaries do not depend on the thread count, AND does not depend
  on order). Setup skips a range whose vertices all lie outside one plane (tree: 314 ranges, 148k
  triangles) and rejects a triangle whose three codes share a bit before gathering anything.
  Every skipped triangle is one `clip_and_setup` returns 0 for, so ids and pixels are unchanged.
- Main-view setups are written straight into the chunk's array (`AlignedArray`, uninitialized
  growth) instead of being built in a local buffer and copied (200 bytes per setup).
- Both setup passes keep each chunk's count and write pointer in locals and touch the array only to
  grow it (only while a scene grows) and once at the end. `push_back` on per-chunk `std::vector`s
  updated an end pointer per setup on cache lines shared between chunks: false sharing. A first
  version of the in-place write that resized the array around every triangle made setup at 8
  threads 34% slower; the local count turned it into the largest gain here. The shadow pass
  (`DepthSetup`, still copied from its clip buffer) gets the same treatment.

All 25 headless hashes are unchanged; `tsan` build: 39 tests and an 8-thread tree render without
warnings.

`tw_bench --scene <s> --threads 1,8 --frames 60` (+20 warmup), 1280×720, 4x MSAA, `headless`
preset, before/after interleaved, median of 3 runs (frame / setup / shadow, ms):

| scene     | threads | before                 | after                  | frame  |
|-----------|--------:|-----------------------:|-----------------------:|-------:|
| tree      | 1       | 329.54 / 45.64 / 31.05 | 319.60 / 34.38 / 31.50 | −3.0%  |
| tree      | 8       | 57.11 / 9.07 / 7.15    | 51.47 / 5.11 / 5.39    | −9.9%  |
| jungle    | 1       | 283.96 / 29.08 / 41.39 | 278.00 / 22.33 / 41.77 | −2.1%  |
| jungle    | 8       | 42.68 / 5.06 / 8.09    | 39.23 / 3.21 / 6.46    | −8.1%  |
| knot      | 1       | 78.68 / 5.58 / 9.11    | 78.62 / 5.26 / 9.29    | 0%     |
| knot      | 8       | 11.98 / 1.06 / 2.02    | 11.20 / 0.76 / 1.54    | −6.5%  |
| sanctuary | 1       | 159.85 / 7.29 / 22.42  | 158.12 / 5.23 / 22.59  | −1.1%  |
| sanctuary | 8       | 23.74 / 1.34 / 4.49    | 22.97 / 0.84 / 4.12    | −3.2%  |
| castle    | 1       | 263.80 / 6.18 / 34.09  | 261.30 / 3.67 / 34.22  | −0.9%  |
| castle    | 8       | 36.84 / 1.06 / 5.90    | 36.07 / 0.60 / 5.52    | −2.1%  |

Transform is 3–11% slower (the outcode pass; tree 9.22 → 9.80 ms at 1 thread), and the shadow
pass 0.4–2% slower at 1 thread: at 8 threads both setup passes win far more than that.

### 2026-11-28 — transform: one parallel_for for all instance ranges

Tree's transform took 9.8 ms at 1 thread and still 8.2 ms at 8: it ran one `parallel_for` per
instance range, and tree has 5305 ranges (grass patches per tuft layer, limbs, leaf groups), most
of a few hundred vertices, so the stage was fork-join overhead. `transform` now cuts the ranges
into segments of at most `kVertexGrain` vertices, packs consecutive segments into pieces of at most
`kVertexGrain`, and runs one `parallel_for` over the pieces. The partition depends only on the
vertex counts; each vertex gets the same math (per-range `view_proj * model` computed once, as
before), and each segment's outcode AND lands in its own slot, combined per range afterwards. All
25 headless hashes are unchanged; `tsan`: 39 tests and an 8-thread tree render without warnings.

`tw_bench --scene <s> --threads 1,8 --frames 60` (+20 warmup), 1280×720, 4x MSAA, `headless`
preset, before/after interleaved, median of 3 runs (frame / transform, ms):

| scene     | threads | before        | after         | frame   |
|-----------|--------:|--------------:|--------------:|--------:|
| tree      | 8       | 51.50 / 8.23  | 45.42 / 2.04  | −11.8%  |
| jungle    | 8       | 39.37 / 1.36  | 38.71 / 0.82  | −1.7%   |
| castle    | 8       | 36.21 / 0.59  | 35.81 / 0.28  | −1.1%   |
| sanctuary | 8       | 23.00 / 0.43  | 22.76 / 0.21  | −1.0%   |
| knot      | 8       | 11.31 / 0.11  | 11.25 / 0.11  | noise   |

At 1 thread every scene is unchanged (tree 9.80 ms transform both ways). Knot has two ranges, so
nothing changes there (one of its "before" runs came out 13% slower in every stage).

### 2026-11-28 — shadow pass: orthographic setup without divides; light space only for casters

Tree's shadow pass (4 cascades) took 31.9 ms at 1 thread: setup 22.4 ms, raster 10.4 ms. Of the
setup, 14 ms went to 665k `clip_and_setup_depth` calls (~21 ns each) for 220k caster triangles
facing away from the sun; 353k of those calls produce nothing (tiny leaf proxies in the coarse
cascades: zero snapped area or no texel centre covered).

- Sun cascades are orthographic: w = 1 at every vertex, and clipping keeps it (1 + (1 − 1)·t).
  `clip_and_setup_depth_ortho` sets them up with `setup_triangle<..., kOrtho>`, which takes 1 / w
  as 1 instead of dividing: the same values (x · 1 = x), without three divides on the path to the
  snapped vertices of every candidate. Point-light cube faces keep the perspective path.
- The transform computes light-space coordinates only for ranges that cast: only those are read by
  the shadow setup. In tree that skips 1.45M of 1.91M vertices (grass casts no shadow).

All 25 headless hashes are unchanged; `tsan`: 39 tests and an 8-thread tree render without
warnings. Tried and dropped: an exact "would emit nothing" pre-test in the caller (the setup's own
clip-plane, snap, area and bounding-box tests on shared helpers) cost about what it saved, since
accepted triangles then snap twice (shadow +2%, and main setup +2.5% from the refactor);
writing shadow setups in place instead of copying from the clip buffer made no measurable
difference.

`tw_bench --scene <s> --threads 1,8 --frames 60` (+20 warmup), 1280×720, 4x MSAA, `headless`
preset, before/after interleaved, median of 3 runs (shadow / transform, ms):

| scene     | threads | before         | after          | shadow |
|-----------|--------:|---------------:|---------------:|-------:|
| tree      | 1       | 31.87 / 9.84   | 29.84 / 9.03   | −6.4%  |
| tree      | 8       | 5.40 / 2.03    | 5.11 / 1.76    | −5.4%  |
| knot      | 1       | 9.37 / 0.31    | 8.68 / 0.31    | −7.4%  |
| knot      | 8       | 1.53 / 0.11    | 1.45 / 0.11    | −5.2%  |
| jungle    | 1       | 42.21 / 3.85   | 40.73 / 3.57   | −3.5%  |
| jungle    | 8       | 6.48 / 0.83    | 6.22 / 0.74    | −4.0%  |
| sanctuary | 1       | 22.90 / 0.74   | 22.52 / 0.72   | −1.7%  |
| sanctuary | 8       | 4.10 / 0.21    | 4.04 / 0.20    | −1.5%  |
| castle    | 1       | 34.70 / 1.24   | 34.12 / 1.21   | −1.7%  |
| castle    | 8       | 5.49 / 0.29    | 5.41 / 0.28    | −1.5%  |

Frame at 8 threads: tree 45.31 → 44.79 ms (−1.1%), jungle 38.71 → 38.45, the others within 0.5%.
The rest of tree's shadow setup is the arithmetic the exact output needs; its raster already uses
the row-limited block kernel.

### 2026-11-28 — `tree` shading: tried and dropped

Tree's shading at 1 thread (~175 ms shade cpu) splits into edge pixels (`resolve_edge_pixel`
with `shade_point` inlined, ~21% of all samples; ~74 ns per evaluation against ~24 ns in
interior pixels), sun PCF (7%), the cloudy sky (6%), meadow/grass/leaves (5/4/3.5%), interior
pixels (4%) and SSAO (3.5%). Nothing below was kept:

- Shading all of a material's triangles in an edge pixel once, crossing ones included (an
  `EdgeMerge::kMaterial` level beside the same-surface merge, for grass blades and stalks):
  deterministic, other scenes unchanged, shades per pixel 1.520 → 1.427, shade cpu −6% at 1
  thread (frame −3%) and −4% at 8 (frame within noise). But at t = 50 s ~38k pixels moved by 8
  code values or more, nearly all in the near grass: each pixel takes one blade's tone instead of
  the mean of the blades crossing it, so the meadow turns grainy up close (and would shimmer as it
  sways). Most remaining edge groups are grass against ground, sky or leaves, which stay
  supersampled by design, hence the small gain.
- `TriSetup` aligned to 64 bytes (size 196 → 256), to test whether edge pixels stall on the
  setups of their many tiny triangles: shade cpu +1.5%. Cache lines are not the main cost there.
- Exact early-out from the clouds' fBm once the remaining octaves cannot lift the density above
  the coverage threshold (alpha is exactly 0 below it): sound, but one sky pixel changed by one
  code value. Restructuring the octave loop changed which multiply of `1.6f * x + 1.2f * y` the
  compiler fuses into a multiply-add (`-ffp-contract=fast`), so later octaves sample slightly
  different coordinates.
- Skipping the meadow's fine noise where its weight has faded to exactly 0 (beyond 90 m, 46% of
  meadow evaluations): exact, but within run-to-run noise.

### 2026-11-28 — `tree` SSAO: where the time goes (nothing changed)

SSAO is ~1.9 ms of tree's ~50 ms frame at 8 threads (3.7%) and 11.1 ms at 1 thread. Measured
at 1 thread by switching parts off (output wrong, timing only): the blur pass 2.2 ms, the
per-texel work before the samples ~0.4 ms, the 12-sample loops of `ssao_tile` ~8.5 ms. Of those,
the depth gathers are 0.85 ms; the per-sample `near / depth` divides, the occlusion term's square
root and divide, and the normal read from each texel's `TriSetup` cost nothing measurable. So a
precomputed full-resolution view-depth plane (one divide per pixel instead of per sample, exact)
would gain nothing. `vecreport`: the sample-position and occlusion loops are vectorized at width
4; the gather loop and the blur's weighted sum are scalar (the blur's sum keeps its order to stay
exact). What is left is vectorized arithmetic. Faster variants change pixels (8 samples instead
of 12, a separable blur, quarter-resolution AO) for at most ~1–1.5% of tree's frame each.

### 2026-11-28 — `jungle` raster: hierarchical depth bounds (tried and dropped)

Jungle's raster cpu at 1 thread is ~64 ms, 45 ms of it in the 8×8 block kernel (measured by
skipping the kernel). Per frame it makes 230k triangle-tile calls (5% on the small path) and 2.35M
kernel runs (per block and sample): 64% of them write nothing, and 43% are runs where the
triangle's nearest depth over the block is behind the farthest depth already stored there
(foliage behind foliage).

So the raster kept, per tile and sample, a lower bound on the stored depth (0 when cleared; depth
only ever rises, so a stale bound stays valid) and skipped a kernel run when the triangle's depth
plane over the run's rows, evaluated at the four corners and raised by a relative 2^-19 (more
than any multiply-add fusion difference from the kernel's own evaluation), was at or behind it:
such a run passes no sample under the GREATER test. Every variant kept all 25 headless hashes.
Raster cpu at 1 thread against the current code:

| variant                                                         | jungle | castle | tree   | knot  |
|-----------------------------------------------------------------|-------:|-------:|-------:|------:|
| a bound per block row, recomputed after each run (float min)     | +24%   |        |        |       |
| the same, integer min over the bits (vectorizes)                 | +6%    |        |        |       |
| per row, raised to the minimum the kernel tracked as it wrote    | +9%    |        |        |       |
| one bound per block, 64-wide integer min after each run          | −4%    | −41%   | +12%   | +4%   |
| per block, refreshed only after runs of ≥ 4 / 8 rows             | −4% / −3% |      | +9% / +8% | +4% / +9% |
| per block, only for triangles covering ≥ 64 pixels of the tile   | ±0%    | −30%   | +5%    | +5%   |

The per-row bounds rejected 49% of jungle's runs, yet keeping them cost as much as the kernel work
they saved: the kernel is already vectorized and limited to the triangle's rows. The last variant
slows tree and knot although their small triangles skip the bounds entirely, so the cost is also
in the larger raster function itself. Only castle (walls behind walls) gains clearly, and raster
is ~6% of its frame (frame −3%); worth revisiting only as an opt-in that leaves the shared kernel
path untouched.

### 2026-11-28 — `jungle` shading: where the time goes (nothing changed)

Shading is about half of jungle's samples at 1 thread (sampling profile): leaves 981, the shared
per-point body 914 in interior pixels (`shade_tile`) and 761 in edge pixels
(`resolve_edge_pixel`), sun PCF 825, mossy stone 477, SSAO 392, cloudy sky 365, jungle ground 343,
`sinf` and `expf` 244 together. No exact saving worth taking was found:

- Leaves run two `sinf` and up to six 3D noises per evaluation. The clump noise already skips
  itself where its weight fades to exactly 0; the normal-jitter noise (three `value_noise3`) could
  do the same beyond 130 m, but only 3–12% of leaf evaluations are that far (t = 7, 50, 80 s), so
  under 1% of shading.
- The ground already skips its detail noises and its canopy noise where their weights are exactly
  0; the mossy stone's noises feed terms whose weights never reach exactly 0.
- The shared body's two `expf` (height fog) are both needed, and nothing else in it repeats.

Larger savings change pixels (fewer noise octaves or cheaper leaf variation, a cheaper sun filter,
clouds at a lower rate), as in `tree`.

### 2026-11-29 — `castle` raster: hierarchical depth bounds as an opt-in

The per-block depth bounds tried for jungle (entry above) cut castle's raster by ~40% but slowed
scenes of small triangles, partly through the larger shared raster code. They are now opt-in per
scene, `Lighting::depth_bounds`, with castle turning them on (walls, towers and floors hide each
other in large triangles), behind their own entry point `raster_triangle_samples_in_tile_bounded`
and template instantiation (`raster_in_tile<..., kBounds = true>`): the plain entry point and its
code are as before, and the pipeline picks one per tile. The tile job keeps the per-sample bounds
on its stack (64 floats per sample, cleared with the tile). A first version that passed an optional
pointer through the plain entry point still cost tree and knot 1–2% of raster cpu; the separate
entry point brought them back to the baseline (tree 64.21/64.25/64.29 → 64.31/64.32/64.18 ms).

All 25 headless hashes are unchanged; a new test (`raster_depth_bounds_do_not_change_output`)
rasterizes 400 overlapping triangles at random depths with 4x MSAA and compares every sample's
depth and visibility with and without bounds (and that the bounds did rise); `tsan`: 40 tests
and an 8-thread castle render without warnings.

`tw_bench --scene <s> --threads 1,8 --frames 60` (+20 warmup), 1280×720, 4x MSAA, `headless`
preset, before/after interleaved, median of 3 runs (frame / raster cpu, ms):

| scene     | threads | before         | after          |
|-----------|--------:|---------------:|---------------:|
| castle    | 1       | 260.72 / 16.51 | 252.82 / 9.38  |
| castle    | 8       | 35.63 / 17.92  | 34.64 / 10.14  |
| jungle    | 8       | 38.26 / 68.90  | 38.48 / 69.09  |
| sanctuary | 8       | 22.62 / 21.89  | 22.63 / 21.94  |
| tree      | 8       | 44.58 / 69.07  | 44.54 / 69.03  |
| knot      | 8       | 11.09 / 10.47  | 11.27 / 10.54  |

Castle: raster cpu −43%, frame −3.0% at 1 thread and −2.8% at 8. The other scenes do not use the
bounds and are within run-to-run noise (knot at 1 thread: 77.96 → 77.93 ms; its 8-thread "after"
median includes one slower run, 11.59 ms).

### 2026-11-29 — `castle` shadow pass: where the time goes (nothing changed)

Castle renders 100 shadow maps per frame (4 sun cascades, 6 cube faces for each of 16 torches;
2560 shadow tiles): ~34 ms at 1 thread, ~5.5 ms at 8. Setup 17.7 ms (sun cascades 5.6 ms; point
lights 11.9 ms, of which `clip_and_setup_depth` 3.4 ms and the rest plain per-triangle geometry:
gathering and boxing 156k caster triangles, facing and face tests for 153k in-radius light
pairs, face coordinates for 99k faces; storing and binning 1.3 ms), raster 16.8 ms. Measured by
switching parts off and with temporary counters. Tried and dropped, both bit-identical:

- Depth bounds (`Lighting::depth_bounds`, which castle enables) in the shadow raster through a
  bounded depth-only entry point: shadow pass 34.5 → 34.8 ms at 1 thread, level at 8. Casters are
  small at cube-map resolution and are not drawn front to back from a torch, so few blocks are
  rejected.
- Per-instance light masks: each torch tested once against an instance's world bounding box
  (gathered in the transform pass) instead of 2.5M triangle-torch radius tests per frame (94% of
  which fail): shadow pass −0.5%, transform +0.34 ms. The per-triangle radius tests are cheap.

Not done: ~490 of the 2560 shadow tiles are empty each frame but still cleared (~1 ms at 1
thread, 0.4% of the frame). Skipping the clear of a tile that was already empty last frame would
keep the output identical, but adds per-tile state carried across frames for little gain.

### 2026-11-29 — coloured glass shadows and volumetric light shafts (`castle`)

New: `ShadowSettings::transmit` (transparent casters filter the sun through per-texel
transmittance slots in the cascades) and `Lighting::shafts` (half-resolution ray-march of the sun
cascades, blurred and upsampled like SSAO). Only `castle` turns them on (density 0.03, anisotropy
0.2, 12 m, 16 steps). `raster_cover_in_tile`'s block kernel (`plain_cover_block`) is loop-vectorized
at full width (`vectorization width: 16`), like `cover_block`. `headless` preset, 1280×720, 4x MSAA,
`tw_bench --scene <s> --threads 1,8 --frames 60` (+20 warmup), two interleaved runs each, before →
after:

| scene     | threads | frame ms                      | shadow      | shafts (cpu) | shade cpu                     |
|-----------|--------:|------------------------------:|------------:|-------------:|------------------------------:|
| castle    | 1       | 262.54, 257.08 → 296.55, 291.75 | 35.8, 34.7 → 36.2, 35.5 | 23.8, 23.5   | 211.42, 207.65 → 221.90, 218.40 |
| castle    | 8       | 38.04, 35.95 → 43.95, 40.47   | 5.9, 5.6 → 6.3, 5.8 | 3.6, 3.3 (27.0, 25.3) | 235.62, 223.79 → 249.42, 231.19 |
| knot      | 1       | 79.35, 79.30 → 79.06, 79.15   |             |              | 47.13, 47.09 → 46.76, 46.84   |
| knot      | 8       | 11.40, 11.36 → 11.32, 11.34   |             |              | 49.46, 49.49 → 49.38, 49.25   |
| sanctuary | 1       | 159.98, 160.85 → 159.80, 160.77 |           |              | 100.07, 100.58 → 100.00, 100.53 |
| sanctuary | 8       | 23.74, 23.87 → 23.03, 24.07   |             |              | 109.03, 109.54 → 105.84, 110.23 |

Castle at 8 threads costs ~4.5 ms per frame (+12%; the first castle run pair was noisier). Split
by switching each part off (8 threads, 24 steps at the time): coloured shadows +1.0 ms (shadow
+0.3, shade cpu +4.3: the tinted lookup), shafts +4.9 ms (the pass 3.9 ms wall; shade cpu +2.2 for
the upsample; raster cpu +0.7, since raster and shade no longer share one tile job and the tile's
planes leave the cache in between). 16 steps instead of 24 saved 0.8 ms (shafts cpu 31.4 → 25.1)
with no visible difference: the 4×4 step pattern and the blur already give 256 points per ray.

A first version cost knot and sanctuary 2–3% of frame time although they use neither feature:
`sun_visibility` had taken an optional tint pointer and the tile loop a per-pixel shafts flag,
which grew `shade_point` and the interior pixel loop. Now the tinted lookup is its own
out-of-line instantiation (`sun_visibility_tinted`) and the tile loop has a with-shafts and a
without-shafts instantiation; knot and sanctuary are back within noise, and every scene but
castle keeps its headless last-frame hash.

Follow-up, same day: castle's shafts confined to the hall (`ShaftSettings::volume_min/max`,
`outside` 0.03, `density` 0.1, rays up to 30 m instead of 12 so the hall's length is covered).
Same benchmark, two runs: 1 thread 296.55, 291.75 → 299.47, 299.92 ms (shafts cpu 23.8, 23.5 →
31.5, 31.6); 8 threads 43.95, 40.47 → 41.69, 42.94 ms (shafts 3.6, 3.3 → 4.4, 4.5 ms wall). The
longer rays reach coarser cascades, so each step searches further; the box test per step is cheap.

### 2026-11-29 — full-precision colour and bloom (`castle`, `sanctuary`)

New: `Framebuffer::enable_hdr` (float r, g, b planes; shading stores linear colour there, MSAA
edges and fragments store the inverse tonemap of their resolved colour) and `Lighting::bloom`
(`render/bloom.*`: Karis-weighted bright pass, 6 half-resolution levels, 5-tap binomial blur per
level, summed upsample; `compose_rows` adds it and tonemaps). On in castle (0.7, threshold 1.0)
and sanctuary (0.5, threshold 1.5). `tw_bench --scene <s> --threads 1,8 --frames 60` (+20 warmup),
1280×720, 4x MSAA, `headless`, two interleaved runs each, before → after:

| scene     | threads | frame ms                        | post (wall) | shade cpu                       |
|-----------|--------:|--------------------------------:|------------:|--------------------------------:|
| castle    | 1       | 293.67, 294.10 → 288.44, 290.87 | 3.51, 3.55  | 214.60, 214.71 → 205.76, 207.28 |
| castle    | 8       | 40.71, 40.93 → 40.96, 41.04     | 1.12, 1.17  | 226.87, 227.10 → 218.04, 218.48 |
| sanctuary | 1       | 157.73, 157.98 → 155.68, 155.77 | 3.57, 3.57  | 99.15, 99.27 → 93.59, 93.65     |
| sanctuary | 8       | 22.62, 22.58 → 23.01, 23.05     | 1.12, 1.12  | 103.72, 103.75 → 98.02, 98.08   |
| knot      | 1       | 77.87, 77.84 → 78.05, 78.04     | (off)       | 46.18, 46.14 → 46.40, 46.39     |
| knot      | 8       | 11.07, 11.04 → 11.10, 11.10     | (off)       | 48.18, 48.12 → 48.38, 48.46     |

The post pass (bloom chain plus compose) costs ~3.5 ms of CPU, but shading no longer tonemaps and
quantizes per pixel (−6 to −9 ms shade cpu): faster at 1 thread, +0.3–0.4 ms at 8, where the
post pass's ~24 fork-joins over small levels scale worse (3.5 ms → 1.1 ms). Knot does not use it:
+0.2–0.3% (the tile loop's extra template dimension and the resolve functions returning the
tonemapped colour to the caller), at the edge of run-to-run noise.

First version: 11.1 ms post at 1 thread, 2.2 ms at 8. The prefilter's clamped columns, and
upsample and compose's per-pixel floor, clamp and gather, kept their loops scalar. Now every loop
of the chain vectorizes (`vecreport`: width 4): the prefilter walks whole pixel pairs and does a
last column apart, the upsample is a vertical lerp of the source row plus a fixed-weight expansion
of pairs (`expand_pairs`), and compose tonemaps a 256-pixel chunk into float rows before the sRGB
table lookup.

### 2026-11-29 — textures, alpha-tested cards and baked impostors (`forest`)

New: `Texture` (mip-mapped 8-bit planes with normals), textured and cutout materials, coordinates
through a per-chunk side array (`CardSetup`), `Pipeline::capture` and `demo::bake_atlas` (see
ARCHITECTURE.md 3g). The `forest` scene uses them: needles within 7 m of the eye, each
side shoot a cutout card with a baked picture of one out to 60 m, each tree a camera-facing card
with a baked picture of the whole tree beyond (8 directions × 2 heights).

**Scenes without textures**, `tw_bench --scene <s> --threads 1,8 --frames 60` (+20 warmup),
1280×720, 4x MSAA, `headless`, committed HEAD → this change, two interleaved runs each:

| scene     | threads | frame ms                        | rast cpu                    | shade cpu                       |
|-----------|--------:|--------------------------------:|----------------------------:|--------------------------------:|
| knot      | 1       | 79.10, 79.19 → 79.47, 79.45     | 10.23, 10.24 → 8.99, 8.99   | 46.27, 46.33 → 47.81, 47.82     |
| knot      | 8       | 11.15, 11.13 → 11.32, 11.34     | 10.61, 10.60 → 10.43, 10.46 | 48.45, 48.30 → 49.73, 49.72     |
| sanctuary | 1       | 156.76, 156.99 → 156.00, 156.02 | 20.43, 20.44 → 19.21, 19.20 | 93.46, 93.59 → 93.86, 93.89     |
| sanctuary | 8       | 23.10, 23.08 → 23.10, 23.05     | 21.84, 21.86 → 21.72, 21.69 | 97.55, 97.66 → 97.99, 97.90     |
| castle    | 1       | 292.84, 292.88 → 293.71, 294.08 | 9.26, 9.26 → 9.26, 9.26     | 208.97, 208.93 → 209.91, 210.18 |
| castle    | 8       | 40.89, 40.97 → 40.94, 40.94     | 10.76, 10.79 → 10.76, 10.76 | 217.46, 218.06 → 218.32, 218.48 |

The texture check in `shade_point` costs 0.4–0.6% of shading on sanctuary and castle and 3% on
knot (its shading is the cheapest per pixel); knot's raster CPU fell 12% for no reason visible in
the change (code layout). A first version built a tinted `MaterialDesc` copy on every call: +2%
shading everywhere. Knot's last-frame hash changed (2 of 921,600 pixels, by one level): the build
uses `-ffp-contract=fast`, and the larger `shade_point` fuses some multiply-adds differently. Every
other scene keeps its hash.

**`forest`**, `tw_bench --scene forest --threads 1,8,10 --frames 60` (+10 warmup), all-geometry
levels of detail (needles < 7 m, a flat card per shoot < 20 m, a flat card per side shoot < 42 m,
coarse firs beyond) → baked cards and impostors:

| threads | frame ms        | xform        | shadow        | setup         | raster+shade  | rast cpu        | shade cpu       |
|--------:|----------------:|-------------:|--------------:|--------------:|--------------:|----------------:|----------------:|
| 8       | 100.19 → 92.99  | 10.92 → 8.25 | 16.42 → 19.39 | 20.80 → 10.09 | 52.05 → 55.27 | 168.27 → 181.85 | 227.45 → 239.62 |
| 10      | 97.11 → 87.96   | 10.49 → 7.91 | 16.12 → 18.43 | 19.32 → 9.19  | 51.17 → 52.43 | 199.87 → 210.89 | 269.63 → 279.07 |

Geometry submitted at the walk's start: ~6.1M → ~3.0M triangles (the 360 far firs are 2 each).
Transform and setup halve; the frame is now pixel bound (raster + shade, 4x MSAA over a screen
full of foliage); 10.3 → 11.4 fps at 10 threads. The first cutout kernel tested every sample with its own perspective divide,
floors and texel gather: raster cpu 349 ms at 10 threads (99.7 ms frames), 240 ms of it the alpha
test; one texel lookup per pixel from block-corner coordinates, with per-sample thresholds, brought
it to 211 ms. Without the alpha test at all (cards drawn solid, for comparison only) raster cpu is
110 ms: what remains is mostly the texel gather and the overdraw of large, mostly transparent cards.

Follow-up, same day: needles as narrow ribbons (two triangles, 5 mm wide at the twig, a third of
that at the tip; the baked pictures 9 mm) instead of one wide-based triangle each, which read as
saw teeth. Same benchmark, 10 threads: 87.96 → 94.56 ms (xform 7.91 → 9.59, setup 9.19 → 11.22,
raster+shade 52.43 → 54.75); 8 threads 92.99 → 101.85. The needle level (firs within 7 m) has
twice the triangles; the cards and impostors cost the same, only their pictures changed.

Follow-up, same day: `forest` as a dense stand: trees 4.3 m apart instead of 7 (~5,500 instead of
~1,800), higher, narrower crowns, far limit 130 m. Detail is now chosen by the distance to the
tree's trunk axis less its crown's reach (the bounding sphere of a 20 m fir counted every tree
within ~16 m as "within 7 m": 24 firs at the needle level, 17–20M triangles submitted); needles
within 4 m (4 firs), and card-level firs beyond 20 m cast through the coarse stand-ins (the
shadow pass had grown to 34 ms with ~2.3M stand-in triangles). Same benchmark, 10 threads:
94.56 ms (sparse) → 113.33 ms (dense, first version) → 96.88 ms (xform 10.43, shadow 20.83,
setup 9.31, raster+shade 56.32; rast cpu 228.09, shade cpu 297.36), 10.3 fps; 8 threads 99.27 ms.

Follow-up, same day: `forest` on hilly ground with a narrow winding trail. Fine terrain (0.9 m
cells, ~350k triangles in 100 tiles culled per tile like the trees) over the wood, the coarse one
beyond; the trail is cut level across its width into the slopes; a new `kForestFloor` shading model
draws litter, moss and the trail from a 1024² mask texture. Same benchmark, 10 threads: 96.88 →
74.23 ms (xform 11.26, shadow 19.95, setup 5.34, raster+shade 37.69; rast cpu 130.48, shade cpu
220.74), 13.5 fps; 8 threads 80.78 ms. Faster despite the terrain: the hills hide much of the wood
behind them, and shading evaluations fell from 1.46 to 1.21 per pixel (less foliage on screen).

Follow-up, same day: undergrowth in `forest` (`demo/undergrowth.*`): ferns (each 10–14 fronds of
three cutout cards showing a baked frond picture), grass patches on the trail's banks (the `tree`
scene's grass tiles, layers dropped with distance), mossy boulders (new `kBoulder` model) and
fallen logs, each an instance culled by its own distance limit. Also: magnified cutout blocks
test bilinearly filtered alpha (nearest texels stepped visibly on fronds brushing the eye), and
mip levels allow 4:1 anisotropy. Same benchmark, 10 threads: 74.23 → 85.71 ms (xform 11.83,
shadow 21.23, setup 6.82, raster+shade 45.83; rast cpu 162.71, shade cpu 267.21), 11.7 fps;
8 threads 91.65 ms. Shading evaluations rose from 1.21 to 1.32 per pixel (grass blades and fern
edges).

Follow-up, same day: clusters of big granite blocks in `forest` (~260 clusters of 2–5, about half
near the trail; rounded, stretched, finer meshes; lichen crusts, moss on the tops, a grainy relief
bumping the shading normal). They are planned before the trees, which keep off them (with trunks
4.3 m apart, blocks placed after the trees found almost no room). Same benchmark, 10 threads:
85.71 → 81.67 ms (xform 9.90, shadow 19.47, setup 6.64, raster+shade 45.66), 12.2 fps; 8 threads
85.31 ms: the blocks displace ~10% of the trees.

### 2026-11-29 — cached shadows of static casters (`forest`)

New: `ShadowSettings::cache_static` (`render/shadow_cache.*`, ARCHITECTURE.md stage S). `forest`
passes every tree once (side-shoot stand-ins, coarse ones in the outer cascade), the terrain
proxy, boulders and logs as static casters; its per-frame instances no longer cast, and a tree's
shadow no longer changes with its distance to the camera (before: per-frame stand-ins chosen by
distance, switching at 20 m). `tw_bench --scene forest --threads 1,8,10 --frames 60` (+10 warmup),
1280×720, 4x MSAA, `headless`, before → after:

| threads | frame ms        | xform        | shadow         | setup        | raster+shade  |
|--------:|----------------:|-------------:|---------------:|-------------:|--------------:|
| 1       | —      → 450.14 | —            | —     → 9.14   | —            | —             |
| 8       | 85.31  → 64.01  | 10.16 → 7.32 | 20.47 → 1.88   | 6.85 → 6.87  | 47.82 → 47.94 |
| 10      | 81.67  → 61.96  | 9.90 → 7.15  | 19.47 → 1.83   | 6.64 → 6.71  | 45.66 → 46.27 |

12.2 → 16.1 fps at 10 threads. Over a 20 s walk (600 frames, 10 threads): cache tiles rendered in
106 frames, at most 9.8 ms of a frame (p95 1.5 ms) with 6 tiles prefetched per frame (24 per frame
gave up to 18 ms); the first frame fills ~770 tiles at once (~120 ms). The slowest frames of the
walk (≤109 ms) render no tiles: they are the scene's own (fir needles near the eye). Scenes
without `cache_static` keep their hashes; their shadow setup only gains a multiply by 1.

### 2026-11-29 — misty, wet look for `forest`

New: `Lighting::grade` (saturation, contrast, tint after the tonemap; ARCHITECTURE.md stage 4).
`forest` turns overcast and misty: fog 0.034 (was 0.012) pooling in hollows, light shafts
(density 0.015, 24 steps, 45 m, through the cached sun shadows), bloom 0.35, grade (saturation
1.25, contrast 1.35, teal tint), glossier wet materials, far limit 110 m. Same benchmark, 10
threads: 61.96 → 70.50 ms (shafts 7.53 wall / 71.99 cpu, post 1.46), 14.2 fps; 8 threads 64.01 →
73.52 ms. The grade costs nothing measurable beyond the post pass; scenes without it keep their
hashes.

Follow-up: thicker fog (0.055, falloff 0.04), half the shafts (0.007), a fog-coloured sky with little
cloud, far limit 90 m. Same benchmark, 10 threads: 70.50 → 70.56 ms; 8 threads 73.52 → 74.96 ms
(noise: the shaft march costs the same at any density, and the far limit trims little at the
walk's start).

Follow-up: light shafts off in `forest` (the fog alone carries the mist). Same benchmark, 10
threads: 70.56 → 63.23 ms (15.8 fps); 8 threads 74.96 → 64.67 ms.

Follow-up: the misty look is reverted in `forest` (dense fog would also dim the sunlight, which
the shading does not model, so sunlit patches under thick fog looked wrong). Lighting, materials
and far limit are back to the cached-shadows version: its walk frame hashes again
(c112e774a962a399 at t ≈ 50 s). `ColorGrade` and `Lighting::fog_sky` stay in the engine, unused.

### 2026-12-01 — `engine/` cleanup pass (forest commit); `forest` per-tree instance slots

Cleanup of the forest commit's engine code, output unchanged (every scene's hash, and a 90-frame
`forest` walk at 1 and 8 threads, match the previous build): dead code dropped (`ForestScene`'s
per-frame LOD counters and accessors, `Fir::branches/sprays`, `Texture::alpha_texel`,
`srgb_to_linear(u8)`, an unused shadow-setup local and cache member); shared helpers instead of
copies (`push_vertex`/`push_tri` in `demo/geometry.hpp`; `triangle_grain`, `min3`, `max3` in
`render/raster.hpp`; `luminance` in `render/shading.hpp`; the plain sRGB table built by
`graded_srgb_lut(1)`; one third-order shoot walk for `grow_fir` and the picture bake). The shadow
cache is now filled in its own step (`Pipeline::update_shadow_cache`) inside the timed shadow
stage instead of inside cascade fitting.

Fix: `ForestScene` reserved `1 + kLeafKinds` instances per tree but used `2 + kLeafKinds` (bark,
leaves, picture), so each tree's picture overwrote the next tree's bark slot and the last tree's
was written past the instance array. Distant trees' pictures were never drawn. Only `forest`
changes (pixels only in the far band of trees; `threadweave --headless --scene forest --frames 1
--start 50` hash 1c4b40de7dd3b333). `tw_bench --scene forest --threads 1,8,10 --frames 60`
(+20 warmup), 1280×720, 4x MSAA, `headless`, before → after:

| threads | frame ms        | xform        | shadow      | setup        | raster+shade  | rast cpu        | shade cpu       |
|--------:|----------------:|-------------:|------------:|-------------:|--------------:|----------------:|----------------:|
| 1       | 427.05 → 464.27 | 35.24 → 35.21 | 4.44 → 4.41 | 41.70 → 42.66 | 345.67 → 381.99 | 118.77 → 136.27 | 213.13 → 231.23 |
| 8       | 62.09 → 65.69   | 7.14 → 7.08  | 1.13 → 1.13 | 6.80 → 6.93  | 47.02 → 50.55 | 129.80 → 144.72 | 228.11 → 240.67 |
| 10      | 69.05 → 69.83   | 8.30 → 7.53  | 1.28 → 1.22 | 7.54 → 7.46  | 51.93 → 53.61 | 178.20 → 181.69 | 301.25 → 310.55 |

16.1 → 15.2 fps at 8 threads; shading evaluations 1.344 → 1.373 per pixel. The pictures cost raster
time (their cutout test) more than shading. Earlier `forest` numbers in this file understate the
scene by about this much. (10 threads here ran slower than 8 in both runs: the efficiency cores.)

### 2026-12-01 — `forest`: near trees culled by their crown profile

A detailed tree (needles or side-shoot cards) was culled by its bounding sphere, which for a tall
fir holds the eye whenever the tree is within about half its height: every near tree counted as
in view whichever way the camera looked, and the ones within 4 m sent their needle meshes (about
half of all submitted triangles) to be transformed and rejected. Now each kind carries a crown
profile (6 height slabs, each with the reach around the trunk axis of every triangle touching
it), and a detailed tree is in view only if one of its slabs' spheres is (padded for the sway).
Tree pictures keep the bounding sphere (the profile does not bound a picture baked from above).
The view-cone test compares cosines instead of calling `acos`/`asin`.

Output unchanged: 16 single frames from t = 0 to 220 s and a 150-frame walk at 1 and 8 threads
hash as before. `tw_bench --scene forest --threads 1,8,10 --frames 60` (+20 warmup), 1280×720,
4x MSAA, `headless`, previous build and this one back to back, before → after:

| threads | frame ms        | xform        | setup        | raster+shade  | rast cpu        | shade cpu       |
|--------:|----------------:|-------------:|-------------:|--------------:|----------------:|----------------:|
| 1       | 471.28 → 452.91 | 36.55 → 20.81 | 42.44 → 42.02 | 387.79 → 385.56 | 137.61 → 136.89 | 235.39 → 233.75 |
| 8       | 72.70 → 65.19   | 8.02 → 4.24  | 7.40 → 6.82  | 56.08 → 52.96 | 161.64 → 149.93 | 265.82 → 254.46 |
| 10      | 70.10 → 65.79   | 7.88 → 4.38  | 7.12 → 6.74  | 53.86 → 53.46 | 190.49 → 187.09 | 313.65 → 314.31 |

Two more 8-thread pairs: 71.51 → 66.69 and 72.57 → 68.64 ms (xform 7.97 → 4.39, 8.08 → 4.53).
The frame time is noisy on this machine (the previous build measured 65.69 ms at 8 threads an hour
earlier); xform is the steady part of the gain, ~3.6 ms per frame at 8 threads.

### 2026-12-05 — `coast`: the sea (waves, surf, swash, caustics, underwater light)

New scene and engine module (`render/sea.*`, ARCHITECTURE.md 5). Other scenes are unchanged:
`sanctuary, knot, jungle, castle, tree, forest` hash as before (one frame at t = 7 s, 640×360);
the new merging in transparent pixels acts only on `merge_edges` materials there, which no other
scene has. `tw_bench --scene coast --frames 40 --warmup 5`, 1280×720, 4x MSAA, `headless`,
while it was optimized:

| step | threads | frame ms | raster+shade | rast cpu | shade cpu | shade/px |
|------|--------:|---------:|-------------:|---------:|----------:|---------:|
| first working version | 1 | 732.27 | 714.04 | 34.09 | 679.93 | 2.096 |
|  | 8 | 98.30 | 94.83 | 36.65 | 720.34 | 2.096 |
| `merge_edges` on ground and sea, also in transparent pixels; caustics from ripples only; first depth estimate without chop | 1 | 477.20 | 458.90 | 34.13 | 424.75 | 1.448 |
|  | 8 | 64.92 | 61.43 | 36.74 | 453.39 | 1.448 |
| wave loops in SoA lanes (vectorized, fixed-order sums), shared exponentials under water, one `pow` for the run-up | 1 | 400.20 | 382.11 | 34.14 | 347.95 | 1.448 |
|  | 8 | 54.74 | 51.23 | 36.97 | 371.61 | 1.448 |

Per call (scratch micro-benchmark, one thread): `sea_underwater` 518 → 325 ns, `sea_surface`
with ripples 200 → 124 ns, `sea_caustics` 201 → 98 ns, `sea_height` 78 → 55 ns. The polar grids
make most water pixels MSAA edge pixels; without merging, such a pixel shaded every water and
every seabed triangle in it (2.1 evaluations per pixel).

Final, `tw_bench --scene coast --threads 1,8,10 --frames 60 --warmup 20`:

| threads | frame ms | xform | setup | raster+shade | post | rast cpu | shade cpu | shade/px | fps  |
|--------:|---------:|------:|------:|-------------:|-----:|---------:|----------:|---------:|-----:|
| 1       | 385.56   | 6.46  | 7.92  | 367.68       | 3.50 | 33.67    | 333.99    | 1.427    | 2.6  |
| 8       | 52.71    | 1.15  | 1.20  | 49.21        | 1.14 | 36.43    | 355.63    | 1.427    | 19.0 |
| 10      | 50.64    | 1.12  | 1.16  | 46.91        | 1.45 | 43.95    | 416.90    | 1.427    | 19.7 |

444k triangles submitted (ground and sea polar grids around the camera, ~156k after culling);
the sea's vertex displacement is part of xform (1.1 ms at 8 threads). Shading is ~90% of the
frame: per water pixel the surface (ripples, foam lace), and under it the seabed's two surface
evaluations and its caustics. No shadows or AO in this scene (open beach, high sun).

### 2026-12-05 — `coast`: one foam event per wave, slower swell, near-shore waves, turbulence

Fixes after review of the first version (foam appeared twice per wave, motion too quick, no
waves near the shore):
- The terrain's smooth maximum (beach with the headland) lifted the whole beach by 0.35 m far
  from the hill, so the real shoreline sat ~4 m seaward of the one the surf phase was built for,
  and each swash ran up ~2.5 s before its own bore arrived: two foam events per wave. Now a
  polynomial smooth maximum, exact outside its band; the phase uses the bore celerity
  √(g (h + H)); the swash carries the bore's foam instead of making its own. Tested
  (`sea_swash_follows_its_bore`).
- Swell period 5.5 → 8 s, backwash slower than the uprush, ripples at half their deep-water speed.
- Chop rides in to the waterline, a second smaller train between the breakers, surf height
  0.075 → 0.16 m; foam swirls, the broken water boils and carries sand.
- The camera stands at the real waterline now, so the frame is mostly water over seabed (each
  such pixel shades both): 1.427 → 1.744 shading evaluations per pixel.

Other scenes unchanged (same hashes). `tw_bench --scene coast --threads 1,8,10 --frames 60
--warmup 20`, before (previous entry) → after; the swirl and the coarse depth estimate under
water are skipped where unused (8 threads: 96.93 ms without that, 89.10 with):

| threads | frame ms        | raster+shade    | rast cpu      | shade cpu       | shade/px      |
|--------:|----------------:|----------------:|--------------:|----------------:|--------------:|
| 1       | 385.56 → 639.44 | 367.68 → 619.17 | 33.67 → 37.85 | 333.99 → 581.29 | 1.427 → 1.744 |
| 8       | 52.71 → 89.10   | 49.21 → 85.03   | 36.43 → 41.97 | 355.63 → 633.39 | 1.427 → 1.744 |
| 10      | 50.64 → 85.98   | 46.91 → 81.89   | 43.95 → 51.72 | 416.90 → 752.90 | 1.427 → 1.744 |

Most of the increase is the frame: water over seabed costs about 2.5× a sand pixel (the surface
with ripples and foam, and under it the exit surface, caustics and the light through the water).
Sharing the surface evaluation between a water fragment and the seabed under it in the same
pixel would win much of it back.

### 2026-12-05 — `coast`: curling breakers, camera on the sand, fixes

Review fixes: plunging breaker lips (a mesh rebuilt each frame from 284 rays, in the scene's
`update`, ~1 ms on one thread, not in the timings below), eddies only in settled foam, the swash
sheet capped and joined smoothly to the sea (a mesh running onto the headland's hills put sheet
vertices just under the hillside and drew translucent wedges in the air; the seam at a fixed
depth was the coarse depth estimate under water switching to still water, now removed), finer
rings out to the headland (444k → 529k triangles submitted), a coarser caustic net
(`caustic_scale` 2.2), bigger breakers, and the camera on the sand. Other scenes unchanged (same
hashes). `tw_bench --scene coast --threads 1,8,10 --frames 60 --warmup 20`, before (previous
entry) → after:

| threads | frame ms        | xform       | setup       | raster+shade    | shade cpu       | shade/px      |
|--------:|----------------:|------------:|------------:|----------------:|----------------:|--------------:|
| 1       | 639.44 → 355.26 | 8.36 → 9.05 | 8.34 → 9.85 | 619.17 → 332.81 | 581.29 → 297.98 | 1.744 → 1.343 |
| 8       | 89.10 → 47.92   | 1.51 → 1.46 | 1.33 → 1.45 | 85.03 → 43.89   | 633.39 → 312.34 | 1.744 → 1.343 |
| 10      | 85.98 → 46.40   | 1.38 → 1.43 | 1.27 → 1.41 | 81.89 → 42.19   | 752.90 → 368.67 | 1.744 → 1.343 |

The frame is cheaper because it holds less water (the camera stands on the beach: dry sand
shades once, water over seabed twice); the extra triangles cost setup and transform ~1.5 ms
single-threaded.

### 2026-12-05 — `coast`: the swash is the bore running on (no pause, no second sheet)

Review: when a breaker reached the shore its front stopped for about a second (the bore's
height falls to zero at the waterline, and the swash only started once the wave's crest, not its
face, reached it, climbing from a standstill), then a thin separate sheet grew up the sand,
rising out of it where the sheet ran nearly parallel to the ground and the field's ground differed
from the mesh's by millimetres. Now the front leaves the shoreline when the wave's face arrives,
at the bore's speed, and the water behind it is a nearly level lens. Tested
(`sea_swash_front_never_stalls`). Other scenes unchanged (same hashes).
`tw_bench --scene coast --threads 1,8 --frames 60 --warmup 20`, before (previous entry) → after:
1 thread 355.26 → 370.68 ms (shade cpu 297.98 → 312.61), 8 threads 47.92 → 50.82 ms
(shade cpu 312.34 → 333.48); 1.343 → 1.354 shading evaluations per pixel: the swash now covers
more of the frame for longer.

### 2026-12-05 — `coast`: the camera flies along the shore

The ground and sea polar grids now follow the camera (translated and turned each frame); the
ground takes its heights in the transform from a `HeightField` (the shore fields' own ground grids,
0.4 m and 2.5 m, plus a 25 m grid of everything) instead of heights baked into the mesh, and every
triangle is kept (the old mesh dropped ground under deep water and sea over dry land, which
depended on a fixed camera): 529k → 595k triangles submitted. Breaker-lip rays (≈400) are placed
around the camera each frame. The coarse shore field now spans 6 km of coast. Other scenes
unchanged (same hashes).

`tw_bench --scene coast --threads 1,8 --frames 60 --warmup 20` (the bench's first second of the
flight, over the shallows), previous entry → now: 1 thread 370.68 → 567.79 ms (xform 9.92 →
18.30, shade cpu 312.61 → 498.43), 8 threads 50.82 → 76.95 ms (xform 1.61 → 2.83);
1.354 → 1.612 shading evaluations per pixel. Most of it is the view: from a few metres up over
the water most of the frame is water over seabed (two surfaces per pixel); the transform pays
for the height-field lookups (four bilinear samples per vertex for the slope, per grid blended).

### 2026-12-05 — full-scene profile: shading first, then static shadow maps

Ran all seven scenes with `tw_bench --threads 1,8,10 --frames 60 --warmup 20` (1280×720, MSAA 4×,
shadows/AO/bloom on) to pick the next target. Frame times, and the share of the frame that each
stage takes at 1 thread:

| scene     | 1 thread | 8 threads | 10 threads | shade cpu / frame | shadow / frame (1 thr) | dominant cost |
|-----------|---------:|----------:|-----------:|------------------:|-----------------------:|---------------|
| knot      |    83.91 |     12.27 |      12.28 | 60%               | 11%                    | shading       |
| sanctuary |   163.80 |     24.64 |      24.10 | 60%               | 15%                    | shading       |
| jungle    |   289.97 |     40.91 |      40.04 | 50%               | 15%                    | shading, shadow maps, setup |
| castle    |   304.91 |     43.38 |      41.75 | 71%               | 12%                    | shading, shafts, shadow maps |
| tree      |   335.92 |     48.87 |      46.97 | 54%               | 9%                     | shading, raster (leaf blades) |
| forest    |   457.17 |     64.28 |      61.80 | 52%               | 1% (cached)            | shading, raster (cutout cards) |
| coast     |   586.71 |     84.11 |      78.74 | 88%               | —                      | sea evaluation (two surfaces per water pixel) |

Shading is 50–88% of the frame everywhere and scales worst (its summed CPU time grows with thread
count: knot 50.6 → 65.1 ms at 1 → 10 threads), so the structural fix remains the roadmap's SoA
shading packets — too large to take on as a quick win. The shadow pass is 9–15% of the frame in
every shadowed scene except `forest`, which already caches its static casters.

Spot profiles of the heaviest scenes: `coast` is `sea_underwater` / `sea_surface` / caustics / foam
lace (~60% of its CPU); `forest` and `tree` are the cutout rasterizer (`raster_cutout_samples_in_tile`)
and MSAA edge shading; `castle` is shading, halos, point-light cube maps and shafts.

### 2026-12-05 — `sanctuary`/`jungle`: cache the static sun shadows

`ShadowSettings::cache_static` was implemented and used by `forest` only. The benchmark shows why
the other shadowed scenes should use it: their sun cascades are rasterized from scratch every
frame although their casters never move (only the knot/shards/orbs in `sanctuary`, only the
macaws in `jungle`). Both scenes now pass their static casters to `Pipeline::render` and mark
them `MeshInstance::sun_cached`, which leaves them out of the per-frame cascades; the dynamic
meshes still cast every frame.

Engine change: `sun_cached` is new. A first version simply set `casts_shadow = false` on the
static instances, as `forest` does. That is wrong for `sanctuary`: its six orbs cast point-light
shadows (cube maps, `point_resolution` defaults to 256), and the cache covers the sun's cascades
only, so the ruins, terrain and crystals stopped occluding the orb lights (light leaking through
the pillars onto the altar and floor). A `sun_cached` instance keeps casting into point-light
maps, and into the cascades as well whenever the cache is not in use. Ranges get a `sun` flag;
the shadow setup skips the cascades for them and the transform skips their light-space
coordinates. Scenes that do not set it render bit-identically (`forest`, `jungle` hashes
unchanged). Tests: `sun_cached_caster_still_casts_into_point_maps` (fails if cached ranges are
skipped outright), `sun_cached_casters_cast_into_cascades_without_cache`.

`tw_bench --scene sanctuary --threads 1,8,10 --frames 60` (one run, HEAD → this change), and for
`jungle` `--threads 1,8,10 --frames 40 --warmup 15`, mean of two runs, before → after:

| scene     | threads | frame ms        | shadow ms      | speedup |
|-----------|--------:|----------------:|---------------:|--------:|
| sanctuary | 1       | 158.53 → 147.36 | 22.62 → 11.23  | 1.08×   |
| sanctuary | 8       |  23.75 → 22.58  |  4.14 → 2.82   | 1.05×   |
| sanctuary | 10      |  22.51 → 21.38  |  3.71 → 2.52   | 1.05×   |
| jungle    | 1       | 284.27 → 245.16 | 41.74 → 2.23   | 1.16×   |
| jungle    | 8       |  39.69 → 33.86  |  6.46 → 0.79   | 1.17×   |
| jungle    | 10      |  38.95 → 33.22  |  6.28 → 0.80   | 1.17×   |

`jungle`'s shadow stage is ~19× cheaper; `sanctuary`'s only halves, because its static scenery
still renders into the 36 orb cube faces every frame (the first, wrong version measured
142.3 / 21.6 ms at 1 / 8 threads exactly because it dropped that work). The frame also gains less
than the shadow stage because the cache copies the cached tiles into each cascade, and the windows
move with the camera, so a few tiles render each frame.

Quality: both scenes render visually identically before and after (checked at t = 7 s and 50 s).
Per channel, the mean absolute difference is 0.11–0.44 of 255 and ≤ 1.2% of pixels differ by more
than 8 levels; the differences lie on sun-shadow edges (`sanctuary` at t = 7 s: mean max-channel
difference 0.20, 0.54% of pixels over 8 levels; the dropped first version had 0.38 and 1.20%,
the extra all around the orbs). The cache's cascade texel grid is 6.7% coarser
(`res - kTileSize` texels to leave a tile of margin for window snapping), so edges shift by a
fraction of a texel — the same tradeoff `forest` already makes. Not bit-identical, and not enabled
for `castle`/`tree`/`knot`: `castle`'s thin window holes and moonlight beams visibly change with
the coarser grid, and `tree`/`knot` are animated. `ctest` passes, and the frame hash is identical
for 1/4/10 threads in both modified scenes.

Also tried and dropped (measured neutral or worse, reverted): a height-only first evaluation in
`sea_underwater` (above-water points then paid for two evaluations), skipping foam in the surface
evaluation used only for the seabed (within noise), and a brief spin before the job system sleeps
(within noise on this machine). Next candidates, in order of expected gain: sharing the sea surface
evaluation between a water fragment and the seabed under it (`coast`), SoA shading/PCF packets,
and the SSAO blur/upsample vectorization.

### 2026-12-06 — `coast`: share the surface above the seabed with the water fragment

`sea_underwater` evaluated the sea surface twice for every seabed point seen through water: once
at the point itself (no chop or ripples, to find where the refracted view leaves the water) and
once at that exit point (waves included, for depth, slope and turbulence); the water fragment
drawn over the same pixel had already evaluated it a third time. The surface above a seabed point
is the same column a pixel away, so `resolve_transparent_pixel` now shades the transparent
fragments first, keeps the nearest water surface's evaluation (`shade_sea` writes it out), and
passes it to `sea_underwater` as a hint for the "above" surface only. The hint carries the
fragment's chop and ripples, which the surface above the seabed leaves out (`SeaSurface::
wave_height` records their share), so that height is taken off before use; the exit evaluation
and the caustics stay local and exact. Surf and swash still come from the hint's column, which
is the residual difference.

`tw_bench --scene coast --threads 1,8,10 --frames 30 --warmup 10`, mean of three alternating runs:

| threads | frame ms        | shading ms (summed) | speedup |
|--------:|----------------:|--------------------:|--------:|
| 1       | 559.3 → 529.2   | 490.9 → 459.3       | 1.058×  |
| 8       |  73.86 → 70.06  | 507.5 → 475.4       | 1.054×  |
| 10      |  72.84 → 68.83  | 605.3 → 568.1       | 1.058×  |

Quality (t = 12 s, 1280×720, MSAA 4×), per channel against HEAD: mean absolute difference 1.21 of
255, 2.99% of channels over 8 levels, 0.91% over 32, max 187. The differences are a fine
caustic/refraction stipple where the seabed is seen through several metres of water (the hint's
column shifts the exit point) and a thin shift of the swash edge; both are invisible at 1:1 and at
2× (cropped the waterline). The wave-height correction alone is what keeps a deep-water pixel
exact: without it the mean rises to 1.42 and 3.54% of channels pass 8 levels.

Also tried and dropped: sharing the exit evaluation too (20% faster at 1 thread, but the caustics
decorrelate: mean 7.02, 21.8% over 8 levels, 6.03% over 32 — visibly stippled), and gating the
share on still-water depth to keep the surf zone exact (depth > 0.75: mean 0.61 but 0.7% frame
gain; depth > 1.0: no gain, the win is in the magnified shallow shelf). `ctest` passes; the coast
frame hash is identical at 1/3/8/10 threads and `sanctuary`/`jungle` render bit-identically
(the reorder only feeds the hint to transparent pixels).
