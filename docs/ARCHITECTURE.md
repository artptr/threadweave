# Architecture

## Goals

- Push visual quality as far as possible using only the CPU.
- Scale across all cores; keep the single-thread path fast too.
- Stay portable: standard C++20, no intrinsics or assembly. Vector units are reached through
  auto-vectorization of simple, well-shaped loops.
- Deterministic frames regardless of thread count, so the AI-assisted workflow can verify changes
  by hash and by looking at headless output.

## Frame pipeline (sort-middle, tiled, deferred)

```
 MeshInstance[] ─► 1 transform ─► 2 setup + bin ─► 3 raster (vis buffer) ─► 3b shade ─► Framebuffer.color
                   ∥ vertices     ∥ tri chunks      ∥ 64×64 tiles             (same tile job)
```

1. **Transform** (`Pipeline::transform`): `parallel_for` over vertices of each instance. Inputs and
   outputs are SoA float streams; the loop is plain multiply-adds with `TW_RESTRICT` and vectorizes.
   Produces clip-space position, world position and world normal.

2. **Setup + bin** (`Pipeline::setup_and_bin`, `clip_and_setup`): `parallel_for` over triangle chunks
   (chunk size depends only on triangle and thread counts; several chunks per thread). Per triangle:
   - trivial frustum reject;
   - clip against the near plane and a ±8k-pixel **guard band** only when needed (Sutherland–Hodgman,
     fan re-triangulation), so screen-edge triangles skip clipping and coordinates stay bounded;
   - snap to 1/16 pixel, back-face cull, compute integer **edge functions** (`int64`, exact) with the
     top-left rule folded into the constant term, and float **plane equations** for depth, 1/w and
     attribute/w;
   - append the setup to the chunk's own array and its index to the chunk's per-tile bins
     (multi-tile triangles are tested per tile). No atomics, no sharing between chunks.

3. **Raster + shade** (`Pipeline::raster_and_shade`): `parallel_for` over 64×64 tiles, one job owns a
   tile. The tile's depth and visibility planes (32 KiB) stay in L1/L2.
   - Clear tile, then walk bins **in chunk order** — this is submission order, which makes the result
     independent of thread count.
   - `raster_triangle_in_tile` walks 8×8 blocks: reject blocks outside any edge, take a test-free fast
     path for blocks fully inside, otherwise test per pixel. Each block is 64 consecutive elements
     (block-linear layout), so the kernel is one flat 64-trip loop in 32-bit lanes with branch-free
     selects, which auto-vectorizes at full width. Depth test is reverse-Z GREATER.
   - Visibility buffer: raster writes only depth + a triangle id (`chunk << 22 | local`). Overdraw
     therefore costs a depth compare and two stores, never shading.
   - `shade_tile` resolves each visible pixel once: perspective-correct attributes from the plane
     equations, then the triangle's `MaterialDesc` (from the scene's material table,
     `Lighting::materials`) picks a `ShadingModel`: metal, checker, terrain, animated water with sky
     reflection, tiled stone, foliage, matte, crystal, emissive. Lighting is key + fill
     Blinn-Phong, hemispheric ambient and up to 8 windowed point lights; fog is exponential or
     analytic height fog with sun in-scattering,
     ACES tonemap, 4096-entry sRGB LUT. Background pixels shade a procedural sky.

## Threading model

`JobSystem` is a fork-join pool: N-1 workers + the calling thread. `parallel_for` publishes a batch
(function pointer + context, no allocation), all threads pull chunk indices from one atomic counter,
and the caller blocks until all workers have left the batch. It is deliberately minimal; see
`docs/ROADMAP.md` for planned improvements (spinning before sleeping, pipelining stages across frames).

## Memory

- Framebuffer planes are 64-byte aligned and padded to whole tiles, so block loops never need
  edge-of-screen branches.
- Colour is linear (row `stride`) for presentation. Depth and visibility are **tiled block-linear**:
  tiles of 64×64 stored contiguously, 8×8 blocks contiguous inside a tile, pixels row-major inside a
  block. Use `Framebuffer::tiled_index` / `depth_at` / `visibility_at` to address them; never assume
  `y * stride + x` for those planes.
- Per-frame buffers (`AlignedArray`, cleared `std::vector`s) keep their capacity: no allocation in
  steady state.

## Determinism

Frame output is a pure function of (scene, time, resolution). Thread count affects only scheduling.
The `determinism_across_thread_counts` test renders with 1, 5 and 8 threads and compares hashes.
Compiler/flag/arch differences may legitimately change hashes (e.g. FMA contraction), so hashes are
compared within one build, never stored as golden values across platforms.
