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
 MeshInstance[] ─► 1 transform ─► S shadow setup + bin ─► S raster (depth only) ──┐  shadow maps
                   ∥ vertices     ∥ tri chunks             ∥ 64×64 map tiles       │
                               ─► 2 setup + bin ─► 3 raster (vis buffer) ─► 3b shade ─► Framebuffer.color
                                  ∥ tri chunks      ∥ 64×64 tiles             (same tile job)
```

1. **Transform** (`Pipeline::transform`): `parallel_for` over vertices of each instance. Inputs and
   outputs are SoA float streams; the loop is plain multiply-adds with `TW_RESTRICT` and vectorizes.
   Produces clip-space position, world position and world normal, and, when shadows are on,
   light-space position (two coordinates across the shadow map, one along the light).

S. **Shadow pass** (`Pipeline::fit_shadow_cascades`, `shadow_setup_and_bin`, `shadow_raster`), only
   when `Lighting::shadow.cascades > 0`. Cascaded shadow maps for the key light:
   - each cascade is an orthographic map fitted to the bounding sphere of one view-frustum slice
     (`ShadowSettings::splits`). The radius depends only on the projection, so the map scale never
     changes as the camera turns, and the centre is snapped to whole texels so the texel grid stays
     fixed in the world. Shadow edges don't crawl while the camera moves;
   - setup runs over triangle chunks like stage 2, but emits lean `DepthSetup`s (edges, bbox, depth
     plane; `TriSetup` extends it with attributes) via `clip_and_setup_depth`, per cascade the
     triangle overlaps. Only faces turned **away** from the light are kept (vertex order is
     swapped so ordinary back-face culling does it; facing is decided once per triangle since it
     is the same in every orthographic cascade). Lit surfaces therefore never shadow themselves,
     which removes most acne without large biases. Casters should be closed meshes;
   - depth is clamped at the cascade's near end ("pancaking"), so casters between the light and the
     cascade, such as mountains, still occlude;
   - raster: `parallel_for` over the tiles of all cascades, depth only (`raster_depth_in_tile`,
     the same 64-trip block kernel without the id store). Max-depth is order independent, so the
     maps are deterministic regardless of scheduling.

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
   - Shadows (`sun_visibility`) scale the key light's diffuse and specular terms. Pick the finest
     cascade that contains the point (with room for the filter), offset the receiver along its
     normal (`normal_offset` texels) plus a small depth bias, then run a 4×4-texel PCF (three
     bilinear taps per axis, fixed shape). Near a cascade's border it cross-fades into the next
     one; the last fades out to unshadowed. Skipped for pixels the key light can't reach anyway.
     Point lights are unshadowed.

## Threading model

`JobSystem` is a fork-join pool: N-1 workers + the calling thread. `parallel_for` publishes a batch
(function pointer + context, no allocation), all threads pull chunk indices from one atomic counter,
and the caller blocks until all workers have left the batch. It is deliberately minimal; see
`docs/ROADMAP.md` for planned improvements (spinning before sleeping, pipelining stages across frames).

## Memory

- Framebuffer planes are 64-byte aligned and padded to whole tiles, so block loops never need
  edge-of-screen branches.
- Shadow maps (`Pipeline::shadow_depth_`, cascades × resolution², 4 MiB per 1024² cascade) use the
  same tiled block-linear layout as framebuffer depth.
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
