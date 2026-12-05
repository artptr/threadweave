# Roadmap

## Milestone 1 — pipeline end to end ✅
Job system, SoA transform, guard-band clipping, tiled binning, exact integer rasterizer with
top-left rule, visibility buffer + deferred shading, reverse-Z, sRGB/ACES output, SDL3 + headless
presenters, tests (fill rule, clipping, determinism), benchmark, CI.

## Milestone 2 — performance
- [x] Block-linear (8×8-swizzled) tile-local depth/visibility so the raster block is one 64-trip
      loop the loop vectorizer handles at full width (raster CPU −40%)
- [ ] Hierarchical Z per 8×8 block (reject occluded blocks before per-pixel work)
- [ ] Shade in SoA packets of 8 pixels (group by triangle id) so shading auto-vectorizes
- [ ] Coarse per-tile front-to-back sort or a depth pre-pass for heavy overdraw scenes
- [ ] Job system: brief spin before sleeping; overlap setup of frame N+1 with shading of frame N
- [ ] Mesh clusters with per-cluster frustum / back-face cone culling before setup
- [ ] Profile with `relwithdebinfo` + Instruments / perf; document hotspots in PERFORMANCE.md

## Milestone 3 — visual effects
- [x] Cascaded sun shadow maps, rendered by the same tiled rasterizer into depth-only targets,
      4×4 PCF
- [ ] Shadow cost: shade PCF in SoA packets, skip shadow tiles/cascades no receiver samples,
      per-cascade caster culling (clusters), cheaper far cascades (lower resolution)
- [x] Point-light shadows: cube maps for the sanctuary orbs, shadow proxies for dense casters
- [x] Anti-aliasing: 4× rotated-grid MSAA in the visibility buffer (exact per-sample coverage,
      shading once per triangle per pixel at the sample centroid, resolve after tonemapping)
- [ ] MSAA cost: one pass over a block for all four samples (shared depth/edge stepping),
      cheaper edge pixels (shade groups in a packet), merge same-surface edges for large coplanar
      triangles only where shading is provably continuous (done per material, opt-in:
      `MaterialDesc::merge_edges`, used by `tree`)
- [ ] Shading anti-aliasing: filtered procedural patterns (checker, tiles) from screen-space
      derivatives of the attribute planes; temporal AA on top of MSAA for specular sparkle
- [x] Screen-space ambient occlusion from the depth plane: half resolution, normals from the
      visibility buffer, 4×4 interleaved spiral + exact-period depth-aware blur, bilateral upsample
- [ ] SSAO cost: blur in two separable passes or share it with the upsample, vectorize the blur
      and the upsample in shading (−7 ms of the +15 ms single-thread cost on sanctuary is there)
- [ ] Textures with mipmapping (trilinear, cache-friendly tiled/swizzled storage)
- [x] Full-precision colour planes (`Framebuffer::enable_hdr`) and bloom (`Lighting::bloom`): a
      Karis-weighted bright pass and a chain of blurred half-resolution levels, summed
- [ ] More of the post chain on the colour planes: screen-space reflections, depth of field,
      motion blur, vignette and grain; full-precision colour for every scene if the vectorized
      tonemap keeps paying for itself
- [x] Procedural bump mapping (`kMasonry`: analytic height-field gradient, no textures)
- [ ] Normal mapping from textures, simple PBR (GGX) materials
- [x] Point-light halos in closed form (`Lighting::point_scatter`); night sky with moon and stars
- [x] Tiled point-light culling (sub-frustum + depth range per tile, bit-identical)
- [x] Shadowed volumetric light (`Lighting::shafts`): the sun cascades ray-marched at half
      resolution with a 4×4 step-offset pattern, blurred and upsampled like SSAO
- [x] Transparency: alpha, additive and glass materials in a per-pixel k-buffer (4 nearest
      fragments, MSAA coverage per sample), composited back to front in HDR; order-independent
- [x] Coloured shadows through glass (`ShadowSettings::transmit`): per sun-cascade texel the
      product of the transparent casters' transmittance, stained-glass panes included
- [ ] Coloured shadows from point lights (cube maps); shafts dimmed by glass between the camera
      and the opaque surface (today they are added over the composited colour)
- [ ] Transparency: refraction offsets of what lies behind (screen-space, from the opaque colour
      of the tile), a cheaper glass shading path when several layers overlap

## Milestone 4 — demo
- [ ] Scene/timeline system, camera paths (`Scene` interface + `--scene` exist; no timeline yet)
- [x] Larger scenes: `sanctuary` (procedural terrain, water, forest, ruins, point lights, ~244k triangles),
      `jungle` (lost city in a rainforest: procedural masonry and foliage materials, clouds, ~0.9M triangles),
      `castle` (moonlit castle: great hall, 16 shadowed torch lights, patrolling guards, a camera
      path through hall and courtyard, ~235k triangles),
      `tree` (a procedurally grown oak: space colonization, pipe-model radii, ~68k individual
      leaves, limbs swaying in the wind; a meadow of instanced grass patches that thins with
      distance by shrinking tuft layers, and wind)
- [x] `coast`: a Mediterranean beach after a photograph: the engine's sea (`render/sea.*`) with
      wind chop and filtered ripples, a shoaling surf train that breaks on the beach, swash running
      up and draining, foam lace, wet sand, caustics from the surface's Hessian, refraction of the
      seabed's patterns, per-channel absorption and scattering along refracted rays
- [ ] `coast` next: screen-space refraction of geometry under the water (rocks and the seabed's
      silhouettes are drawn along straight rays), reflections of the headland (SSR on the colour
      planes), spray thrown off the lips where they land (today they whiten and vanish), foam
      that accumulates over frames instead of being a function of the wave's age, hill shadows;
      cost: share the surface evaluation of a water fragment with the seabed under it (each water
      pixel evaluates the surface twice, ~2.5x a sand pixel)
- [ ] `tree` cost: rasterizing ~70k tiny leaf blades dominates (most cover a few pixels); a
      per-limb leaf LOD (fewer, larger blades with distance) and per-group culling would help.
      The grass adds ~40% (shading: thin blades make most meadow pixels MSAA edge pixels, ~1.78
      shades per pixel instead of ~1.44; and shrinking layers still draw all their blades);
      shading one sample per pixel for grass-only pixels, or a cheaper stand-in for the far
      layers (a few wide cards per tuft), would win much of it back. Edge pixels now shade a
      surface's adjacent triangles once (`merge_edges`: 1.78 → 1.52 shades per pixel, −5.5% frame
      at 8 threads); crossing blades still shade each blade
- [ ] `jungle` cost: per-cluster culling for the merged foliage (most of its 0.9M triangles are
      off-screen or behind the canopy), cheaper leaf shading (6 noise lookups per pixel), shadow
      proxies for palm fronds
- [ ] `castle` cost: shading is ~90% of its frame. Halos (~20%) and point lights (~25%) still run
      several lights per pixel in the hall; candidates: halos at half resolution with a
      depth-aware upsample, cube-map lookups in SoA packets, fewer lights per tile by also testing
      the tile's surfaces against each light's cube-map shadow (skip tiles fully in shadow)
- [ ] Instanced geometry without merging (per-instance transform of shared meshes in one pass)
- [ ] Dynamic resolution to hold a frame-time target
