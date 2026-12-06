# threadweave

An experimental 3D engine and tech demo that tries to get the most visual effect out of
**software rendering on the CPU alone**. It uses every core and leans on optimization techniques,
while staying strictly portable: standard C++20, **no intrinsics, no assembly**. Vector units are
reached through code the compiler can auto-vectorize.

Demo scenes (`--scene NAME`):

- `sanctuary` (default): a ruined ring of columns on an island at golden hour. A gold torus knot
  floats over the altar, six translucent glowing orbs circle it as coloured point lights, and around
  it are procedural terrain, animated water reflecting the sky, a forest of ~500 trees,
  semi-transparent crystal clusters and height fog, with dynamic cascaded sun shadows, and each orb casts shadows from its own light, plus
  screen-space ambient occlusion and 4x MSAA. About 244k triangles, ~46 fps at 1280×720 on a
  10-core Apple Silicon laptop (~60 fps with `--msaa 1`).
- `jungle`: a lost Maya-style city swallowed by rainforest on a humid morning. A nine-tier pyramid
  with a red temple and roof comb rises over the canopy above an overgrown plaza with stelae,
  flanked by smaller temples, a half-collapsed palace and a ball court; a turquoise river gorge, a
  cenote, broadleaf, flowering, emergent and palm trees, vines, and limestone karst towers in the
  haze, under drifting clouds, with scarlet macaws circling the temple. Masonry, moss, soil and
  leaves are shaded procedurally (no textures). About 0.9M triangles, ~31 fps at 1280×720 on the
  same laptop (~46 fps with `--msaa 1`).
- `castle`: a medieval castle on a moonlit night. A great hall with bump-mapped ashlar walls,
  flagstones and a timber roof, a hearth, wall torches, suits of polished plate armour, weapon
  trophies, banners and long tables; moonlight falls through its tall stained-glass windows
  in beams, throwing the panes' colours across the floor.
  Outside: a cobbled courtyard with a well and a brazier, curtain walls, towers and a gatehouse,
  wooded hills and a starry sky with the moon. Three guards patrol carrying torches whose light
  casts moving shadows, and the camera flies a 96-second loop from the hall out over the courtyard
  and back. 16 shadow-casting point lights with glowing halos in the smoky air. About 235k
  triangles, ~24 fps at 1280×720 on the same laptop (~25 fps with `--msaa 1`).
- `tree`: a lone old oak on a meadow knoll in late-afternoon sun, grown procedurally at startup.
  Its branches come from space colonization (shoots grow towards attraction points that fill the
  crown, so limbs fork, compete for room and thin out inside the crown), with pipe-model radii
  tapering from a flared, buttressed trunk with surface roots down to twigs. ~68k individual folded
  leaves sit in clusters at the twig tips, are lit through from behind, and cast dappled shadows;
  the large limbs sway in a gusting breeze. Bump-mapped bark with moss and lichen; the knoll is a
  meadow of tufted grass with nodding seed heads that ripples as the gusts roll across it, glows
  when backlit and turns short and dry in the shade under the crown, over ground with wildflowers;
  smaller trees from the same generator on the hills. About 1.26M triangles, ~22 fps at 1280×720
  on the same laptop (~34 fps with `--msaa 1`).
- `forest`: a walk along a narrow trail winding over hilly ground through a dense fir wood of
  ~5000 trees, in a light haze, with ferns, grass on the trail's banks, mossy boulders and
  fallen logs. A handful of fir kinds is grown procedurally and instanced, and the engine bakes
  their levels of detail itself at startup: every needle up close, alpha-tested cutout cards of
  whole side shoots in the middle distance, and beyond that each tree as one camera-facing
  impostor picked from 16 baked views. Trees are culled per tree every frame, and sun shadows of
  the static wood are cached. About 2.9M triangles submitted, ~16 fps at 1280×720 on the same
  laptop (~24 fps with `--msaa 1`).
- `coast`: a Mediterranean beach at midday, flown along: the camera travels ~280 m along the
  shore and back over 4 minutes, a few metres above the sand and the shallows. Clear water over
  pale sand turns from cyan to turquoise and, past a bank of seagrass, to deep blue; a wooded
  headland with a lighthouse closes the bay. The sea is analytic and animated: wind chop and
  ripples, waves that steepen and curl over as they break, the swash running up the sand and
  draining, foam lace, wet sand, caustics on the seabed, refraction, and the absorption and
  scattering of the water column. About 0.6M triangles, ~13 fps at 1280×720 on the same laptop
  (~15 fps with `--msaa 1`).
- `knot`: the milestone-1 scene, a 148k-triangle torus knot casting a shadow on a fogged checker
  ground, ~86 fps (~104 fps with `--msaa 1`).
  `tw_bench` uses it by default so numbers stay comparable (see [docs/PERFORMANCE.md](docs/PERFORMANCE.md)).

## How it renders

A sort-middle, tiled, deferred pipeline:

1. **Transform**: SoA vertex streams, `parallel_for` over vertices.
2. **Setup + bin**: guard-band clipping, 1/16-pixel snapping, exact integer edge functions with the
   top-left fill rule, binned into 64×64 tiles per triangle chunk, with no atomics.
3. **Raster + shade**: one job per tile. Hierarchical 8×8 block reject/accept, a reverse-Z depth test
   into a visibility buffer, then each visible pixel is shaded exactly once.

Anti-aliasing is 4x rotated-grid MSAA in the visibility buffer: coverage and depth are exact per
sample, a pixel is shaded once per distinct triangle among its samples (at their centroid), and
the samples are resolved after tonemapping.

Sun shadows reuse the same setup, binning and tiled rasterizer, depth only, into cascaded
orthographic shadow maps that are re-rendered every frame (between steps 1 and 2); shading
filters them with a 4×4-texel PCF. Point lights can cast shadows too, through cube maps rendered
in the same pass, and dense meshes can cast through a lower-detail shadow proxy. Up to 16 point
lights are culled per tile against its sub-frustum and depth range before shading. Screen-space
ambient occlusion runs between raster and shade at half resolution, from the depth plane and the
visibility buffer's normals.

Transparent materials (alpha-blended, additive, and glass with fresnel and per-channel tint) are
rasterized after a tile's opaque surfaces into per-pixel lists of the four nearest fragments,
tested against the opaque depth per MSAA sample, and composited back to front in linear HDR before
the tonemap. The result does not depend on submission order. Transparent casters can filter the
sun instead of casting nothing: the shadow pass keeps, per cascade texel, the product of their
transmittance, so stained glass throws coloured light. Light shafts ray-march the sun cascades
along every view ray at half resolution, so shadowed air stays dark and beams show through
windows and doorways; an optional box limits the dusty air to a room. Frames can keep
full-precision colour; then flames, glowing orbs and the moon bloom (a bright pass and a chain of
blurred half-resolution levels) before the tonemap.

The output is bit-identical for any thread count. Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Build

You need CMake ≥ 3.24, Ninja and a C++20 compiler (Clang, GCC or MSVC). SDL3 is used only to show
the window. CMake uses a system SDL3 if it finds one, otherwise it fetches and statically links a
pinned release.

```bash
cmake --preset release
cmake --build --preset release
./build/release/threadweave                 # window; Esc or Q quits; stats in the title bar
```

To build and run without SDL (for CI, servers, or a quick loop):

```bash
cmake --preset headless && cmake --build --preset headless
./build/headless/threadweave --headless --frames 120 --out out   # writes out/frame_00119.ppm
ctest --preset headless
./build/headless/tw_bench --threads 1,2,4,8
```

App options: `--scene NAME`, `--headless`, `--frames N`, `--threads N`, `--size WxH`, `--out DIR`,
`--save-every K`, `--start SECONDS` (headless: scene time of the first frame), `--no-shadows`,
`--no-ao`, `--no-bloom`, `--msaa 1|4` (default 4). `tw_bench` also takes
`--scene` (default `knot`), `--shadows 0|1`, `--ao 0|1`, `--bloom 0|1` (all default 1) and
`--msaa 1|4` (default 4).

Other presets: `debug`, `relwithdebinfo`, `native` (adds `-march=native`, for local benchmarks only),
`asan`, `tsan`, `vecreport` (prints auto-vectorization remarks).

## Project layout

```
engine/   core, jobs, math, render, demo   (static library, no third-party deps)
app/      CLI + presenters (SDL3 window, headless PPM)
tests/    unit, fill-rule, clipping, determinism tests + portability scan
bench/    tw_bench: per-stage timings and thread scaling
docs/     architecture, performance log, roadmap
```

## AI-assisted development

This project is developed with AI coding agents. [CLAUDE.md](CLAUDE.md) holds the hard rules
(portability, determinism, no allocation or locks in hot paths) and the verification loop agents
must follow: build, test, look at headless output, and benchmark.
