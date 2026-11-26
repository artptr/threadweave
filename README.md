# threadweave

An experimental 3D engine and tech demo that tries to get the most visual effect out of
**software rendering on the CPU alone**. It uses every core and leans on optimization techniques,
while staying strictly portable: standard C++20, **no intrinsics, no assembly**. Vector units are
reached through code the compiler can auto-vectorize.

Current demo: a 148k-triangle torus knot over a fogged checker ground, with a procedural sky,
Blinn-Phong + rim lighting, ACES tonemapping and sRGB output. It runs at about 190 fps at 1280×720
on a 10-core Apple Silicon laptop (see [docs/PERFORMANCE.md](docs/PERFORMANCE.md)).

## How it renders

A sort-middle, tiled, deferred pipeline:

1. **Transform**: SoA vertex streams, `parallel_for` over vertices.
2. **Setup + bin**: guard-band clipping, 1/16-pixel snapping, exact integer edge functions with the
   top-left fill rule, binned into 64×64 tiles per triangle chunk, with no atomics.
3. **Raster + shade**: one job per tile. Hierarchical 8×8 block reject/accept, a reverse-Z depth test
   into a visibility buffer, then each visible pixel is shaded exactly once.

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

App options: `--headless`, `--frames N`, `--threads N`, `--size WxH`, `--out DIR`, `--save-every K`.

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
