# threadweave — guide for AI agents

Experimental 3D engine + tech demo: maximum visual effect from **CPU-only software rendering**,
heavily multithreaded, portable C++20. Read `docs/ARCHITECTURE.md` before changing the pipeline.

## Hard rules (never break these)

1. **No intrinsics, no inline assembly, no intrinsic headers** (`immintrin.h`, `arm_neon.h`, `__m128`,
   `_mm_*`, `asm(...)`, `__builtin_ia32_*`, ...). Speed comes from data layout, fixed-trip loops the
   compiler auto-vectorizes, cache-sized tiles and threads. Enforced by the `portability` ctest.
2. **No `-march=native` / `-ffast-math` in default builds.** Output must be deterministic and IEEE-sane.
   `TW_NATIVE_ARCH` (the `native` preset) exists for local benchmarks only.
3. **Deterministic output.** A frame must be bit-identical for any thread count. Never let work
   partitioning influence results: write per-chunk / per-tile, consume in a fixed order.
   `determinism_across_thread_counts` guards this.
4. **No allocation in the steady-state frame loop.** Reuse `AlignedArray` / cleared `std::vector`s.
5. **No locks or atomics in raster/shade hot loops.** Each tile is owned by exactly one job.
6. **`engine/` has zero third-party dependencies.** SDL3 is only included in `app/present_sdl3.cpp`.
7. Every performance change records before/after numbers from `tw_bench` in `docs/PERFORMANCE.md`.

## Commands

```bash
cmake --preset headless && cmake --build --preset headless   # fastest loop, no SDL
ctest --preset headless                                      # unit + portability tests
./build/headless/tests/tw_tests raster                       # run tests matching a substring
./build/headless/threadweave --headless --frames 120 --out out   # writes out/frame_00119.ppm, prints hash
./build/headless/tw_bench --threads 1,2,4,8 --frames 200     # per-stage timings + scaling (scene knot)
./build/headless/tw_bench --scene sanctuary                  # the heavier default app scene
./build/headless/threadweave --headless --scene castle --frames 1 --start 50 --out out  # one frame at t = 50 s

cmake --preset release && cmake --build --preset release     # with SDL3 window (fetched if not installed)
./build/release/threadweave                                  # interactive; Esc/Q quits, stats in title

cmake --preset tsan && cmake --build --preset tsan && ./build/tsan/tests/tw_tests   # data races
cmake --preset vecreport && cmake --build --preset vecreport 2>&1 | grep -E "vectorized|not vectorized"
```

Presets: `debug`, `release`, `relwithdebinfo`, `native`, `headless`, `asan`, `tsan`, `vecreport`.

## Verifying visual changes

There is no human in the loop to look at a window. After any rendering change:
1. Run the headless app and convert the PPM to PNG (macOS: `sips -s format png out/frame_00119.ppm --out /tmp/f.png`;
   elsewhere: ImageMagick `magick`), then **look at the image**.
2. Run `ctest` — determinism and fill-rule tests catch most pipeline bugs.
3. For hot-loop changes, check `vecreport` output for the loop you touched and run `tw_bench`.

## Layout

- `engine/core` types, asserts (`TW_CHECK` always-on, `TW_ASSERT` debug), timers, `AlignedArray`
- `engine/jobs` `JobSystem::parallel_for` fork-join pool (not reentrant, call from one thread)
- `engine/math` `Vec3/Vec4/Mat4`, reverse-Z infinite perspective
- `engine/render` framebuffer, mesh (SoA), raster (clip/setup/tile raster), shading, pipeline, PPM I/O,
  texture (mip-mapped 8-bit planes for textured / alpha-tested cutout cards, ARCHITECTURE.md 3g),
  shadow_cache (cached sun-cascade depth of static casters, ARCHITECTURE.md stage S),
  sea (analytic animated sea: waves, surf, swash, foam, caustics, underwater light, ARCHITECTURE.md 5),
  heightfield (nested height grids that ground meshes moving with the camera are displaced by)
- `engine/demo` demo scenes behind `Scene` / `make_scene` (`sanctuary` = app default, `knot` = bench default,
  `jungle` = lost city in a rainforest, `castle` = moonlit castle with torches and guards,
  `tree` = a procedurally grown oak in a meadow, `forest` = a dense fir wood on hills, with
  baked cutout cards and impostors, `coast` = a Mediterranean beach with surf, swash and caustics); `procedural.hpp` has the construction-time noise
  and RNG, `geometry.hpp` the mesh-building helpers, `tree_gen.hpp` the tree generator,
  `grass.hpp` instanceable grass tiles in layers that a scene shrinks away with distance,
  `fir_gen.hpp` the fir generator, `impostor_bake.hpp` bakes geometry into texture atlases
  through `Pipeline::capture`, `undergrowth.hpp` boulders, fallen logs and ferns
- `app/` CLI + presenters (SDL3 window, headless PPM)
- `tests/` tiny in-house harness (`TW_TEST`, `TW_EXPECT`), `bench/` `tw_bench`
- `tools/check_portability.cmake` intrinsics/asm scanner

## Conventions

- Namespace `tw`, `snake_case` functions/variables, `PascalCase` types, `kConstant` constants,
  trailing `_` for private members. Format with `.clang-format`.
- Hot data in structure-of-arrays; mark non-aliasing pointers `TW_RESTRICT`; prefer fixed trip counts
  and branch-free selects (`x = c ? a : b`) in inner loops.
- Conventions that are easy to get wrong: right-handed world, CCW front faces, column-major `Mat4`
  with column vectors, reverse-Z depth (1 = near, test GREATER, clear to 0), screen y down,
  4-bit sub-pixel snapping, top-left fill rule. Depth/visibility planes are tiled block-linear
  (`Framebuffer::tiled_index`); only colour uses `y * stride + x`.
- `tw_bench` reports wall time per stage plus summed CPU time for raster vs shade; quote both
  when recording performance changes.
