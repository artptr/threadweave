#include "demo/castle_scene.hpp"
#include "demo/coast_scene.hpp"
#include "demo/demo_scene.hpp"
#include "demo/grass.hpp"
#include "demo/jungle_scene.hpp"
#include "demo/sanctuary_scene.hpp"
#include "demo/tree_scene.hpp"
#include "jobs/job_system.hpp"
#include "render/image_io.hpp"
#include "render/pipeline.hpp"
#include "test.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_set>

using namespace tw;

namespace {

u64 render_hash(unsigned threads, double t, Framebuffer& fb, Scene& scene) {
    JobSystem jobs(threads);
    Pipeline pipeline(jobs);
    scene.update(t);
    pipeline.render(scene.instances(), scene.camera(), scene.lighting(), fb);
    // Render twice: the second frame reuses warm buffers and must not differ.
    pipeline.render(scene.instances(), scene.camera(), scene.lighting(), fb);
    return hash_color(fb);
}

u64 render_hash(unsigned threads, double t, Framebuffer& fb) {
    DemoScene scene;
    return render_hash(threads, t, fb, scene);
}

} // namespace

TW_TEST(determinism_across_thread_counts) {
    Framebuffer a(320, 180), b(320, 180), c(320, 180);
    const u64 h1 = render_hash(1, 1.37, a);
    const u64 h5 = render_hash(5, 1.37, b);
    const u64 h8 = render_hash(8, 1.37, c);
    TW_EXPECT(h1 == h5);
    TW_EXPECT(h1 == h8);
}

TW_TEST(demo_frame_is_not_trivial) {
    Framebuffer fb(320, 180);
    render_hash(4, 2.0, fb);
    std::unordered_set<u32> colors;
    u32 covered = 0;
    for (u32 y = 0; y < fb.height(); ++y)
        for (u32 x = 0; x < fb.width(); ++x) {
            colors.insert(fb.color()[y * fb.stride() + x]);
            covered += fb.visibility_at(x, y) != kNoTriangle;
        }
    TW_EXPECT(colors.size() > 500);
    TW_EXPECT(covered > fb.width() * fb.height() / 4);
}

TW_TEST(sanctuary_determinism_across_thread_counts) {
    SanctuaryScene scene; // built once: construction is independent of the job system
    Framebuffer a(320, 180), b(320, 180), c(320, 180);
    const u64 h1 = render_hash(1, 7.25, a, scene);
    const u64 h5 = render_hash(5, 7.25, b, scene);
    const u64 h8 = render_hash(8, 7.25, c, scene);
    TW_EXPECT(h1 == h5);
    TW_EXPECT(h1 == h8);

    std::unordered_set<u32> colors;
    u32 covered = 0;
    for (u32 y = 0; y < a.height(); ++y)
        for (u32 x = 0; x < a.width(); ++x) {
            colors.insert(a.color()[y * a.stride() + x]);
            covered += a.visibility_at(x, y) != kNoTriangle;
        }
    TW_EXPECT(colors.size() > 2000);
    TW_EXPECT(covered > a.width() * a.height() / 2);
}

TW_TEST(msaa_determinism_across_thread_counts) {
    // 4x MSAA: per-sample planes and the per-pixel resolve must not depend on scheduling either.
    SanctuaryScene sanctuary;
    for (int k = 0; k < 2; ++k) {
        Framebuffer a(320, 180, kMaxSamples), b(320, 180, kMaxSamples), c(320, 180, kMaxSamples),
            off(320, 180);
        DemoScene knot;
        Scene& scene = k == 0 ? static_cast<Scene&>(knot) : sanctuary;
        const double t = k == 0 ? 1.37 : 7.25;
        const u64 h1 = render_hash(1, t, a, scene);
        const u64 h5 = render_hash(5, t, b, scene);
        const u64 h8 = render_hash(8, t, c, scene);
        TW_EXPECT(h1 == h5);
        TW_EXPECT(h1 == h8);
        TW_EXPECT(h1 != render_hash(4, t, off, scene)); // edges are actually resolved
    }
}

TW_TEST(jungle_determinism_across_thread_counts) {
    // Procedural materials (masonry, ground, leaf jitter), clouds and foliage shadow proxies, with
    // 4x MSAA as the app runs it.
    JungleScene scene;
    Framebuffer a(320, 180, kMaxSamples), b(320, 180, kMaxSamples), c(320, 180, kMaxSamples);
    const u64 h1 = render_hash(1, 7.25, a, scene);
    const u64 h5 = render_hash(5, 7.25, b, scene);
    const u64 h8 = render_hash(8, 7.25, c, scene);
    TW_EXPECT(h1 == h5);
    TW_EXPECT(h1 == h8);

    std::unordered_set<u32> colors;
    u32 covered = 0;
    for (u32 y = 0; y < a.height(); ++y)
        for (u32 x = 0; x < a.width(); ++x) {
            colors.insert(a.color()[y * a.stride() + x]);
            covered += a.visibility_at(x, y) != kNoTriangle;
        }
    TW_EXPECT(colors.size() > 4000);
    TW_EXPECT(covered > a.width() * a.height() / 2);
}

TW_TEST(coast_determinism_across_thread_counts) {
    // The sea: surface displaced in the transform, transparent water over the seabed with
    // caustics and underwater light, surf and swash, merged same-surface fragments. 4x MSAA.
    CoastScene scene;
    for (const double t : {1.5, 3.4}) {
        Framebuffer a(320, 180, kMaxSamples), b(320, 180, kMaxSamples), c(320, 180, kMaxSamples);
        const u64 h1 = render_hash(1, t, a, scene);
        const u64 h5 = render_hash(5, t, b, scene);
        const u64 h8 = render_hash(8, t, c, scene);
        TW_EXPECT(h1 == h5);
        TW_EXPECT(h1 == h8);

        std::unordered_set<u32> colors;
        u32 covered = 0;
        for (u32 y = 0; y < a.height(); ++y)
            for (u32 x = 0; x < a.width(); ++x) {
                colors.insert(a.color()[y * a.stride() + x]);
                covered += a.visibility_at(x, y) != kNoTriangle;
            }
        TW_EXPECT(colors.size() > 3000);
        TW_EXPECT(covered > a.width() * a.height() / 2);
    }
}

TW_TEST(castle_determinism_across_thread_counts) {
    // Night: 16 shadowed point lights culled per tile, scattering halos, bump-mapped masonry,
    // polished metal, flames; then the courtyard under the moon and stars. 4x MSAA.
    CastleScene scene;
    for (const double t : {7.25, 50.0}) {
        Framebuffer a(320, 180, kMaxSamples), b(320, 180, kMaxSamples), c(320, 180, kMaxSamples);
        const u64 h1 = render_hash(1, t, a, scene);
        const u64 h5 = render_hash(5, t, b, scene);
        const u64 h8 = render_hash(8, t, c, scene);
        TW_EXPECT(h1 == h5);
        TW_EXPECT(h1 == h8);

        std::unordered_set<u32> colors;
        u32 covered = 0;
        for (u32 y = 0; y < a.height(); ++y)
            for (u32 x = 0; x < a.width(); ++x) {
                colors.insert(a.color()[y * a.stride() + x]);
                covered += a.visibility_at(x, y) != kNoTriangle;
            }
        TW_EXPECT(colors.size() > 3000);
        TW_EXPECT(covered > a.width() * a.height() / 2);
    }
}

TW_TEST(tree_determinism_across_thread_counts) {
    // Tens of thousands of two-sided leaves lit through from behind, swaying limb instances,
    // bump-mapped bark and the meadow, with 4x MSAA. Construction is single-threaded.
    TreeScene scene;
    for (const double t : {7.25, 35.0}) {
        Framebuffer a(320, 180, kMaxSamples), b(320, 180, kMaxSamples), c(320, 180, kMaxSamples);
        const u64 h1 = render_hash(1, t, a, scene);
        const u64 h5 = render_hash(5, t, b, scene);
        const u64 h8 = render_hash(8, t, c, scene);
        TW_EXPECT(h1 == h5);
        TW_EXPECT(h1 == h8);

        std::unordered_set<u32> colors;
        u32 covered = 0;
        for (u32 y = 0; y < a.height(); ++y)
            for (u32 x = 0; x < a.width(); ++x) {
                colors.insert(a.color()[y * a.stride() + x]);
                covered += a.visibility_at(x, y) != kNoTriangle;
            }
        TW_EXPECT(colors.size() > 3000);
        TW_EXPECT(covered > a.width() * a.height() / 3);
    }
}

TW_TEST(tree_generator_shape) {
    // The hero oak: a real branching structure, pipe-model taper, leaves on every wind group.
    TreeScene scene;
    const demo::Tree& tree = scene.tree();
    TW_EXPECT(tree.nodes > 5000);
    TW_EXPECT(tree.tips > 1000);
    TW_EXPECT(tree.leaves > 20000);
    TW_EXPECT(tree.trunk_radius > 0.25f && tree.trunk_radius < 0.8f);
    TW_EXPECT(tree.groups.size() > 4);
    for (usize g = 1; g < tree.groups.size(); ++g) {
        TW_EXPECT(tree.groups[g].bark.triangle_count() > 0);
        TW_EXPECT(tree.groups[g].reach > 0.5f);
    }
    // Same parameters, same tree.
    TreeScene again;
    TW_EXPECT(again.tree().nodes == tree.nodes && again.tree().leaves == tree.leaves);
}

TW_TEST(grass_tile_layers) {
    // A grass tile's tuft layers: 1/8, 1/8, 1/4 and 1/2 of the tufts, together all of them, every
    // layer spread over the whole tile (blades may lean a little past its edge) and rooted at the
    // ground.
    demo::GrassParams p;
    p.seed = 3;
    const demo::GrassTile tile = demo::make_grass_tile(p);
    TW_EXPECT(tile.tufts == 64 * 4);
    TW_EXPECT(tile.blade_count >= tile.tufts * p.blades_min && tile.blade_count <= tile.tufts * p.blades_max);
    TW_EXPECT(tile.stalk_count > tile.tufts / 10 && tile.stalk_count < tile.tufts / 3);
    u32 tris = 0, stalk_tris = 0;
    for (u32 l = 0; l < demo::kGrassLayers; ++l) {
        tris += tile.blades[l].triangle_count();
        stalk_tris += tile.stalks[l].triangle_count();
    }
    // Coarse (3-triangle) blades in the first p.coarse_layers layers, 5 triangles elsewhere.
    TW_EXPECT(tris > 3 * tile.blade_count && tris < 5 * tile.blade_count &&
              stalk_tris == 5 * tile.stalk_count);
    TW_EXPECT(tile.blades[0].triangle_count() % 3 == 0 && tile.blades[3].triangle_count() % 5 == 0);
    const u32 t1 = tile.blades[1].vertex_count() / 5, t3 = tile.blades[3].vertex_count() / 7; // blades
    TW_EXPECT(t3 > 3 * t1 && t3 < 5 * t1);
    for (u32 l = 0; l < demo::kGrassLayers; ++l) {
        const Mesh& m = tile.blades[l];
        float lo = 1e9f, hi = -1e9f, reach = 0.0f, xmin = 1e9f, xmax = -1e9f;
        for (u32 v = 0; v < m.vertex_count(); ++v) {
            lo = std::min(lo, m.py[v]);
            hi = std::max(hi, m.py[v]);
            xmin = std::min(xmin, m.px[v]);
            xmax = std::max(xmax, m.px[v]);
            reach = std::max(reach, std::max(std::fabs(m.px[v]), std::fabs(m.pz[v])));
        }
        TW_EXPECT(lo < 0.0f && lo > -0.1f);
        TW_EXPECT(hi > 0.4f && hi < 1.0f);
        TW_EXPECT(reach < 0.5f * p.size + 0.6f);
        TW_EXPECT(xmax - xmin > 0.8f * p.size);
    }
}
