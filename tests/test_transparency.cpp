#include "demo/geometry.hpp"
#include "jobs/job_system.hpp"
#include "render/framebuffer.hpp"
#include "render/image_io.hpp"
#include "render/mesh.hpp"
#include "render/pipeline.hpp"
#include "test.hpp"

#include <algorithm>
#include <cstdlib>
#include <vector>

using namespace tw;

namespace {

u32 color_at(const Framebuffer& fb, u32 x, u32 y) {
    return fb.color()[usize(y) * fb.stride() + x];
}
u32 channel(u32 c, int k) {
    return (c >> (16 - 8 * k)) & 0xFF;
}

// Pixels that differ between two frames of the same size.
u32 differing(const Framebuffer& a, const Framebuffer& b) {
    u32 n = 0;
    for (u32 y = 0; y < a.height(); ++y)
        for (u32 x = 0; x < a.width(); ++x) n += color_at(a, x, y) != color_at(b, x, y);
    return n;
}

// Square panes facing +z (towards the camera) at increasing distances, over a lit ground and a
// grey wall far behind. Materials: 0 matte ground/wall, then one per pane (set by the test).
struct PaneScene {
    Mesh ground = make_ground_plane(20.0f, 8);
    Mesh wall;
    std::vector<Mesh> panes;
    std::vector<MaterialDesc> materials;
    Camera cam;
    Lighting lighting;

    explicit PaneScene(u32 count) {
        demo::add_quad(wall, {-8, 0, -6}, {8, 0, -6}, {8, 6, -6}, {-8, 6, -6}, {0, 0, 1});
        materials.push_back({ShadingModel::kMatte, {0.5f, 0.5f, 0.5f}, 0.0f, {}, 0.0f, {}});
        panes.resize(count);
        for (u32 i = 0; i < count; ++i) {
            // Each pane slightly offset so their edges cross different pixels.
            const float z = -float(i) * 0.6f, o = float(i) * 0.07f;
            demo::add_quad(panes[i], {-1.2f + o, 0.4f, z}, {1.2f + o, 0.4f, z}, {1.2f + o, 2.6f - o, z},
                           {-1.2f + o, 2.6f - o, z}, {0, 0, 1});
            const float hue = float(i) / float(count);
            materials.push_back({ShadingModel::kEmissive,
                                 {0.2f + 0.8f * hue, 0.9f - 0.6f * hue, 0.4f},
                                 0.0f,
                                 {},
                                 0.0f,
                                 {1.5f, 0.0f, 0.0f, 0.0f},
                                 Blend::kAlpha,
                                 0.5f});
        }
        cam.position = {0.4f, 2.0f, 5.0f};
        cam.target = {0.0f, 1.4f, 0.0f};
        lighting.fog_density = 0.02f;
    }

    // Ground, wall, then the panes in `order` (indices into panes).
    std::vector<MeshInstance> instances(const std::vector<u32>& order) const {
        std::vector<MeshInstance> out = {{&ground, Mat4::identity(), 0}, {&wall, Mat4::identity(), 0}};
        for (const u32 i : order) out.push_back({&panes[i], Mat4::identity(), 1 + i});
        return out;
    }

    u64 render(const std::vector<u32>& order, Framebuffer& fb, unsigned threads = 4) {
        lighting.materials = materials;
        JobSystem jobs(threads);
        Pipeline pipeline(jobs);
        const std::vector<MeshInstance> inst = instances(order);
        pipeline.render(inst, cam, lighting, fb);
        return hash_color(fb);
    }
};

} // namespace

TW_TEST(transparent_alpha_blends_over_background) {
    PaneScene s(1);
    Framebuffer none(160, 90), half(160, 90), solid(160, 90), clear(160, 90);
    s.render({}, none);
    s.render({0}, half);
    s.materials[1].opacity = 0.0f;
    s.render({0}, clear);
    s.materials[1].blend = Blend::kOpaque;
    s.materials[1].opacity = 1.0f;
    s.render({0}, solid);

    // A fully transparent pane leaves the frame bit-identical.
    TW_EXPECT(differing(none, clear) == 0);
    // Inside the pane the half-transparent colour lies between the background and the solid pane.
    u32 between = 0, inside = 0;
    for (u32 y = 30; y < 60; ++y)
        for (u32 x = 70; x < 90; ++x) {
            const u32 a = color_at(none, x, y), b = color_at(half, x, y), c = color_at(solid, x, y);
            if (a == c) continue;
            ++inside;
            bool ok = true;
            for (int k = 0; k < 3; ++k) {
                const u32 lo = std::min(channel(a, k), channel(c, k)),
                          hi = std::max(channel(a, k), channel(c, k));
                ok &= channel(b, k) >= lo && channel(b, k) <= hi;
            }
            between += ok && b != a && b != c;
        }
    TW_EXPECT(inside > 400);
    TW_EXPECT(between == inside);
}

TW_TEST(transparent_additive_only_brightens) {
    PaneScene s(1);
    s.materials[1].blend = Blend::kAdditive;
    Framebuffer none(160, 90), add(160, 90), zero(160, 90);
    s.render({}, none);
    s.render({0}, add);
    s.materials[1].opacity = 0.0f;
    s.render({0}, zero);
    TW_EXPECT(differing(none, zero) == 0);
    u32 brighter = 0;
    for (u32 y = 0; y < none.height(); ++y)
        for (u32 x = 0; x < none.width(); ++x) {
            const u32 a = color_at(none, x, y), b = color_at(add, x, y);
            for (int k = 0; k < 3; ++k) TW_EXPECT(channel(b, k) >= channel(a, k));
            brighter += a != b;
        }
    TW_EXPECT(brighter > 400);
}

TW_TEST(transparent_result_is_independent_of_submission_order) {
    // Overlapping panes composite by depth per pixel, whatever order they are submitted in.
    for (const u32 samples : {1u, kMaxSamples}) {
        PaneScene s(3);
        Framebuffer a(200, 120, samples), b(200, 120, samples), c(200, 120, samples);
        const u64 h0 = s.render({0, 1, 2}, a, 3);
        const u64 h1 = s.render({2, 0, 1}, b, 5);
        const u64 h2 = s.render({1, 2, 0}, c, 1);
        TW_EXPECT(h0 == h1);
        TW_EXPECT(h0 == h2);
    }
}

TW_TEST(transparent_behind_opaque_is_hidden) {
    // A pane behind the (opaque) wall changes nothing.
    for (const u32 samples : {1u, kMaxSamples}) {
        PaneScene s(1);
        s.panes[0] = {};
        demo::add_quad(s.panes[0], {-1, 1, -7}, {1, 1, -7}, {1, 3, -7}, {-1, 3, -7}, {0, 0, 1});
        Framebuffer none(160, 90, samples), hidden(160, 90, samples);
        s.render({}, none);
        s.render({0}, hidden);
        TW_EXPECT(differing(none, hidden) == 0);
    }
}

TW_TEST(transparent_keeps_the_nearest_layers) {
    // With more overlapping layers than a pixel keeps, the farthest are dropped: the frame equals
    // one rendered with only the kMaxFragments nearest panes.
    static_assert(kMaxFragments == 4);
    for (const u32 samples : {1u, kMaxSamples}) {
        PaneScene s(6);
        Framebuffer all(200, 120, samples), nearest(200, 120, samples);
        JobSystem jobs(4);
        Pipeline pipeline(jobs);
        s.lighting.materials = s.materials;
        const std::vector<MeshInstance> inst = s.instances({5, 4, 3, 2, 1, 0});
        pipeline.render(inst, s.cam, s.lighting, all);
        TW_EXPECT(pipeline.stats().transparent_tiles > 0);
        TW_EXPECT(pipeline.stats().fragments > 6000);
        s.render({0, 1, 2, 3}, nearest);
        TW_EXPECT(differing(all, nearest) == 0);
    }
}

TW_TEST(transparent_casts_no_shadow) {
    PaneScene s(1);
    const Mesh box = make_box({0.6f, 0.6f, 0.6f});
    s.lighting.key_dir = {0.0f, 1.0f, 0.0f};
    s.lighting.shadow.cascades = 1;
    s.lighting.shadow.resolution = 256;
    s.lighting.shadow.splits[0] = 30.0f;
    s.lighting.materials = s.materials;
    JobSystem jobs(2);
    Pipeline pipeline(jobs);
    Framebuffer fb(160, 90);
    const MeshInstance glass[] = {{&box, translate({0, 1, 0}), 1}};
    pipeline.render(glass, s.cam, s.lighting, fb);
    TW_EXPECT(pipeline.stats().shadow_triangles == 0);
    // An explicit shadow proxy still casts.
    const MeshInstance proxied[] = {{&box, translate({0, 1, 0}), 1, &box}};
    pipeline.render(proxied, s.cam, s.lighting, fb);
    TW_EXPECT(pipeline.stats().shadow_triangles > 0);
}

TW_TEST(transparent_glass_is_deterministic_across_thread_counts) {
    // Stained glass, two-sided, with a shadowed point light behind it and halos: every path of
    // the transparent resolve, with MSAA.
    PaneScene s(2);
    for (u32 i = 1; i <= 2; ++i) {
        s.materials[i] = {ShadingModel::kGlass,      {0.9f, 0.95f, 0.92f}, 2.0f, {},  0.0f,
                          {0.05f, 0.3f, 0.3f, 0.8f}, Blend::kAlpha,        1.0f, true};
    }
    s.lighting.point_count = 1;
    s.lighting.points[0] = {{0.3f, 1.5f, -2.0f}, {6.0f, 4.0f, 2.0f}, 8.0f, true};
    s.lighting.point_scatter = 0.05f;
    u64 h[3];
    const unsigned threads[3] = {1, 5, 8};
    for (int k = 0; k < 3; ++k) {
        Framebuffer fb(203, 117, kMaxSamples);
        h[k] = s.render({0, 1}, fb, threads[k]);
    }
    TW_EXPECT(h[0] == h[1]);
    TW_EXPECT(h[0] == h[2]);
}
