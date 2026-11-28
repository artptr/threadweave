// Coloured shadows (ShadowSettings::transmit) and volumetric light shafts (Lighting::shafts).
#include "demo/geometry.hpp"
#include "jobs/job_system.hpp"
#include "render/framebuffer.hpp"
#include "render/image_io.hpp"
#include "render/mesh.hpp"
#include "render/pipeline.hpp"
#include "test.hpp"

#include <vector>

using namespace tw;

namespace {

u32 color_at(const Framebuffer& fb, u32 x, u32 y) {
    return fb.color()[usize(y) * fb.stride() + x];
}
u32 channel(u32 c, int k) {
    return (c >> (16 - 8 * k)) & 0xFF;
}
u32 differing(const Framebuffer& a, const Framebuffer& b) {
    u32 n = 0;
    for (u32 y = 0; y < a.height(); ++y)
        for (u32 x = 0; x < a.width(); ++x) n += color_at(a, x, y) != color_at(b, x, y);
    return n;
}

// A lit ground under a horizontal pane of red stained glass, the sun slanting in from +x so the
// pane's shadow falls beside it. Materials: 0 matte, 1 glass, 2 matte roof.
struct GlassScene {
    Mesh ground = make_ground_plane(20.0f, 8);
    Mesh pane;
    Mesh roof = make_box({40.0f, 0.2f, 40.0f});
    std::vector<MaterialDesc> materials;
    Camera cam;
    Lighting lighting;

    GlassScene() {
        // Facing up and two-sided: the light crosses it once either way.
        demo::add_quad(pane, {-1.5f, 1.5f, 1.5f}, {1.5f, 1.5f, 1.5f}, {1.5f, 1.5f, -1.5f},
                       {-1.5f, 1.5f, -1.5f}, {0, 1, 0});
        materials.push_back({ShadingModel::kMatte, {0.6f, 0.6f, 0.6f}, 0.0f, {}, 0.0f, {}});
        MaterialDesc glass;
        glass.model = ShadingModel::kGlass;
        glass.base = {0.95f, 0.25f, 0.2f}; // red: passes red, filters green and blue
        glass.specular = 1.0f;
        glass.param[0] = 0.04f; // F0
        glass.param[2] = 0.1f;  // haze
        glass.blend = Blend::kAlpha;
        glass.two_sided = true;
        materials.push_back(glass);
        materials.push_back(materials[0]);
        cam.position = {-1.0f, 4.5f, 6.0f};
        cam.target = {0.5f, 0.0f, 0.0f};
        lighting.key_dir = {0.5f, 1.0f, 0.1f};
        lighting.fog_density = 0.01f;
        lighting.shadow.cascades = 1;
        lighting.shadow.resolution = 512;
        lighting.shadow.splits[0] = 30.0f;
    }

    u64 render(Framebuffer& fb, unsigned threads = 4, bool with_roof = false) {
        lighting.materials = materials;
        std::vector<MeshInstance> inst = {{&ground, Mat4::identity(), 0}, {&pane, Mat4::identity(), 1}};
        if (with_roof) inst.push_back({&roof, translate({0.0f, 3.2f, 0.0f}), 2});
        JobSystem jobs(threads);
        Pipeline pipeline(jobs);
        pipeline.render(inst, cam, lighting, fb);
        transmit_tiles = pipeline.stats().transmit_tiles;
        return hash_color(fb);
    }
    u32 transmit_tiles = 0;
};

} // namespace

TW_TEST(coloured_shadow_filters_the_light_through_glass) {
    GlassScene s;
    Framebuffer clear(200, 120), coloured(200, 120);
    s.render(clear);
    TW_EXPECT(s.transmit_tiles == 0);
    s.lighting.shadow.transmit = true;
    s.render(coloured);
    TW_EXPECT(s.transmit_tiles > 0);

    // The glass only takes light away, and takes more green and blue than red.
    u32 tinted = 0;
    u64 drop[3] = {};
    for (u32 y = 0; y < clear.height(); ++y)
        for (u32 x = 0; x < clear.width(); ++x) {
            const u32 a = color_at(clear, x, y), b = color_at(coloured, x, y);
            for (int k = 0; k < 3; ++k) {
                TW_EXPECT(channel(b, k) <= channel(a, k));
                drop[k] += channel(a, k) - channel(b, k);
            }
            tinted += a != b;
        }
    TW_EXPECT(tinted > 300);
    TW_EXPECT(drop[1] > 2 * drop[0]);
    TW_EXPECT(drop[2] > 2 * drop[0]);
}

TW_TEST(coloured_shadow_without_transparent_casters_changes_nothing) {
    // With no transparent instance, transmit renders bit-identically to it being off.
    GlassScene s;
    s.materials[1] = s.materials[0];
    Framebuffer off(160, 90, kMaxSamples), on(160, 90, kMaxSamples);
    s.render(off);
    s.lighting.shadow.transmit = true;
    s.render(on);
    TW_EXPECT(s.transmit_tiles == 0);
    TW_EXPECT(differing(off, on) == 0);
}

TW_TEST(light_shafts_only_add_light) {
    GlassScene s;
    s.lighting.shafts.density = 0.05f;
    Framebuffer none(160, 90), shafts(160, 90);
    s.lighting.shafts.density = 0.0f;
    s.render(none);
    s.lighting.shafts.density = 0.05f;
    s.render(shafts);
    u32 brighter = 0;
    for (u32 y = 0; y < none.height(); ++y)
        for (u32 x = 0; x < none.width(); ++x) {
            const u32 a = color_at(none, x, y), b = color_at(shafts, x, y);
            for (int k = 0; k < 3; ++k) TW_EXPECT(channel(b, k) >= channel(a, k));
            brighter += a != b;
        }
    TW_EXPECT(brighter > 1000);
}

TW_TEST(light_shafts_vanish_in_shadowed_air) {
    // Under a roof that shadows every point within the march distance, the air scatters nothing:
    // the frame is bit-identical to one without shafts.
    GlassScene s;
    s.lighting.key_dir = {0.0f, 1.0f, 0.0f};
    s.cam.position = {0.0f, 1.5f, 6.0f};
    s.cam.target = {0.0f, 0.5f, 0.0f};
    s.lighting.shafts.max_distance = 12.0f;
    Framebuffer none(160, 90, kMaxSamples), shafts(160, 90, kMaxSamples);
    s.render(none, 4, true);
    s.lighting.shafts.density = 0.05f;
    s.render(shafts, 4, true);
    TW_EXPECT(differing(none, shafts) == 0);
    // In the open they do show.
    s.render(shafts, 4, false);
    s.lighting.shafts.density = 0.0f;
    s.render(none, 4, false);
    TW_EXPECT(differing(none, shafts) > 1000);
}

TW_TEST(coloured_shadows_and_shafts_are_deterministic_across_thread_counts) {
    // Stained glass (lead and per-pane tints), coloured shadows, shafts through the glass, MSAA.
    GlassScene s;
    s.materials[1].param[1] = 0.4f;
    s.materials[1].param[3] = 0.8f;
    s.lighting.shadow.transmit = true;
    s.lighting.shafts.density = 0.08f;
    s.lighting.shafts.steps = 13;
    u64 h[3];
    const unsigned threads[3] = {1, 5, 8};
    for (int k = 0; k < 3; ++k) {
        Framebuffer fb(203, 117, kMaxSamples);
        h[k] = s.render(fb, threads[k]);
    }
    TW_EXPECT(h[0] == h[1]);
    TW_EXPECT(h[0] == h[2]);
}

TW_TEST(light_shafts_scatter_only_inside_their_volume) {
    // A volume far from every view ray with clear air outside it: nothing scatters, bit-identical
    // to no shafts. Around the scene, the same settings do show.
    GlassScene s;
    Framebuffer none(160, 90, kMaxSamples), shafts(160, 90, kMaxSamples);
    s.render(none);
    s.lighting.shafts.density = 0.05f;
    s.lighting.shafts.outside = 0.0f;
    s.lighting.shafts.volume_min = {100.0f, 0.0f, 100.0f};
    s.lighting.shafts.volume_max = {110.0f, 10.0f, 110.0f};
    s.render(shafts);
    TW_EXPECT(differing(none, shafts) == 0);
    s.lighting.shafts.volume_min = {-10.0f, -1.0f, -10.0f};
    s.lighting.shafts.volume_max = {10.0f, 10.0f, 10.0f};
    s.render(shafts);
    TW_EXPECT(differing(none, shafts) > 1000);
}
