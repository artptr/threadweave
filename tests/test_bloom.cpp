// Full-precision colour (Framebuffer::enable_hdr) and bloom (Lighting::bloom).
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
i32 channel(u32 c, int k) {
    return i32((c >> (16 - 8 * k)) & 0xFF);
}
u32 differing(const Framebuffer& a, const Framebuffer& b) {
    u32 n = 0;
    for (u32 y = 0; y < a.height(); ++y)
        for (u32 x = 0; x < a.width(); ++x) n += color_at(a, x, y) != color_at(b, x, y);
    return n;
}

// A dim ground, a lit grey box and a small glowing box (bright enough to bloom) on the left.
// Materials: 0 matte, 1 emissive.
struct GlowScene {
    Mesh ground = make_ground_plane(20.0f, 8);
    Mesh box = make_box({0.6f, 0.6f, 0.6f});
    Mesh lamp = make_box({0.25f, 0.25f, 0.25f});
    std::vector<MaterialDesc> materials;
    Camera cam;
    Lighting lighting;

    GlowScene() {
        materials.push_back({ShadingModel::kMatte, {0.4f, 0.4f, 0.4f}, 0.2f, {}, 0.0f, {}});
        materials.push_back(
            {ShadingModel::kEmissive, {1.0f, 0.6f, 0.3f}, 0.0f, {}, 0.0f, {8.0f, 2.0f, 0.0f, 0.0f}});
        cam.position = {0.0f, 2.0f, 5.0f};
        cam.target = {0.0f, 0.6f, 0.0f};
        lighting.key_color = {0.6f, 0.55f, 0.5f};
        lighting.bloom.threshold = 1.0f;
    }

    u64 render(Framebuffer& fb, unsigned threads = 4) {
        lighting.materials = materials;
        const MeshInstance inst[] = {{&ground, Mat4::identity(), 0},
                                     {&box, translate({0.6f, 0.6f, 0.0f}), 0},
                                     {&lamp, translate({-1.2f, 1.0f, 0.5f}), 1}};
        JobSystem jobs(threads);
        Pipeline pipeline(jobs);
        pipeline.render(inst, cam, lighting, fb);
        return hash_color(fb);
    }
};

} // namespace

TW_TEST(hdr_colour_tonemaps_to_the_direct_output) {
    // Without bloom, colour from the full-precision planes matches colour written directly: exactly
    // where a pixel sees one surface, within one sRGB step where MSAA resolved several (their
    // linear value is the inverse tonemap of the resolved colour).
    GlowScene s;
    Framebuffer direct(160, 90, kMaxSamples), hdr(160, 90, kMaxSamples);
    s.render(direct);
    hdr.enable_hdr();
    s.render(hdr);
    TW_EXPECT(!direct.hdr_enabled());
    i32 worst = 0;
    for (u32 y = 0; y < direct.height(); ++y)
        for (u32 x = 0; x < direct.width(); ++x)
            for (int k = 0; k < 3; ++k)
                worst = std::max(
                    worst, std::abs(channel(color_at(direct, x, y), k) - channel(color_at(hdr, x, y), k)));
    TW_EXPECT(worst <= 1);
    TW_EXPECT(differing(direct, hdr) < direct.width() * direct.height() / 50);
    // The planes hold scene-referred light: the glowing box is far above display white.
    float peak = 0.0f;
    for (u32 y = 0; y < hdr.height(); ++y)
        for (u32 x = 0; x < hdr.width(); ++x) peak = std::max(peak, hdr.hdr_at(x, y).x);
    TW_EXPECT(peak > 4.0f);
}

TW_TEST(bloom_spreads_light_around_bright_surfaces) {
    GlowScene s;
    Framebuffer none(160, 90), bloom(160, 90);
    none.enable_hdr();
    s.render(none);
    s.lighting.bloom.intensity = 0.6f;
    s.render(bloom);
    TW_EXPECT(bloom.hdr_enabled());
    u32 brighter = 0;
    for (u32 y = 0; y < none.height(); ++y)
        for (u32 x = 0; x < none.width(); ++x) {
            const u32 a = color_at(none, x, y), b = color_at(bloom, x, y);
            for (int k = 0; k < 3; ++k) TW_EXPECT(channel(b, k) >= channel(a, k));
            brighter += a != b;
        }
    // The lamp covers a few hundred pixels; its glow reaches well beyond them.
    TW_EXPECT(brighter > 2000);
}

TW_TEST(bloom_below_threshold_changes_nothing) {
    // Nothing reaches the bright pass: the frame equals the full-precision one without bloom.
    GlowScene s;
    s.materials[1] = s.materials[0];
    Framebuffer none(160, 90, kMaxSamples), bloom(160, 90, kMaxSamples);
    none.enable_hdr();
    s.render(none);
    s.lighting.bloom.intensity = 0.6f;
    s.lighting.bloom.threshold = 50.0f;
    s.lighting.bloom.knee = 1.0f;
    s.render(bloom);
    TW_EXPECT(differing(none, bloom) == 0);
}

TW_TEST(bloom_is_deterministic_across_thread_counts) {
    // Odd sizes: odd level widths and heights down the chain.
    GlowScene s;
    s.lighting.bloom.intensity = 0.5f;
    s.lighting.bloom.levels = 7;
    u64 h[3];
    const unsigned threads[3] = {1, 5, 8};
    for (int k = 0; k < 3; ++k) {
        Framebuffer fb(203, 117, kMaxSamples);
        h[k] = s.render(fb, threads[k]);
    }
    TW_EXPECT(h[0] == h[1]);
    TW_EXPECT(h[0] == h[2]);
}

namespace {

// One row of 64 linear colours (a ramp in each channel, out of phase), composed with `grade`.
std::vector<u32> compose_ramp(const ColorGrade* grade, const u8* lut) {
    constexpr u32 w = 64;
    std::vector<float> r(w), g(w), b(w);
    for (u32 i = 0; i < w; ++i) {
        r[i] = 0.02f + 0.04f * float(i);
        g[i] = 0.02f + 0.04f * float((i + 21) % w);
        b[i] = 0.02f + 0.04f * float((i + 42) % w);
    }
    const float* hdr[3] = {r.data(), g.data(), b.data()};
    std::vector<u32> out(w);
    compose_rows(hdr, BloomView{}, out.data(), w, w, 0, 1, grade, lut);
    return out;
}

} // namespace

TW_TEST(colour_grade_saturation_and_contrast) {
    const std::vector<u32> plain = compose_ramp(nullptr, nullptr);
    // Neutral contrast's table is the plain sRGB one.
    std::vector<u8> lut(kGradedLutSize);
    graded_srgb_lut(1.0f, lut.data());
    TW_EXPECT(compose_ramp(nullptr, lut.data()) == plain);
    // No saturation: grey.
    ColorGrade grey;
    grey.saturation = 0.0f;
    for (const u32 c : compose_ramp(&grey, nullptr)) {
        const int r = int((c >> 16) & 0xFF), g = int((c >> 8) & 0xFF), b = int(c & 0xFF);
        TW_EXPECT(std::abs(r - g) <= 1 && std::abs(g - b) <= 1);
    }
    // More contrast: darks darker, lights lighter, mid grey about where it was.
    graded_srgb_lut(1.6f, lut.data());
    std::vector<u8> base(kGradedLutSize);
    graded_srgb_lut(1.0f, base.data());
    TW_EXPECT(lut[kGradedLutSize / 64] < base[kGradedLutSize / 64]);
    TW_EXPECT(lut[kGradedLutSize * 3 / 4] > base[kGradedLutSize * 3 / 4]);
    const u32 mid = kGradedLutSize * 21 / 100; // linear 0.21: sRGB ~0.5
    TW_EXPECT(std::abs(int(lut[mid]) - int(base[mid])) <= 3);
}
