#include "demo/impostor_bake.hpp"
#include "jobs/job_system.hpp"
#include "render/framebuffer.hpp"
#include "render/image_io.hpp"
#include "render/mesh.hpp"
#include "render/pipeline.hpp"
#include "render/texture.hpp"
#include "test.hpp"

#include <cmath>
#include <vector>

using namespace tw;

namespace {

// A w x h texture whose quadrants are red (top left), green (top right), blue (bottom left) and
// white (bottom right); alpha from `alpha(x, y)` if given.
Texture quadrant_texture(u32 w, u32 h, float (*alpha)(u32, u32, u32, u32) = nullptr) {
    std::vector<float> r(w * h), g(w * h), b(w * h), a(w * h);
    for (u32 y = 0; y < h; ++y)
        for (u32 x = 0; x < w; ++x) {
            const bool right = x >= w / 2, bottom = y >= h / 2;
            const usize i = usize(y) * w + x;
            r[i] = (!right && !bottom) || (right && bottom) ? 0.8f : 0.0f;
            g[i] = (right && !bottom) || (right && bottom) ? 0.8f : 0.0f;
            b[i] = bottom ? 0.8f : 0.0f;
            a[i] = alpha ? alpha(x, y, w, h) : 1.0f;
        }
    TextureSource src;
    src.width = w;
    src.height = h;
    src.r = r.data();
    src.g = g.data();
    src.b = b.data();
    src.a = alpha ? a.data() : nullptr;
    return Texture::build(src);
}

float disc(u32 x, u32 y, u32 w, u32 h) {
    const float dx = (float(x) + 0.5f) / float(w) - 0.5f, dy = (float(y) + 0.5f) / float(h) - 0.5f;
    return dx * dx + dy * dy < 0.3f * 0.3f ? 1.0f : 0.0f;
}

// A 2 x 2 quad in the z = 0 plane facing +z, texture u along +x, v down (-y).
Mesh textured_quad() {
    Mesh m;
    m.enable_uv();
    m.resize_vertices(4);
    const float x[4] = {-1, 1, 1, -1}, y[4] = {-1, -1, 1, 1}, u[4] = {0, 1, 1, 0}, v[4] = {1, 1, 0, 0};
    for (u32 i = 0; i < 4; ++i) {
        m.set_vertex(i, {x[i], y[i], 0.0f}, {0, 0, 1});
        m.set_uv(i, u[i], v[i]);
    }
    m.indices.resize(6);
    const u32 idx[6] = {0, 1, 2, 0, 2, 3};
    for (u32 i = 0; i < 6; ++i) m.indices[i] = idx[i];
    return m;
}

u32 color_at(const Framebuffer& fb, u32 x, u32 y) {
    return fb.color()[usize(y) * fb.stride() + x];
}
u32 channel(u32 c, int k) {
    return (c >> (16 - 8 * k)) & 0xFF;
}

struct QuadScene {
    Mesh quad = textured_quad();
    std::vector<Texture> textures;
    std::vector<MaterialDesc> materials;
    Camera cam;
    Lighting lighting;

    QuadScene() {
        textures.push_back(quadrant_texture(8, 8));
        MaterialDesc m{ShadingModel::kTextured, {1.0f, 1.0f, 1.0f}, 0.0f, {}, 0.0f, {}};
        m.texture = 0;
        materials.push_back(m);
        cam.position = {0.0f, 0.0f, 3.0f};
        cam.target = {0.0f, 0.0f, 0.0f};
        cam.fovy_radians = 1.0f;
        lighting.key_dir = {0.0f, 0.0f, 1.0f};
        lighting.fog_density = 0.0f;
    }

    u64 render(Framebuffer& fb, unsigned threads = 4) {
        lighting.materials = materials;
        lighting.textures = textures;
        JobSystem jobs(threads);
        Pipeline pipeline(jobs);
        const MeshInstance inst[1] = {{&quad, Mat4::identity(), 0}};
        pipeline.render(inst, cam, lighting, fb);
        return hash_color(fb);
    }
};

} // namespace

TW_TEST(texture_samples_texel_centres_in_linear_colour) {
    const Texture t = quadrant_texture(4, 4);
    TW_EXPECT(t.level_count() == 3);
    // Centre of texel (0, 0): red; texel (3, 0): green; texel (0, 3): blue; (3, 3): white.
    const TexelSample a = t.sample(0.125f, 0.125f, 0.0f), b = t.sample(0.875f, 0.125f, 0.0f);
    const TexelSample c = t.sample(0.125f, 0.875f, 0.0f), d = t.sample(0.875f, 0.875f, 0.0f);
    auto near = [](float x, float y) { return std::fabs(x - y) < 0.01f; };
    TW_EXPECT(near(a.color.x, 0.8f) && near(a.color.y, 0.0f) && near(a.color.z, 0.0f));
    TW_EXPECT(near(b.color.x, 0.0f) && near(b.color.y, 0.8f) && near(b.color.z, 0.0f));
    TW_EXPECT(near(c.color.x, 0.0f) && near(c.color.y, 0.0f) && near(c.color.z, 0.8f));
    TW_EXPECT(near(d.color.x, 0.8f) && near(d.color.y, 0.8f) && near(d.color.z, 0.8f));
    TW_EXPECT(near(a.alpha, 1.0f));
    // Outside [0, 1] addressing clamps to the edge texels.
    const TexelSample e = t.sample(-3.0f, 2.0f, 0.0f);
    TW_EXPECT(near(e.color.z, 0.8f) && near(e.color.x, 0.0f));
}

TW_TEST(texture_mips_preserve_alpha_coverage) {
    const Texture t = quadrant_texture(128, 128, disc);
    const float cutoff = t.alpha_cutoff();
    auto cov = [&](u32 level) {
        const TextureLevel& l = t.level(level);
        u32 n = 0;
        for (usize i = 0; i < l.a.size(); ++i) n += float(l.a[i]) / 255.0f >= cutoff;
        return float(n) / float(l.a.size());
    };
    const float c0 = cov(0);
    TW_EXPECT(c0 > 0.25f && c0 < 0.32f); // pi * 0.3^2 = 0.283
    for (u32 l = 1; l < t.level_count(); ++l)
        if (t.level(l).width >= 8) TW_EXPECT(std::fabs(cov(l) - c0) < 0.06f);
    // Colour under the cut-out corners was dilated from the disc, not left black.
    const TextureLevel& l0 = t.level(0);
    TW_EXPECT(l0.a[0] == 0 && (l0.r[0] > 0 || l0.g[0] > 0 || l0.b[0] > 0));
}

TW_TEST(textured_quad_shows_its_texture_the_right_way_up) {
    QuadScene s;
    Framebuffer fb(96, 96);
    s.render(fb);
    // The quad spans roughly the middle half of the frame; sample well inside each quadrant.
    const u32 tl = color_at(fb, 36, 36), tr = color_at(fb, 60, 36), bl = color_at(fb, 36, 60),
              br = color_at(fb, 60, 60);
    TW_EXPECT(channel(tl, 0) > 100 && channel(tl, 1) < 40 && channel(tl, 2) < 40); // red
    TW_EXPECT(channel(tr, 1) > 100 && channel(tr, 0) < 40 && channel(tr, 2) < 40); // green
    TW_EXPECT(channel(bl, 2) > 100 && channel(bl, 0) < 40 && channel(bl, 1) < 40); // blue
    TW_EXPECT(channel(br, 0) > 100 && channel(br, 1) > 100 && channel(br, 2) > 100); // white
}

TW_TEST(textured_quad_is_deterministic_across_thread_counts) {
    QuadScene s;
    s.cam.position = {1.4f, 0.8f, 2.2f}; // oblique: perspective-correct coordinates, several mips
    Framebuffer a(160, 90, 4), b(160, 90, 4), c(160, 90, 4);
    const u64 h1 = s.render(a, 1), h5 = s.render(b, 5), h8 = s.render(c, 8);
    TW_EXPECT(h1 == h5 && h5 == h8);
}

TW_TEST(cutout_with_opaque_texture_matches_plain_raster) {
    // Every texel passes: the alpha-tested kernels must cover exactly what the plain ones do.
    for (const bool bounds : {false, true})
        for (const u32 samples : {1u, 4u}) {
            QuadScene s;
            s.cam.position = {1.4f, 0.8f, 2.2f};
            s.lighting.depth_bounds = bounds;
            Framebuffer plain(160, 90, samples), cut(160, 90, samples);
            const u64 a = s.render(plain);
            s.materials[0].cutout = true;
            const u64 b = s.render(cut);
            TW_EXPECT(a == b);
        }
}

TW_TEST(cutout_covers_only_texels_above_the_cutoff) {
    QuadScene s;
    s.textures[0] = quadrant_texture(64, 64, disc);
    s.materials[0].cutout = true;
    Framebuffer fb(96, 96);
    s.render(fb);
    // The quad spans pixels ~[24, 72) on both axes (2 units at distance 3, fovy 1 rad); the disc
    // has radius 0.3 of it around its centre (~14 px).
    u32 inside_hit = 0, inside = 0, corner_hit = 0, corners = 0;
    for (u32 y = 24; y < 72; ++y)
        for (u32 x = 24; x < 72; ++x) {
            const float dx = (float(x) + 0.5f - 48.0f) / 48.0f, dy = (float(y) + 0.5f - 48.0f) / 48.0f;
            const float r = std::sqrt(dx * dx + dy * dy);
            const bool hit = fb.visibility_at(x, y) != kNoTriangle;
            if (r < 0.22f) {
                ++inside;
                inside_hit += hit;
            } else if (r > 0.38f) {
                ++corners;
                corner_hit += hit;
            }
        }
    TW_EXPECT(inside > 200 && inside_hit == inside);
    TW_EXPECT(corners > 1000 && corner_hit == 0);
}

TW_TEST(cutout_is_deterministic_across_thread_counts) {
    QuadScene s;
    s.textures[0] = quadrant_texture(64, 64, disc);
    s.materials[0].cutout = true;
    s.cam.position = {1.4f, 0.8f, 2.2f};
    s.lighting.depth_bounds = true;
    Framebuffer a(160, 90, 4), b(160, 90, 4), c(160, 90, 4);
    const u64 h1 = s.render(a, 1), h5 = s.render(b, 5), h8 = s.render(c, 8);
    TW_EXPECT(h1 == h5 && h5 == h8);
}

namespace {

// A matte sphere of radius 1 at the origin baked from the front (looking along -z) into one
// 64 x 64 picture spanning [-1.25, 1.25]^2.
Texture bake_sphere(unsigned threads) {
    static const Mesh sphere = make_uv_sphere(1.0f, 48, 64);
    const MaterialDesc mats[1] = {{ShadingModel::kMatte, {0.6f, 0.3f, 0.1f}, 0.0f, {}, 0.0f, {}}};
    const MeshInstance inst[1] = {{&sphere, Mat4::identity(), 0}};
    demo::BakeView view;
    view.centre = {0, 0, 0};
    view.forward = {0, 0, -1};
    view.half_height = 1.25f;
    demo::BakeSettings bs;
    bs.frame_width = bs.frame_height = 64;
    bs.threads = threads;
    return demo::bake_atlas(inst, mats, {}, std::span<const demo::BakeView>(&view, 1), 64, 64, bs);
}

} // namespace

TW_TEST(bake_captures_albedo_normals_and_coverage) {
    const Texture t = bake_sphere(4);
    const TextureLevel& l = t.level(0);
    auto at = [&](u32 x, u32 y) { return usize(y) * l.width + x; };
    // Centre: the sphere's albedo, normal towards the eye.
    const TexelSample c = t.sample(0.5f, 0.5f, 0.0f);
    TW_EXPECT(std::fabs(c.color.x - 0.6f) < 0.02f && std::fabs(c.color.y - 0.3f) < 0.02f &&
              std::fabs(c.color.z - 0.1f) < 0.02f);
    TW_EXPECT(c.normal.z > 0.98f);
    // Left of centre the normal turns left (-x), above it up (-y: v runs down the image).
    TW_EXPECT(t.sample(0.2f, 0.5f, 0.0f).normal.x < -0.5f);
    TW_EXPECT(t.sample(0.5f, 0.2f, 0.0f).normal.y < -0.5f);
    // Coverage: a disc of radius 1 in a 2.5 x 2.5 frame, empty corners.
    TW_EXPECT(l.a[at(0, 0)] == 0 && l.a[at(63, 63)] == 0 && l.a[at(32, 32)] == 255);
    u32 inside = 0;
    for (usize i = 0; i < l.a.size(); ++i) inside += l.a[i] >= 128;
    const float frac = float(inside) / float(l.a.size()), expect = 3.14159f / (2.5f * 2.5f);
    TW_EXPECT(std::fabs(frac - expect) < 0.02f);
}

TW_TEST(bake_is_deterministic_across_thread_counts) {
    const Texture a = bake_sphere(1), b = bake_sphere(5);
    bool same = true;
    for (u32 lv = 0; lv < a.level_count(); ++lv) {
        const TextureLevel &x = a.level(lv), &y = b.level(lv);
        for (usize i = 0; i < x.a.size(); ++i)
            same &= x.r[i] == y.r[i] && x.g[i] == y.g[i] && x.b[i] == y.b[i] && x.a[i] == y.a[i] &&
                    x.nx[i] == y.nx[i] && x.ny[i] == y.ny[i] && x.nz[i] == y.nz[i];
    }
    TW_EXPECT(same);
}

TW_TEST(textured_triangles_after_many_untextured_keep_their_coordinates) {
    // The quad, then an untextured sphere beside it, then a second textured quad: with one
    // thread they share a setup chunk, and the second quad grows the chunk's texture-coordinate
    // array past the sphere's setups. The first quad's entries must survive that growth: it cuts
    // out exactly as it does alone.
    QuadScene s;
    s.textures[0] = quadrant_texture(64, 64, disc);
    s.materials[0].cutout = true;
    s.materials.push_back({ShadingModel::kMatte, {0.5f, 0.5f, 0.5f}, 0.0f, {}, 0.0f, {}});
    const Mesh sphere = make_uv_sphere(0.2f, 16, 14); // ~400 triangles: one setup chunk for all

    s.lighting.materials = s.materials;
    s.lighting.textures = s.textures;
    JobSystem jobs(1);
    Pipeline pipeline(jobs);
    Framebuffer alone(96, 96), with(96, 96);
    const MeshInstance quad_only[1] = {{&s.quad, Mat4::identity(), 0}};
    pipeline.render(quad_only, s.cam, s.lighting, alone);
    // All in view (it spans +-1.64 at z = 0), the others clear of the first quad's pixels.
    const MeshInstance both[3] = {{&s.quad, Mat4::identity(), 0},
                                  {&sphere, translate({-1.4f, 0.0f, 0.0f}), 1},
                                  {&s.quad, translate({1.45f, 0.0f, 0.0f}) * scale(0.12f), 0}};
    pipeline.render(both, s.cam, s.lighting, with);
    u32 differ = 0;
    for (u32 y = 24; y < 72; ++y)
        for (u32 x = 26; x < 70; ++x) differ += (alone.visibility_at(x, y) != kNoTriangle) != (with.visibility_at(x, y) != kNoTriangle);
    TW_EXPECT(sphere.triangle_count() > 300 && sphere.triangle_count() + 4 <= 512);
    TW_EXPECT(differ == 0);
}
