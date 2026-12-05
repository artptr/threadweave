#include "jobs/job_system.hpp"
#include "render/framebuffer.hpp"
#include "render/image_io.hpp"
#include "render/mesh.hpp"
#include "render/pipeline.hpp"
#include "render/raster.hpp"
#include "test.hpp"

#include <algorithm>
#include <cstdlib>
#include <vector>

using namespace tw;

namespace {

// Screen pixel of world point p, as the pipeline projects it.
void project(const Camera& cam, const Framebuffer& fb, Vec3 p, u32& px, u32& py) {
    const float aspect = float(fb.width()) / float(fb.height());
    const Mat4 vp = perspective_reverse_z(cam.fovy_radians, aspect, cam.near_z) *
                    look_at(cam.position, cam.target, cam.up);
    const Vec4 c = vp * Vec4{p.x, p.y, p.z, 1.0f};
    px = u32((c.x / c.w * 0.5f + 0.5f) * float(fb.width()));
    py = u32((0.5f - c.y / c.w * 0.5f) * float(fb.height()));
}

u32 luma(const Framebuffer& fb, u32 x, u32 y) {
    const u32 c = fb.color()[usize(y) * fb.stride() + x];
    return ((c >> 16) & 0xFF) + ((c >> 8) & 0xFF) + (c & 0xFF);
}

} // namespace

TW_TEST(raster_depth_only_matches_full_raster) {
    Framebuffer full(64, 64), depth_only(64, 64);
    const Viewport vp = Viewport::make(64, 64);
    std::fill_n(full.tile_depth(0), kTilePixels, 0.0f);
    std::fill_n(full.tile_visibility(0), kTilePixels, kNoTriangle);
    std::fill_n(depth_only.tile_depth(0), kTilePixels, 0.0f);
    u32 state = 12345;
    auto rnd = [&] {
        state = state * 1664525u + 1013904223u;
        return float(state >> 8) * (1.0f / 16777216.0f);
    };
    for (int i = 0; i < 200; ++i) {
        ClipVertex v[3];
        for (ClipVertex& c : v) c = {rnd() * 2.4f - 1.2f, rnd() * 2.4f - 1.2f, rnd(), 1.0f, {}};
        TriSetup ts[kMaxClippedTriangles];
        DepthSetup ds[kMaxClippedTriangles];
        const int n = clip_and_setup(v, vp, false, 0, ts);
        TW_EXPECT(clip_and_setup_depth(v, vp, false, ds) == n);
        for (int k = 0; k < n; ++k) {
            raster_triangle_in_tile(ts[k], u32(i), 0, 0, full.tile_depth(0), full.tile_visibility(0));
            raster_depth_in_tile(ds[k], 0, 0, depth_only.tile_depth(0));
        }
    }
    int covered = 0, mismatched = 0;
    for (u32 y = 0; y < 64; ++y)
        for (u32 x = 0; x < 64; ++x) {
            covered += full.depth_at(x, y) > 0.0f;
            mismatched += full.depth_at(x, y) != depth_only.depth_at(x, y);
        }
    TW_EXPECT(covered > 64 * 64 / 2);
    TW_EXPECT(mismatched == 0);
}

TW_TEST(shadow_falls_under_occluder_only) {
    // A box floating over a ground plane, sun straight overhead (exercises the degenerate
    // light basis). The ground under the box must darken; open ground must not change.
    const Mesh ground = make_ground_plane(20.0f, 8);
    const Mesh box = make_box({0.6f, 0.6f, 0.6f});
    const MaterialDesc materials[] = {{ShadingModel::kMatte, {0.6f, 0.6f, 0.6f}, 0.0f, {}, 0.0f, {}}};
    const MeshInstance instances[] = {{&ground, Mat4::identity(), 0},
                                      {&box, translate({5.0f, 1.5f, 0.0f}), 0}};
    Camera cam;
    cam.position = {5.0f, 8.0f, 8.0f};
    cam.target = {5.0f, 0.0f, 0.0f};
    Lighting lit;
    lit.key_dir = {0.0f, 1.0f, 0.0f};
    lit.fog_density = 0.0f;
    lit.materials = materials;
    lit.shadow.cascades = 2;
    lit.shadow.resolution = 512;
    lit.shadow.splits[0] = 12.0f;
    lit.shadow.splits[1] = 40.0f;
    Lighting unlit = lit;
    unlit.shadow.cascades = 0;

    JobSystem jobs(3);
    Pipeline pipeline(jobs);
    Framebuffer on(320, 180), off(320, 180);
    pipeline.render(instances, cam, lit, on);
    TW_EXPECT(pipeline.shadow_frame().cascades == 2);
    TW_EXPECT(pipeline.stats().shadow_triangles > 0);
    pipeline.render(instances, cam, unlit, off);
    TW_EXPECT(pipeline.shadow_frame().cascades == 0);

    u32 x, y;
    project(cam, on, {5.0f, 0.0f, 0.0f}, x, y); // under the box
    TW_EXPECT(luma(on, x, y) * 10 < luma(off, x, y) * 7);
    for (const Vec3 p : {Vec3{2.0f, 0.0f, 1.0f}, Vec3{8.0f, 0.0f, -1.0f}, Vec3{5.0f, 0.0f, 3.0f}}) {
        project(cam, on, p, x, y);
        TW_EXPECT(std::abs(int(luma(on, x, y)) - int(luma(off, x, y))) <= 3);
    }
    // The box's own lit top is not self-shadowed.
    project(cam, on, {5.0f, 2.1f, 0.0f}, x, y);
    TW_EXPECT(std::abs(int(luma(on, x, y)) - int(luma(off, x, y))) <= 3);
}

namespace {

// Point light 4 units over a ground plane, inside its own visible sphere, with a box between the
// light and the ground at x = 1.5. Sun and fill are off, ambient is faint.
struct PointScene {
    Mesh ground = make_ground_plane(20.0f, 8);
    Mesh bulb = make_uv_sphere(0.3f, 8, 12);
    Mesh box = make_box({0.5f, 0.5f, 0.5f});
    Mesh offset_box; // the same box 1.5 units further along +x, as a stand-in caster
    MaterialDesc materials[1] = {{ShadingModel::kMatte, {0.7f, 0.7f, 0.7f}, 0.0f, {}, 0.0f, {}}};
    std::vector<MeshInstance> instances;
    Camera cam;
    Lighting lighting;

    PointScene() {
        append_mesh(offset_box, box, translate({1.5f, 0.0f, 0.0f}));
        const Vec3 light{0.0f, 4.0f, 0.0f};
        instances = {{&ground, Mat4::identity(), 0},
                     {&bulb, translate(light), 0},
                     {&box, translate({1.5f, 2.0f, 0.0f}), 0}};
        cam.position = {0.0f, 9.0f, 9.0f};
        cam.target = {0.0f, 0.0f, 0.0f};
        lighting.key_color = {}; // only the point light lights the scene (and a little sky)
        lighting.fill_color = {};
        lighting.sky_zenith = {0.02f, 0.02f, 0.02f};
        lighting.ground_ambient = {0.02f, 0.02f, 0.02f};
        lighting.fog_density = 0.0f;
        lighting.materials = materials;
        lighting.point_count = 1;
        lighting.points[0] = {light, {40.0f, 40.0f, 40.0f}, 12.0f, true, 1};
    }
};

} // namespace

TW_TEST(point_light_shadow_falls_behind_occluder) {
    PointScene s;
    Lighting off = s.lighting;
    off.shadow.point_resolution = 0;
    JobSystem jobs(4);
    Pipeline pipeline(jobs);
    Framebuffer on_fb(320, 180), off_fb(320, 180);
    pipeline.render(s.instances, s.cam, s.lighting, on_fb);
    TW_EXPECT(pipeline.shadow_frame().point_depth[0] != nullptr);
    TW_EXPECT(pipeline.stats().shadow_triangles > 0);
    pipeline.render(s.instances, s.cam, off, off_fb);
    TW_EXPECT(pipeline.shadow_frame().point_depth[0] == nullptr);

    u32 x, y;
    // Light (0,4,0) through the box centre (1.5,2,0) hits the ground at (3,0,0).
    project(s.cam, on_fb, {3.0f, 0.0f, 0.0f}, x, y);
    TW_EXPECT(luma(on_fb, x, y) * 10 < luma(off_fb, x, y) * 6);
    // Open ground around the light stays lit: in particular the light's own sphere (its
    // self_instance) must not occlude it.
    for (const Vec3 p : {Vec3{-3.0f, 0.0f, 0.0f}, Vec3{0.0f, 0.0f, 3.0f}, Vec3{0.0f, 0.0f, -2.5f}}) {
        project(s.cam, on_fb, p, x, y);
        TW_EXPECT(std::abs(int(luma(on_fb, x, y)) - int(luma(off_fb, x, y))) <= 3);
    }
}

TW_TEST(shadow_proxy_casts_instead_of_mesh) {
    // The box keeps its transform but casts through a stand-in moved 1.5 units along x: the
    // shadow moves with the stand-in, and the real box no longer casts.
    PointScene s;
    s.instances[2].shadow_mesh = &s.offset_box; // stand-in centred at (3, 2, 0)
    JobSystem jobs(2);
    Pipeline pipeline(jobs);
    Framebuffer with_proxy(320, 180), plain(320, 180);
    pipeline.render(s.instances, s.cam, s.lighting, with_proxy);
    PointScene ref;
    pipeline.render(ref.instances, ref.cam, ref.lighting, plain);

    u32 x, y;
    project(s.cam, with_proxy, {3.0f, 0.0f, 0.0f}, x, y); // under the real box: no longer shadowed
    TW_EXPECT(luma(with_proxy, x, y) * 10 > luma(plain, x, y) * 13);
    // Light (0,4,0) through the stand-in's centre (3,2,0) hits the ground at (6,0,0).
    project(s.cam, with_proxy, {6.0f, 0.0f, 0.0f}, x, y);
    TW_EXPECT(luma(with_proxy, x, y) * 10 < luma(plain, x, y) * 6);
}

namespace {

// Boxes standing on a ground plane under a low sun, all static casters (cached shadows); the
// frame's instances draw them but do not cast.
struct CachedScene {
    Mesh ground = make_ground_plane(60.0f, 24);
    Mesh box = make_box({0.6f, 1.2f, 0.6f});
    MaterialDesc materials[1] = {{ShadingModel::kMatte, {0.6f, 0.6f, 0.6f}, 0.0f, {}, 0.0f, {}}};
    std::vector<MeshInstance> instances, statics;
    Camera cam;
    Lighting lighting;

    CachedScene() {
        instances.push_back({&ground, Mat4::identity(), 0, nullptr, false});
        for (int i = -6; i <= 6; ++i)
            for (int j = -6; j <= 6; ++j) {
                const Mat4 m = translate({float(i) * 4.0f + 0.3f * float(j), 1.2f, float(j) * 4.0f});
                instances.push_back({&box, m, 0, nullptr, false});
                statics.push_back({&box, m, 0});
            }
        cam.position = {0.0f, 3.0f, 10.0f};
        cam.target = {0.0f, 1.0f, 0.0f};
        lighting.key_dir = {0.5f, 0.6f, 0.3f};
        lighting.fog_density = 0.0f;
        lighting.materials = materials;
        lighting.shadow.cascades = 2;
        lighting.shadow.resolution = 256; // small tiles' worth of world: walking crosses many
        lighting.shadow.splits[0] = 8.0f;
        lighting.shadow.splits[1] = 30.0f;
        lighting.shadow.cache_static = true;
    }
    u64 render(Pipeline& p, Framebuffer& fb) {
        p.render(instances, cam, lighting, fb, statics);
        return hash_color(fb);
    }
};

} // namespace

TW_TEST(cached_shadow_falls_under_static_caster) {
    CachedScene s;
    JobSystem jobs(4);
    Pipeline pipeline(jobs);
    Framebuffer on(320, 180), off(320, 180);
    s.render(pipeline, on);
    TW_EXPECT(pipeline.stats().shadow_cache_tiles > 0);
    s.lighting.shadow.cascades = 0;
    s.render(pipeline, off);
    // The box at the origin throws its shadow away from the sun (-x, -z) along the ground.
    u32 x, y;
    project(s.cam, on, {-1.6f, 0.0f, -1.0f}, x, y);
    TW_EXPECT(luma(on, x, y) * 10 < luma(off, x, y) * 7);
    // Ground on the sunny side stays lit.
    project(s.cam, on, {1.9f, 0.0f, 1.9f}, x, y);
    TW_EXPECT(std::abs(int(luma(on, x, y)) - int(luma(off, x, y))) <= 3);
}

TW_TEST(cached_shadows_do_not_depend_on_earlier_frames) {
    // One pipeline walks the camera 12 m in small steps (its cache fills tile by tile, ahead of
    // need); a fresh one renders only the last frame, without prefetching. Bit-identical.
    CachedScene walk, fresh;
    JobSystem jobs(4);
    Pipeline a(jobs), b(jobs);
    Framebuffer fa(320, 180), fb(320, 180);
    u64 last = 0;
    for (int step = 0; step <= 24; ++step) {
        walk.cam.position = {-6.0f + 0.5f * float(step), 3.0f, 10.0f - 0.2f * float(step)};
        walk.cam.target = walk.cam.position + Vec3{0.3f, -2.0f, -10.0f};
        last = walk.render(a, fa);
    }
    fresh.cam = walk.cam;
    fresh.lighting.shadow.cache_prefetch = 0;
    TW_EXPECT(fresh.render(b, fb) == last);
}

TW_TEST(cached_shadows_are_deterministic_across_thread_counts) {
    CachedScene s;
    u64 h[3];
    const unsigned threads[3] = {1, 5, 8};
    for (int i = 0; i < 3; ++i) {
        JobSystem jobs(threads[i]);
        Pipeline p(jobs);
        Framebuffer fb(320, 180, 4);
        h[i] = s.render(p, fb);
    }
    TW_EXPECT(h[0] == h[1] && h[1] == h[2]);
}

TW_TEST(sun_cached_caster_still_casts_into_point_maps) {
    // The box's sun shadow comes from the cache (MeshInstance::sun_cached), but the cache covers
    // the cascades only: the box must still occlude the point light.
    PointScene s;
    s.instances[2].sun_cached = true;
    const MeshInstance statics[1] = {s.instances[2]};
    s.lighting.shadow.cascades = 2;
    s.lighting.shadow.resolution = 256;
    s.lighting.shadow.splits[0] = 8.0f;
    s.lighting.shadow.splits[1] = 30.0f;
    s.lighting.shadow.cache_static = true;
    Lighting off = s.lighting;
    off.shadow.point_resolution = 0;
    JobSystem jobs(4);
    Pipeline pipeline(jobs);
    Framebuffer on_fb(320, 180), off_fb(320, 180);
    pipeline.render(s.instances, s.cam, s.lighting, on_fb, statics);
    TW_EXPECT(pipeline.stats().shadow_cache_tiles > 0);
    pipeline.render(s.instances, s.cam, off, off_fb, statics);
    u32 x, y;
    project(s.cam, on_fb, {3.0f, 0.0f, 0.0f}, x, y); // behind the box, seen from the light
    TW_EXPECT(luma(on_fb, x, y) * 10 < luma(off_fb, x, y) * 6);
}

TW_TEST(sun_cached_casters_cast_into_cascades_without_cache) {
    // With the cache, sun_cached casters give the same frame as casters left out of the frame's
    // instances; without it they cast into the cascades as usual.
    CachedScene ref, s;
    for (usize i = 1; i < s.instances.size(); ++i) {
        s.instances[i].casts_shadow = true;
        s.instances[i].sun_cached = true;
    }
    JobSystem jobs(4);
    Pipeline pa(jobs), pb(jobs);
    Framebuffer a(320, 180), b(320, 180);
    TW_EXPECT(s.render(pa, a) == ref.render(pb, b));

    s.lighting.shadow.cache_static = false;
    s.render(pa, a);
    TW_EXPECT(pa.stats().shadow_cache_tiles == 0);
    s.lighting.shadow.cascades = 0;
    s.render(pa, b);
    u32 x, y;
    project(s.cam, a, {-1.6f, 0.0f, -1.0f}, x, y); // the origin box's shadow, as with the cache
    TW_EXPECT(luma(a, x, y) * 10 < luma(b, x, y) * 7);
}
