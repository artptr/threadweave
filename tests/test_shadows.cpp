#include "jobs/job_system.hpp"
#include "render/framebuffer.hpp"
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
