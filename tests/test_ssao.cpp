#include "jobs/job_system.hpp"
#include "render/framebuffer.hpp"
#include "render/image_io.hpp"
#include "render/mesh.hpp"
#include "render/pipeline.hpp"
#include "test.hpp"

#include <cstdlib>

using namespace tw;

namespace {

void project(const Camera& cam, const Framebuffer& fb, Vec3 p, u32& px, u32& py) {
    const float aspect = float(fb.width()) / float(fb.height());
    const Mat4 vp = perspective_reverse_z(cam.fovy_radians, aspect, cam.near_z) *
                    look_at(cam.position, cam.target, cam.up);
    const Vec4 c = vp * Vec4{p.x, p.y, p.z, 1.0f};
    px = u32((c.x / c.w * 0.5f + 0.5f) * float(fb.width()));
    py = u32((0.5f - c.y / c.w * 0.5f) * float(fb.height()));
}

u32 color_at(const Framebuffer& fb, u32 x, u32 y) {
    return fb.color()[usize(y) * fb.stride() + x];
}

u32 luma(const Framebuffer& fb, u32 x, u32 y) {
    const u32 c = color_at(fb, x, y);
    return ((c >> 16) & 0xFF) + ((c >> 8) & 0xFF) + (c & 0xFF);
}

// A box resting on a ground plane, lit only by the sky ambient (no sun, fill, fog or shadows), so
// any difference AO makes is the ambient term.
struct ContactScene {
    Mesh ground = make_ground_plane(20.0f, 8);
    Mesh box = make_box({0.6f, 0.6f, 0.6f});
    MaterialDesc materials[1] = {{ShadingModel::kMatte, {0.7f, 0.7f, 0.7f}, 0.0f, {}, 0.0f, {}}};
    MeshInstance instances[2] = {{&ground, Mat4::identity(), 0}, {&box, translate({0.0f, 0.6f, 0.0f}), 0}};
    Camera cam;
    Lighting lighting;

    ContactScene() {
        cam.position = {0.0f, 4.0f, 7.0f};
        cam.target = {0.0f, 0.5f, 0.0f};
        lighting.key_color = {};
        lighting.fill_color = {};
        lighting.sky_zenith = {0.6f, 0.6f, 0.6f};
        lighting.ground_ambient = {0.3f, 0.3f, 0.3f};
        lighting.fog_density = 0.0f;
        lighting.materials = materials;
        lighting.ao.radius = 1.0f;
        lighting.ao.intensity = 6.0f;
        lighting.ao.max_screen_radius = 0.15f; // small frame: keep the disc at the full radius
    }
};

} // namespace

TW_TEST(ssao_darkens_contact_only) {
    ContactScene s;
    Lighting off = s.lighting;
    off.ao.radius = 0.0f;
    JobSystem jobs(4);
    Pipeline pipeline(jobs);
    Framebuffer on_fb(320, 180), off_fb(320, 180);
    pipeline.render(s.instances, s.cam, s.lighting, on_fb);
    TW_EXPECT(pipeline.ao_view().ao != nullptr);
    TW_EXPECT(pipeline.stats().ao_cpu_ms > 0.0);
    pipeline.render(s.instances, s.cam, off, off_fb);
    TW_EXPECT(pipeline.ao_view().ao == nullptr);
    TW_EXPECT(pipeline.stats().ao_ms == 0.0);

    u32 x, y;
    // Ground just in front of the box, and the bottom of its front face: both in the corner.
    for (const Vec3 p : {Vec3{0.0f, 0.0f, 0.75f}, Vec3{0.0f, 0.1f, 0.6f}}) {
        project(s.cam, on_fb, p, x, y);
        TW_EXPECT(luma(on_fb, x, y) * 10 < luma(off_fb, x, y) * 9);
    }
    // Open ground and the box's top see the whole sky: AO is exactly 1 there, so the pixel is
    // bit-identical. Includes points near the frame border, where samples fall off-screen.
    for (const Vec3 p : {Vec3{-4.0f, 0.0f, 2.0f}, Vec3{4.0f, 0.0f, 2.0f}, Vec3{0.0f, 0.0f, 3.0f},
                         Vec3{0.0f, 1.2f, 0.0f}, Vec3{-4.8f, 0.0f, 3.0f}}) {
        project(s.cam, on_fb, p, x, y);
        TW_EXPECT(x < on_fb.width() && y < on_fb.height());
        TW_EXPECT(color_at(on_fb, x, y) == color_at(off_fb, x, y));
    }
}

TW_TEST(ssao_deterministic_across_thread_counts) {
    // Odd size: the half-resolution planes have a partial last column/row and the frame a partial
    // last tile; AO reads depth across tile borders in both passes.
    ContactScene s;
    s.cam.position = {2.5f, 2.0f, 3.0f}; // close: discs span several tiles
    u64 hashes[3];
    const unsigned threads[3] = {1, 6, 11};
    for (int i = 0; i < 3; ++i) {
        JobSystem jobs(threads[i]);
        Pipeline pipeline(jobs);
        Framebuffer fb(203, 117);
        pipeline.render(s.instances, s.cam, s.lighting, fb);
        pipeline.render(s.instances, s.cam, s.lighting, fb); // warm buffers must not change it
        hashes[i] = hash_color(fb);
    }
    TW_EXPECT(hashes[0] == hashes[1]);
    TW_EXPECT(hashes[0] == hashes[2]);
}
