#include "demo/impostor_bake.hpp"

#include "core/assert.hpp"
#include "jobs/job_system.hpp"
#include "render/framebuffer.hpp"

#include <cmath>
#include <vector>

namespace tw::demo {

FrameRect bake_frame_rect(u32 index, u32 atlas_width, u32 atlas_height, const BakeSettings& s) {
    const u32 col = index % s.columns, row = index / s.columns;
    const float w = float(atlas_width), h = float(atlas_height);
    return {float(col * s.frame_width) / w, float(row * s.frame_height) / h, float((col + 1) * s.frame_width) / w,
            float((row + 1) * s.frame_height) / h};
}

Texture bake_atlas(std::span<const MeshInstance> instances, std::span<const MaterialDesc> materials,
                   std::span<const Texture> textures, std::span<const BakeView> views, u32 atlas_width,
                   u32 atlas_height, const BakeSettings& s) {
    TW_CHECK(s.columns > 0 && s.supersample > 0);
    const u32 rows = (u32(views.size()) + s.columns - 1) / s.columns;
    TW_CHECK(s.columns * s.frame_width <= atlas_width && rows * s.frame_height <= atlas_height);

    const usize n = usize(atlas_width) * atlas_height;
    std::vector<float> r(n, 0.0f), g(n, 0.0f), b(n, 0.0f), a(n, 0.0f), nx(n, 0.0f), ny(n, 0.0f), nz(n, 1.0f);

    const u32 fw = s.frame_width * s.supersample, fh = s.frame_height * s.supersample;
    Framebuffer fb(fw, fh, kMaxSamples);
    const usize fn = usize(fw) * fh;
    std::vector<float> planes[7];
    for (std::vector<float>& p : planes) p.resize(fn);
    CapturePlanes cp;
    for (int c = 0; c < 3; ++c) {
        cp.albedo[c] = planes[c].data();
        cp.normal[c] = planes[3 + c].data();
    }
    cp.coverage = planes[6].data();
    cp.stride = fw;

    JobSystem jobs(s.threads);
    Pipeline pipeline(jobs);
    Lighting lighting;
    lighting.materials = materials;
    lighting.textures = textures;

    for (u32 k = 0; k < views.size(); ++k) {
        const BakeView& view = views[k];
        const Vec3 fwd = normalize(view.forward);
        const Vec3 right = normalize(cross(fwd, view.up));
        const Vec3 up = cross(right, fwd);
        // Far away and narrow: perspective changes the scale by under 0.3% across the geometry.
        const float dist = 400.0f * std::max(view.half_height, 0.1f);
        Camera cam;
        cam.position = view.centre - fwd * dist;
        cam.target = view.centre;
        cam.up = up;
        cam.fovy_radians = 2.0f * std::atan(view.half_height / dist);
        cam.near_z = 0.5f * dist;
        pipeline.capture(instances, cam, lighting, fb, cp);

        // Downsample supersample^2 pixels per texel: coverage averaged, albedo and normal weighted
        // by it. Normals into the picture's tangent frame (x right, y down, z towards the eye).
        const u32 col = k % s.columns, row = k / s.columns;
        const u32 ss = s.supersample;
        for (u32 ty = 0; ty < s.frame_height; ++ty)
            for (u32 tx = 0; tx < s.frame_width; ++tx) {
                float cov = 0, ar = 0, ag = 0, ab = 0;
                Vec3 nsum{};
                for (u32 sy = 0; sy < ss; ++sy)
                    for (u32 sx = 0; sx < ss; ++sx) {
                        const usize i = usize(ty * ss + sy) * fw + (tx * ss + sx);
                        const float c = planes[6][i];
                        cov += c;
                        ar += planes[0][i] * c;
                        ag += planes[1][i] * c;
                        ab += planes[2][i] * c;
                        nsum += Vec3{planes[3][i], planes[4][i], planes[5][i]} * c;
                    }
                const usize o = usize(row * s.frame_height + ty) * atlas_width + (col * s.frame_width + tx);
                const float inv = cov > 0.0f ? 1.0f / cov : 0.0f;
                r[o] = ar * inv;
                g[o] = ag * inv;
                b[o] = ab * inv;
                a[o] = cov / float(ss * ss);
                const Vec3 nw = normalize(nsum);
                if (cov > 0.0f) {
                    nx[o] = dot(nw, right);
                    ny[o] = -dot(nw, up);
                    nz[o] = -dot(nw, fwd);
                }
            }
    }

    TextureSource src;
    src.width = atlas_width;
    src.height = atlas_height;
    src.r = r.data();
    src.g = g.data();
    src.b = b.data();
    src.a = a.data();
    src.nx = nx.data();
    src.ny = ny.data();
    src.nz = nz.data();
    return Texture::build(src, s.alpha_cutoff);
}

} // namespace tw::demo
