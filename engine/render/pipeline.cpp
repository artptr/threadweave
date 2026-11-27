#include "render/pipeline.hpp"

#include "core/assert.hpp"
#include "core/timer.hpp"
#include "jobs/job_system.hpp"

#include <algorithm>

namespace tw {

namespace {

constexpr u32 kVertexGrain = 4096;
constexpr u32 kMinTriangleGrain = 512;

// Vertex transform over SoA streams. Plain fixed-shape loop with restrict pointers: the
// compiler turns this into SIMD on every target without intrinsics.
void transform_range(const Mat4& mvp, const Mat4& model, const Mesh& m, u32 begin, u32 end, u32 out_base,
                     float* TW_RESTRICT cx, float* TW_RESTRICT cy, float* TW_RESTRICT cz, float* TW_RESTRICT cw,
                     float* TW_RESTRICT wx, float* TW_RESTRICT wy, float* TW_RESTRICT wz, float* TW_RESTRICT nx,
                     float* TW_RESTRICT ny, float* TW_RESTRICT nz) {
    const float* TW_RESTRICT px = m.px.data();
    const float* TW_RESTRICT py = m.py.data();
    const float* TW_RESTRICT pz = m.pz.data();
    const float* TW_RESTRICT inx = m.nx.data();
    const float* TW_RESTRICT iny = m.ny.data();
    const float* TW_RESTRICT inz = m.nz.data();
    const Mat4 P = mvp, M = model; // local copies: no aliasing with outputs
    for (u32 i = begin; i < end; ++i) {
        const float x = px[i], y = py[i], z = pz[i];
        const u32 o = out_base + i;
        cx[o] = P.m[0][0] * x + P.m[1][0] * y + P.m[2][0] * z + P.m[3][0];
        cy[o] = P.m[0][1] * x + P.m[1][1] * y + P.m[2][1] * z + P.m[3][1];
        cz[o] = P.m[0][2] * x + P.m[1][2] * y + P.m[2][2] * z + P.m[3][2];
        cw[o] = P.m[0][3] * x + P.m[1][3] * y + P.m[2][3] * z + P.m[3][3];
        wx[o] = M.m[0][0] * x + M.m[1][0] * y + M.m[2][0] * z + M.m[3][0];
        wy[o] = M.m[0][1] * x + M.m[1][1] * y + M.m[2][1] * z + M.m[3][1];
        wz[o] = M.m[0][2] * x + M.m[1][2] * y + M.m[2][2] * z + M.m[3][2];
        const float a = inx[i], b = iny[i], c = inz[i];
        nx[o] = M.m[0][0] * a + M.m[1][0] * b + M.m[2][0] * c;
        ny[o] = M.m[0][1] * a + M.m[1][1] * b + M.m[2][1] * c;
        nz[o] = M.m[0][2] * a + M.m[1][2] * b + M.m[2][2] * c;
    }
}

// World -> light space (x, y across the shadow map, d along the light): three dot products per
// vertex over SoA streams, vectorizes like transform_range.
void light_space_range(Vec3 right, Vec3 up, Vec3 fwd, u32 begin, u32 end, const float* TW_RESTRICT wx,
                       const float* TW_RESTRICT wy, const float* TW_RESTRICT wz, float* TW_RESTRICT lx,
                       float* TW_RESTRICT ly, float* TW_RESTRICT ld) {
    for (u32 i = begin; i < end; ++i) {
        const float x = wx[i], y = wy[i], z = wz[i];
        lx[i] = right.x * x + right.y * y + right.z * z;
        ly[i] = up.x * x + up.y * y + up.z * z;
        ld[i] = fwd.x * x + fwd.y * y + fwd.z * z;
    }
}

TW_FORCEINLINE float min3(float a, float b, float c) {
    return std::min(a, std::min(b, c));
}
TW_FORCEINLINE float max3(float a, float b, float c) {
    return std::max(a, std::max(b, c));
}

} // namespace

void Pipeline::render(std::span<const MeshInstance> instances, const Camera& camera, const Lighting& lighting,
                      Framebuffer& fb) {
    Stopwatch total;
    stats_ = {};

    const float aspect = float(fb.width()) / float(fb.height());
    const Mat4 view = look_at(camera.position, camera.target, camera.up);
    const Mat4 proj = perspective_reverse_z(camera.fovy_radians, aspect, camera.near_z);
    const Mat4 view_proj = proj * view;

    const ShadowSettings& ss = lighting.shadow;
    TW_CHECK(ss.cascades <= kMaxShadowCascades);
    const bool shadows = ss.cascades > 0;
    shadow_.cascades = 0;
    if (shadows) fit_shadow_cascades(ss, lighting.key_dir, camera, aspect);

    Stopwatch sw;
    transform(instances, view_proj, shadows);
    stats_.transform_ms = sw.elapsed_ms();

    if (shadows) {
        sw.reset();
        shadow_setup_and_bin(instances);
        shadow_raster();
        stats_.shadow_ms = sw.elapsed_ms();
    }

    sw.reset();
    setup_and_bin(instances, Viewport::make(fb.width(), fb.height()), fb.tiles_x(), fb.tile_count());
    stats_.setup_ms = sw.elapsed_ms();

    ShadeFrame shade;
    shade.lighting = lighting;
    shade.shadow = shadow_;
    if (shade.lighting.materials.empty()) shade.lighting.materials = default_materials();
    TW_CHECK(lighting.point_count <= kMaxPointLights);
    shade.camera_pos = camera.position;
    shade.cam_forward = normalize(camera.target - camera.position);
    shade.cam_right = normalize(cross(shade.cam_forward, camera.up));
    shade.cam_up = cross(shade.cam_right, shade.cam_forward);
    shade.tan_half_fovy = std::tan(camera.fovy_radians * 0.5f);
    shade.aspect = aspect;
    shade.width = fb.width();
    shade.height = fb.height();

    sw.reset();
    raster_and_shade(fb, shade);
    stats_.raster_ms = sw.elapsed_ms();
    stats_.total_ms = total.elapsed_ms();
}

void Pipeline::transform(std::span<const MeshInstance> instances, const Mat4& view_proj, bool light_space) {
    ranges_.clear();
    u32 vertices = 0, triangles = 0;
    for (const MeshInstance& inst : instances) {
        TW_CHECK(inst.mesh != nullptr);
        ranges_.push_back({vertices, triangles, triangles + inst.mesh->triangle_count()});
        vertices += inst.mesh->vertex_count();
        triangles += inst.mesh->triangle_count();
    }
    stats_.triangles_in = triangles;

    for (AlignedArray<float>* s : {&cx_, &cy_, &cz_, &cw_, &wx_, &wy_, &wz_, &nx_, &ny_, &nz_})
        s->resize(vertices);
    if (light_space)
        for (AlignedArray<float>* s : {&lx_, &ly_, &ld_}) s->resize(vertices);

    for (usize i = 0; i < instances.size(); ++i) {
        const MeshInstance& inst = instances[i];
        const Mat4 mvp = view_proj * inst.model;
        const u32 base = ranges_[i].first_vertex;
        jobs_.parallel_for(inst.mesh->vertex_count(), kVertexGrain, [&](u32, u32 begin, u32 end) {
            transform_range(mvp, inst.model, *inst.mesh, begin, end, base, cx_.data(), cy_.data(), cz_.data(),
                            cw_.data(), wx_.data(), wy_.data(), wz_.data(), nx_.data(), ny_.data(),
                            nz_.data());
            if (light_space)
                light_space_range(shadow_.right, shadow_.up, shadow_.fwd, base + begin, base + end,
                                  wx_.data(), wy_.data(), wz_.data(), lx_.data(), ly_.data(), ld_.data());
        });
    }
}

void Pipeline::setup_and_bin(std::span<const MeshInstance> instances, const Viewport& vp, u32 tiles_x,
                             u32 tiles) {
    const u32 triangles = stats_.triangles_in;
    // Enough chunks to load-balance (several per thread), few enough that per-tile bin walking
    // stays cheap, and within the visibility-id encoding limit.
    u32 grain = std::max(kMinTriangleGrain, (triangles + jobs_.thread_count() * 8 - 1) / (jobs_.thread_count() * 8));
    grain = std::max(grain, (triangles + kTriIdMaxChunks - 1) / kTriIdMaxChunks);
    TW_CHECK(u64(grain) * kMaxClippedTriangles < (1u << kTriIdLocalBits));
    chunk_grain_ = grain;
    chunks_ = JobSystem::chunk_count(triangles, grain);
    stats_.setup_chunks = chunks_;

    if (chunk_setups_.size() < chunks_) chunk_setups_.resize(chunks_);
    if (bins_.size() < usize(chunks_) * tiles) bins_.resize(usize(chunks_) * tiles);
    chunk_ptrs_.resize(chunks_);

    jobs_.parallel_for(triangles, grain, [&](u32 chunk, u32 begin, u32 end) {
        std::vector<TriSetup>& setups = chunk_setups_[chunk];
        setups.clear();
        std::vector<u32>* bins = &bins_[usize(chunk) * tiles];
        for (u32 t = 0; t < tiles; ++t) bins[t].clear();

        // Locate the instance containing `begin`, then walk forward.
        usize inst = 0;
        while (ranges_[inst].end_triangle <= begin) ++inst;

        TriSetup clipped[kMaxClippedTriangles];
        for (u32 tri = begin; tri < end; ++tri) {
            while (ranges_[inst].end_triangle <= tri) ++inst;
            const MeshInstance& mi = instances[inst];
            const u32* idx = mi.mesh->indices.data() + usize(tri - ranges_[inst].first_triangle) * 3;
            const u32 base = ranges_[inst].first_vertex;

            ClipVertex v[3];
            for (int k = 0; k < 3; ++k) {
                const u32 i = base + idx[k];
                v[k] = {cx_[i], cy_[i], cz_[i], cw_[i], {nx_[i], ny_[i], nz_[i], wx_[i], wy_[i], wz_[i]}};
            }

            const int n = clip_and_setup(v, vp, true, mi.material, clipped);
            for (int s = 0; s < n; ++s) {
                const TriSetup& ts = clipped[s];
                const u32 local = static_cast<u32>(setups.size());
                setups.push_back(ts);
                const i32 tx0 = ts.min_x / i32(kTileSize), tx1 = ts.max_x / i32(kTileSize);
                const i32 ty0 = ts.min_y / i32(kTileSize), ty1 = ts.max_y / i32(kTileSize);
                const bool single = tx0 == tx1 && ty0 == ty1;
                for (i32 ty = ty0; ty <= ty1; ++ty)
                    for (i32 tx = tx0; tx <= tx1; ++tx) {
                        if (!single && !triangle_may_cover(ts, tx * i32(kTileSize), ty * i32(kTileSize),
                                                           i32(kTileSize)))
                            continue;
                        bins[usize(ty) * tiles_x + usize(tx)].push_back(local);
                    }
            }
        }
        chunk_ptrs_[chunk] = setups.data();
    });

    for (u32 c = 0; c < chunks_; ++c) stats_.triangles_setup += static_cast<u32>(chunk_setups_[c].size());
}

void Pipeline::fit_shadow_cascades(const ShadowSettings& ss, Vec3 key_dir, const Camera& camera,
                                   float aspect) {
    const u32 res = ss.resolution;
    TW_CHECK(res >= kTileSize && res % kTileSize == 0 && res <= 8192);

    // Light basis, built like look_at so that faces towards the light are CCW in map NDC.
    // Constant while the light is, which keeps the texel snapping below stable.
    ShadowFrame& sf = shadow_;
    sf.resolution = res;
    sf.fwd = -normalize(key_dir);
    const Vec3 up_hint = std::fabs(sf.fwd.y) > 0.99f ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 1.0f, 0.0f};
    sf.right = normalize(cross(sf.fwd, up_hint));
    sf.up = cross(sf.right, sf.fwd);

    // Each cascade covers the bounding sphere of one view-frustum slice [near, split]. The sphere's
    // radius depends only on the projection and the splits, so the map scale never changes as the
    // camera turns; its centre is snapped to whole texels so the texel grid stays fixed in the
    // world (no crawling shadow edges while the camera moves).
    const Vec3 view_dir = normalize(camera.target - camera.position);
    const float ty = std::tan(camera.fovy_radians * 0.5f), tx = ty * aspect;
    const float k2 = tx * tx + ty * ty; // squared slope of the frustum corner rays
    float near = camera.near_z;
    shadow_depth_.resize(usize(ss.cascades) * res * res);
    for (u32 i = 0; i < ss.cascades; ++i) {
        const float far = ss.splits[i];
        TW_CHECK(far > near);
        const float zc = std::min(0.5f * (far + near) * (1.0f + k2), far);
        const float r = std::sqrt(
            std::max(far * far * k2 + (far - zc) * (far - zc), near * near * k2 + (zc - near) * (zc - near)));
        const Vec3 centre = camera.position + view_dir * zc;
        const float texel = 2.0f * r / float(res);
        ShadowCascade& c = sf.cascade[i];
        c.cx = std::floor(dot(centre, sf.right) / texel) * texel;
        c.cy = std::floor(dot(centre, sf.up) / texel) * texel;
        c.inv_half_extent = 1.0f / r;
        const float cd = dot(centre, sf.fwd);
        c.d_far = cd + r;
        shadow_d_near_[i] = cd - r - ss.caster_reach;
        c.inv_range = 1.0f / (c.d_far - shadow_d_near_[i]);
        c.offset = ss.normal_offset * texel;
        c.bias = ss.depth_bias * texel * c.inv_range;
        c.depth = shadow_depth_.data() + usize(i) * res * res;
        near = far;
    }
    sf.cascades = ss.cascades;
}

void Pipeline::shadow_setup_and_bin(std::span<const MeshInstance> instances) {
    const u32 triangles = stats_.triangles_in;
    const u32 res = shadow_.resolution;
    const u32 tiles_x = res / kTileSize;
    const u32 per_cascade = tiles_x * tiles_x;
    const u32 cascades = shadow_.cascades;
    const u32 tiles = per_cascade * cascades;
    shadow_tiles_per_cascade_ = per_cascade;

    const u32 grain =
        std::max(kMinTriangleGrain, (triangles + jobs_.thread_count() * 8 - 1) / (jobs_.thread_count() * 8));
    shadow_chunks_ = JobSystem::chunk_count(triangles, grain);
    if (shadow_setups_.size() < shadow_chunks_) shadow_setups_.resize(shadow_chunks_);
    if (shadow_bins_.size() < usize(shadow_chunks_) * tiles)
        shadow_bins_.resize(usize(shadow_chunks_) * tiles);
    shadow_ptrs_.resize(shadow_chunks_);

    // Map-space parameters per cascade, as locals (read for every triangle).
    float cx[kMaxShadowCascades], cy[kMaxShadowCascades], half[kMaxShadowCascades];
    float inv_half[kMaxShadowCascades], d_far[kMaxShadowCascades], inv_range[kMaxShadowCascades];
    for (u32 c = 0; c < cascades; ++c) {
        const ShadowCascade& sc = shadow_.cascade[c];
        cx[c] = sc.cx;
        cy[c] = sc.cy;
        inv_half[c] = sc.inv_half_extent;
        half[c] = 1.0f / sc.inv_half_extent;
        d_far[c] = sc.d_far;
        inv_range[c] = sc.inv_range;
    }
    const Viewport vp = Viewport::make(res, res);

    jobs_.parallel_for(triangles, grain, [&](u32 chunk, u32 begin, u32 end) {
        std::vector<DepthSetup>& setups = shadow_setups_[chunk];
        setups.clear();
        std::vector<u32>* bins = &shadow_bins_[usize(chunk) * tiles];
        for (u32 t = 0; t < tiles; ++t) bins[t].clear();

        usize inst = 0;
        while (ranges_[inst].end_triangle <= begin) ++inst;

        DepthSetup clipped[kMaxClippedTriangles];
        for (u32 tri = begin; tri < end; ++tri) {
            while (ranges_[inst].end_triangle <= tri) ++inst;
            const u32* idx =
                instances[inst].mesh->indices.data() + usize(tri - ranges_[inst].first_triangle) * 3;
            const u32 base = ranges_[inst].first_vertex;
            // Vertices 1 and 2 swapped: faces turned away from the light become "front" faces,
            // so back-face culling keeps exactly the faces turned away from the light.
            const u32 vi[3] = {base + idx[0], base + idx[2], base + idx[1]};
            const float x[3] = {lx_[vi[0]], lx_[vi[1]], lx_[vi[2]]};
            const float y[3] = {ly_[vi[0]], ly_[vi[1]], ly_[vi[2]]};
            const float d[3] = {ld_[vi[0]], ld_[vi[1]], ld_[vi[2]]};
            const float x0 = min3(x[0], x[1], x[2]), x1 = max3(x[0], x[1], x[2]);
            const float y0 = min3(y[0], y[1], y[2]), y1 = max3(y[0], y[1], y[2]);
            const float d0 = min3(d[0], d[1], d[2]);
            // Orthographic light: facing is the same in every cascade (they only scale and shift
            // light space), so cull here once instead of after a full setup per cascade. Kept:
            // CCW in light space after the swap above, like the setup's own test.
            const float facing = (x[1] - x[0]) * (y[2] - y[0]) - (y[1] - y[0]) * (x[2] - x[0]);
            if (!(facing > 0.0f)) continue;

            for (u32 c = 0; c < cascades; ++c) {
                if (x1 < cx[c] - half[c] || x0 > cx[c] + half[c] || y1 < cy[c] - half[c] ||
                    y0 > cy[c] + half[c] || d0 > d_far[c])
                    continue;
                // Orthographic, w = 1. Depth is clamped at the near end ("pancaking"): casters
                // between the light and the cascade still occlude everything behind them.
                ClipVertex v[3];
                for (int k = 0; k < 3; ++k)
                    v[k] = {(x[k] - cx[c]) * inv_half[c],
                            (y[k] - cy[c]) * inv_half[c],
                            std::min((d_far[c] - d[k]) * inv_range[c], 1.0f),
                            1.0f,
                            {}};
                const int n = clip_and_setup_depth(v, vp, true, clipped);
                for (int s = 0; s < n; ++s) {
                    const DepthSetup& ts = clipped[s];
                    const u32 local = static_cast<u32>(setups.size());
                    setups.push_back(ts);
                    std::vector<u32>* cbins = bins + usize(c) * per_cascade;
                    const i32 tx0 = ts.min_x / i32(kTileSize), tx1 = ts.max_x / i32(kTileSize);
                    const i32 ty0 = ts.min_y / i32(kTileSize), ty1 = ts.max_y / i32(kTileSize);
                    const bool single = tx0 == tx1 && ty0 == ty1;
                    for (i32 ty = ty0; ty <= ty1; ++ty)
                        for (i32 tx = tx0; tx <= tx1; ++tx) {
                            if (!single && !triangle_may_cover(ts, tx * i32(kTileSize), ty * i32(kTileSize),
                                                               i32(kTileSize)))
                                continue;
                            cbins[usize(ty) * tiles_x + usize(tx)].push_back(local);
                        }
                }
            }
        }
        shadow_ptrs_[chunk] = setups.data();
    });

    for (u32 c = 0; c < shadow_chunks_; ++c)
        stats_.shadow_triangles += static_cast<u32>(shadow_setups_[c].size());
}

void Pipeline::shadow_raster() {
    const u32 per_cascade = shadow_tiles_per_cascade_;
    const u32 tiles = per_cascade * shadow_.cascades;
    const u32 tiles_x = shadow_.resolution / kTileSize;
    // Depth-only max is order independent, but bins are still walked in chunk order.
    jobs_.parallel_for(tiles, 1, [&](u32, u32 tile, u32) {
        const u32 local = tile % per_cascade;
        const i32 x0 = i32(local % tiles_x * kTileSize);
        const i32 y0 = i32(local / tiles_x * kTileSize);
        float* depth = shadow_depth_.data() + usize(tile) * kTilePixels;
        std::fill_n(depth, kTilePixels, 0.0f);
        for (u32 c = 0; c < shadow_chunks_; ++c) {
            const DepthSetup* setups = shadow_ptrs_[c];
            for (const u32 l : shadow_bins_[usize(c) * tiles + tile])
                raster_depth_in_tile(setups[l], x0, y0, depth);
        }
    });
}

void Pipeline::raster_and_shade(Framebuffer& fb, const ShadeFrame& shade) {
    const u32 tiles_x = fb.tiles_x();
    const u32 tiles = fb.tile_count();
    const u32 stride = fb.stride();
    u32* color = fb.color();
    tile_cpu_ms_.resize(usize(tiles) * 2);
    double* tile_cpu_ms = tile_cpu_ms_.data();

    jobs_.parallel_for(tiles, 1, [&](u32, u32 tile, u32) {
        const i32 x0 = i32(tile % tiles_x * kTileSize);
        const i32 y0 = i32(tile / tiles_x * kTileSize);
        float* depth = fb.tile_depth(tile); // block-linear, kTilePixels contiguous
        u32* vis = fb.tile_visibility(tile);
        Stopwatch sw;

        std::fill_n(depth, kTilePixels, 0.0f);
        std::fill_n(vis, kTilePixels, kNoTriangle);

        for (u32 c = 0; c < chunks_; ++c) {
            const std::vector<u32>& bin = bins_[usize(c) * tiles + tile];
            const TriSetup* setups = chunk_ptrs_[c];
            for (const u32 local : bin)
                raster_triangle_in_tile(setups[local], make_tri_id(c, local), x0, y0, depth, vis);
        }
        tile_cpu_ms[usize(tile) * 2] = sw.elapsed_ms();
        sw.reset();

        shade_tile(shade, chunk_ptrs_.data(), vis, color, stride, x0, y0);
        tile_cpu_ms[usize(tile) * 2 + 1] = sw.elapsed_ms();
    });

    for (u32 t = 0; t < tiles; ++t) {
        stats_.raster_cpu_ms += tile_cpu_ms[usize(t) * 2];
        stats_.shade_cpu_ms += tile_cpu_ms[usize(t) * 2 + 1];
    }
}

} // namespace tw
