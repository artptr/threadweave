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

} // namespace

void Pipeline::render(std::span<const MeshInstance> instances, const Camera& camera, const Lighting& lighting,
                      Framebuffer& fb) {
    Stopwatch total;
    stats_ = {};

    const float aspect = float(fb.width()) / float(fb.height());
    const Mat4 view = look_at(camera.position, camera.target, camera.up);
    const Mat4 proj = perspective_reverse_z(camera.fovy_radians, aspect, camera.near_z);
    const Mat4 view_proj = proj * view;

    Stopwatch sw;
    transform(instances, view_proj);
    stats_.transform_ms = sw.elapsed_ms();

    sw.reset();
    setup_and_bin(instances, Viewport::make(fb.width(), fb.height()), fb.tiles_x(), fb.tile_count());
    stats_.setup_ms = sw.elapsed_ms();

    ShadeFrame shade;
    shade.lighting = lighting;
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

void Pipeline::transform(std::span<const MeshInstance> instances, const Mat4& view_proj) {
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

    for (usize i = 0; i < instances.size(); ++i) {
        const MeshInstance& inst = instances[i];
        const Mat4 mvp = view_proj * inst.model;
        const u32 base = ranges_[i].first_vertex;
        jobs_.parallel_for(inst.mesh->vertex_count(), kVertexGrain, [&](u32, u32 begin, u32 end) {
            transform_range(mvp, inst.model, *inst.mesh, begin, end, base, cx_.data(), cy_.data(), cz_.data(),
                            cw_.data(), wx_.data(), wy_.data(), wz_.data(), nx_.data(), ny_.data(), nz_.data());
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
