#include "render/shadow_cache.hpp"

#include "core/assert.hpp"
#include "jobs/job_system.hpp"
#include "render/mesh.hpp"
#include "render/pipeline.hpp"

#include <algorithm>
#include <cmath>

namespace tw {

namespace {

constexpr i32 kTile = i32(kTileSize);
constexpr u32 kMinGrain = 512;

TW_FORCEINLINE float min3(float a, float b, float c) { return std::min(a, std::min(b, c)); }
TW_FORCEINLINE float max3(float a, float b, float c) { return std::max(a, std::max(b, c)); }

const Mesh& caster_mesh(const MeshInstance& m, bool far) {
    if (far && m.shadow_mesh_far) return *m.shadow_mesh_far;
    return m.shadow_mesh ? *m.shadow_mesh : *m.mesh;
}

} // namespace

bool ShadowCache::set_casters(std::span<const MeshInstance> casters, u64 version, Vec3 right, Vec3 up,
                              Vec3 fwd) {
    const bool same_basis = right.x == right_.x && right.y == right_.y && right.z == right_.z && up.x == up_.x &&
                            up.y == up_.y && up.z == up_.z && fwd.x == fwd_.x && fwd.y == fwd_.y && fwd.z == fwd_.z;
    if (casters.data() == casters_data_ && casters.size() == casters_size_ && version == version_ && same_basis)
        return !casters_.empty();
    casters_data_ = casters.data();
    casters_size_ = casters.size();
    version_ = version;
    right_ = right;
    up_ = up;
    fwd_ = fwd;
    casters_.clear();
    mesh_bounds_.clear();
    d_min_ = 1e30f;
    d_max_ = -1e30f;
    auto bounds = [&](const Mesh& m) -> const std::pair<Vec3, Vec3>& {
        auto it = mesh_bounds_.find(&m);
        if (it != mesh_bounds_.end()) return it->second;
        Vec3 lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
        for (u32 v = 0; v < m.vertex_count(); ++v) {
            lo = {std::min(lo.x, m.px[v]), std::min(lo.y, m.py[v]), std::min(lo.z, m.pz[v])};
            hi = {std::max(hi.x, m.px[v]), std::max(hi.y, m.py[v]), std::max(hi.z, m.pz[v])};
        }
        return mesh_bounds_.emplace(&m, std::pair<Vec3, Vec3>{lo, hi}).first->second;
    };
    for (const MeshInstance& inst : casters) {
        Caster c{&inst, 1e30f, -1e30f, 1e30f, -1e30f};
        bool any = false;
        for (const bool far : {false, true}) {
            const Mesh& m = caster_mesh(inst, far);
            if (m.triangle_count() == 0) continue;
            const auto& [lo, hi] = bounds(m);
            for (u32 k = 0; k < 8; ++k) {
                const Vec3 p = transform_point(inst.model, {k & 1u ? hi.x : lo.x, k & 2u ? hi.y : lo.y,
                                                            k & 4u ? hi.z : lo.z});
                const float x = dot(p, right), y = dot(p, up), d = dot(p, fwd);
                c.x0 = std::min(c.x0, x);
                c.x1 = std::max(c.x1, x);
                c.y0 = std::min(c.y0, y);
                c.y1 = std::max(c.y1, y);
                d_min_ = std::min(d_min_, d);
                d_max_ = std::max(d_max_, d);
            }
            any = true;
        }
        if (any) casters_.push_back(c);
    }
    for (Cascade& cc : cascades_) std::fill(cc.key.begin(), cc.key.end(), kEmpty);
    return !casters_.empty();
}

usize ShadowCache::slot(const Cascade& cc, i32 gx, i32 gy) const {
    const i32 s = i32(cc.side);
    const i32 sx = ((gx % s) + s) % s, sy = ((gy % s) + s) % s;
    return usize(sy) * cc.side + usize(sx);
}

const float* ShadowCache::tile(u32 c, i32 gx, i32 gy) const {
    const Cascade& cc = cascades_[c];
    const usize s = slot(cc, gx, gy);
    TW_ASSERT(cc.key[s] == pack(gx, gy));
    return cc.depth.data() + s * kTilePixels;
}

u32 ShadowCache::update(u32 cascades, u32 res, const Window* win, float d_far, float inv_range, u32 far_from,
                        u32 prefetch) {
    TW_CHECK(cascades <= kMaxShadowCascades && res % kTileSize == 0);
    if (res != res_ || d_far != d_far_ || inv_range != inv_range_ || far_from != far_from_) {
        for (Cascade& cc : cascades_) std::fill(cc.key.begin(), cc.key.end(), kEmpty);
        res_ = res;
        d_far_ = d_far;
        inv_range_ = inv_range;
        far_from_ = far_from;
    }
    const i32 t = i32(res / kTileSize);
    u32 rendered = 0, budget = prefetch;
    std::vector<Pending>& pending = pending_; // a row or two of tiles, or a window after a jump
    for (u32 c = 0; c < cascades; ++c) {
        Cascade& cc = cascades_[c];
        const Window& w = win[c];
        const u32 side = u32(t) + 2;
        if (cc.side != side || cc.texel != w.texel) {
            cc.side = side;
            cc.texel = w.texel;
            cc.depth.resize(usize(side) * side * kTilePixels);
            cc.key.assign(usize(side) * side, kEmpty);
        }
        pending.clear();
        // Every window tile now; then the ring, as far as the budget goes.
        for (i32 gy = w.ty0; gy < w.ty0 + t; ++gy)
            for (i32 gx = w.tx0; gx < w.tx0 + t; ++gx)
                if (cc.key[slot(cc, gx, gy)] != pack(gx, gy)) pending.push_back({gx, gy});
        for (i32 gy = w.ty0 - 1; gy <= w.ty0 + t && budget > 0; ++gy)
            for (i32 gx = w.tx0 - 1; gx <= w.tx0 + t && budget > 0; ++gx) {
                const bool inside = gx >= w.tx0 && gx < w.tx0 + t && gy >= w.ty0 && gy < w.ty0 + t;
                if (inside || cc.key[slot(cc, gx, gy)] == pack(gx, gy)) continue;
                pending.push_back({gx, gy});
                --budget;
            }
        if (!pending.empty()) {
            render_tiles(c, w, pending, far_from);
            rendered += u32(pending.size());
        }
    }
    return rendered;
}

void ShadowCache::render_tiles(u32 c, const Window& w, std::span<const Pending> tiles, u32 far_from) {
    Cascade& cc = cascades_[c];
    // Origin: the pending tiles' first row and column. The viewport is the next power of two
    // over them, and texel coordinates relative to a whole-tile origin are exact (a power-of-two
    // scale of an integer difference), so the setups snap the same wherever the origin lies.
    i32 rx = tiles[0].gx, ry = tiles[0].gy, mx = rx, my = ry;
    for (const Pending& p : tiles) {
        rx = std::min(rx, p.gx);
        ry = std::min(ry, p.gy);
        mx = std::max(mx, p.gx);
        my = std::max(my, p.gy);
    }
    u32 vp_size = kTileSize;
    while (vp_size < u32(std::max(mx - rx, my - ry) + 1) * kTileSize) vp_size *= 2;
    const u32 vp_tiles = vp_size / kTileSize;
    const Viewport vp = Viewport::make(vp_size, vp_size);
    const float k = 2.0f / float(vp_size);
    const float ox = float(rx * kTile + i32(vp_size / 2)), oy = -float(ry * kTile + i32(vp_size / 2));
    const float inv_t = w.inv_texel, texel = w.texel;
    // Light-space rectangle of the pending tiles (y up: global texel y runs down).
    const float x0 = float(rx * kTile) * texel, x1 = float((mx + 1) * kTile) * texel;
    const float y0 = -float((my + 1) * kTile) * texel, y1 = -float(ry * kTile) * texel;

    tile_index_.assign(usize(vp_tiles) * vp_tiles, -1);
    for (usize i = 0; i < tiles.size(); ++i)
        tile_index_[usize(tiles[i].gy - ry) * vp_tiles + usize(tiles[i].gx - rx)] = i32(i);

    // Casters over the rectangle, and their meshes for this cascade.
    const bool far = c >= far_from;
    ranges_.clear();
    u32 vertices = 0, triangles = 0;
    for (u32 i = 0; i < casters_.size(); ++i) {
        const Caster& cs = casters_[i];
        if (cs.x1 < x0 || cs.x0 > x1 || cs.y1 < y0 || cs.y0 > y1) continue;
        const Mesh& m = caster_mesh(*cs.inst, far);
        if (m.triangle_count() == 0) continue;
        ranges_.push_back({&m, i, vertices, triangles, triangles + m.triangle_count()});
        vertices += m.vertex_count();
        triangles += m.triangle_count();
    }
    if (triangles == 0) {
        for (const Pending& p : tiles) {
            const usize s = slot(cc, p.gx, p.gy);
            std::fill_n(cc.depth.data() + s * kTilePixels, kTilePixels, 0.0f);
            cc.key[s] = pack(p.gx, p.gy);
        }
        return;
    }

    // Light space, per caster.
    lx_.resize(vertices);
    ly_.resize(vertices);
    ld_.resize(vertices);
    jobs_.parallel_for(u32(ranges_.size()), 1, [&](u32, u32 begin, u32 end) {
        for (u32 r = begin; r < end; ++r) {
            const Range& rg = ranges_[r];
            const Mesh& m = *rg.mesh;
            const Mat4& model = casters_[rg.instance].inst->model;
            for (u32 v = 0; v < m.vertex_count(); ++v) {
                const Vec3 p = transform_point(model, {m.px[v], m.py[v], m.pz[v]});
                lx_[rg.first_vertex + v] = right_.x * p.x + right_.y * p.y + right_.z * p.z;
                ly_[rg.first_vertex + v] = up_.x * p.x + up_.y * p.y + up_.z * p.z;
                ld_[rg.first_vertex + v] = fwd_.x * p.x + fwd_.y * p.y + fwd_.z * p.z;
            }
        }
    });

    // Setup and bin into the pending tiles, per triangle chunk.
    const u32 jobs = jobs_.thread_count() * 8;
    const u32 grain = std::max(kMinGrain, (triangles + jobs - 1) / jobs);
    const u32 chunks = JobSystem::chunk_count(triangles, grain);
    const usize n_tiles = tiles.size();
    if (setups_.size() < chunks) setups_.resize(chunks);
    if (bins_.size() < usize(chunks) * n_tiles) bins_.resize(usize(chunks) * n_tiles);
    const float d_far = d_far_, inv_range = inv_range_;
    jobs_.parallel_for(triangles, grain, [&](u32 chunk, u32 begin, u32 end) {
        AlignedArray<DepthSetup>& setups = setups_[chunk];
        setups.resize(0);
        std::vector<u32>* bins = &bins_[usize(chunk) * n_tiles];
        for (usize i = 0; i < n_tiles; ++i) bins[i].clear();
        usize r = 0;
        while (ranges_[r].end_triangle <= begin) ++r;
        DepthSetup clipped[kMaxClippedTriangles];
        for (u32 tri = begin; tri < end; ++tri) {
            while (ranges_[r].end_triangle <= tri) ++r;
            const Range& rg = ranges_[r];
            const u32* idx = rg.mesh->indices.data() + usize(tri - rg.first_triangle) * 3;
            // Vertices 1 and 2 swapped, like the frame's stand-ins: faces turned away from the
            // light become front faces and back-face culling keeps them.
            const u32 vi[3] = {rg.first_vertex + idx[0], rg.first_vertex + idx[2], rg.first_vertex + idx[1]};
            const float x[3] = {lx_[vi[0]], lx_[vi[1]], lx_[vi[2]]};
            const float y[3] = {ly_[vi[0]], ly_[vi[1]], ly_[vi[2]]};
            const float d[3] = {ld_[vi[0]], ld_[vi[1]], ld_[vi[2]]};
            const float facing = (x[1] - x[0]) * (y[2] - y[0]) - (y[1] - y[0]) * (x[2] - x[0]);
            if (!(facing > 0.0f)) continue;
            if (max3(x[0], x[1], x[2]) < x0 || min3(x[0], x[1], x[2]) > x1 || max3(y[0], y[1], y[2]) < y0 ||
                min3(y[0], y[1], y[2]) > y1)
                continue;
            ClipVertex v[3];
            for (int j = 0; j < 3; ++j)
                v[j] = {(x[j] * inv_t - ox) * k, (y[j] * inv_t - oy) * k, std::min((d_far - d[j]) * inv_range, 1.0f),
                        1.0f, {}};
            const int n = clip_and_setup_depth_ortho(v, vp, true, clipped);
            for (int s = 0; s < n; ++s) {
                const DepthSetup& ds = clipped[s];
                const i32 tx0 = ds.min_x / kTile, tx1 = ds.max_x / kTile;
                const i32 ty0 = ds.min_y / kTile, ty1 = ds.max_y / kTile;
                bool stored = false;
                for (i32 ty = ty0; ty <= ty1; ++ty)
                    for (i32 tx = tx0; tx <= tx1; ++tx) {
                        const i32 ti = tile_index_[usize(ty) * vp_tiles + usize(tx)];
                        if (ti < 0 || !triangle_may_cover(ds, tx * kTile, ty * kTile, kTile, 0)) continue;
                        if (!stored) {
                            const usize at = setups.size();
                            if (at == setups.capacity()) setups.reserve(2 * at + kMaxClippedTriangles);
                            setups.resize(at + 1);
                            setups[at] = ds;
                            stored = true;
                        }
                        bins[ti].push_back(u32(setups.size() - 1));
                    }
            }
        }
    });

    // Rasterize each pending tile into its slot, bins in chunk order (max depth: order
    // independent anyway).
    jobs_.parallel_for(u32(n_tiles), 1, [&](u32, u32 begin, u32 end) {
        for (u32 i = begin; i < end; ++i) {
            const Pending& p = tiles[i];
            const usize s = slot(cc, p.gx, p.gy);
            float* depth = cc.depth.data() + s * kTilePixels;
            std::fill_n(depth, kTilePixels, 0.0f);
            const i32 tx = (p.gx - rx) * kTile, ty = (p.gy - ry) * kTile;
            for (u32 ch = 0; ch < chunks; ++ch) {
                const DepthSetup* setups = setups_[ch].data();
                for (const u32 l : bins_[usize(ch) * n_tiles + i]) raster_depth_in_tile(setups[l], tx, ty, depth);
            }
            cc.key[s] = pack(p.gx, p.gy);
        }
    });
}

} // namespace tw
