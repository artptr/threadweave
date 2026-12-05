#include "render/pipeline.hpp"

#include "core/assert.hpp"
#include "core/timer.hpp"
#include "jobs/job_system.hpp"
#include "render/sea.hpp"
#include "render/shafts.hpp"

#include <algorithm>

namespace tw {

namespace {

constexpr u32 kVertexGrain = 4096;
constexpr u32 kNoSlot = 0xFFFFFFFFu;
// Per-tile CPU times: raster, shade, AO, shafts.
constexpr u32 kTileTimes = 4;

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

// transform_range for a sea surface: each vertex keeps its world x, z and is put at the sea's
// height there (sea_height, leaving out waves shorter than the mesh resolves at its distance from
// the eye); its normal is up (kSea shades with the sea's own normals).
void transform_sea_range(const Mat4& view_proj, const Mat4& model, const Mesh& m, u32 begin, u32 end,
                         u32 out_base, const SeaModel& sea, float time, Vec3 eye, float* TW_RESTRICT cx,
                         float* TW_RESTRICT cy, float* TW_RESTRICT cz, float* TW_RESTRICT cw,
                         float* TW_RESTRICT wx, float* TW_RESTRICT wy, float* TW_RESTRICT wz,
                         float* TW_RESTRICT nx, float* TW_RESTRICT ny, float* TW_RESTRICT nz) {
    const Mat4 P = view_proj, M = model;
    for (u32 i = begin; i < end; ++i) {
        const float px = m.px[i], py = m.py[i], pz = m.pz[i];
        const float x = M.m[0][0] * px + M.m[1][0] * py + M.m[2][0] * pz + M.m[3][0];
        const float z = M.m[0][2] * px + M.m[1][2] * py + M.m[2][2] * pz + M.m[3][2];
        const float dx = x - eye.x, dy = sea.level - eye.y, dz = z - eye.z;
        const float footprint = std::sqrt(dx * dx + dy * dy + dz * dz) * sea.mesh_spacing;
        const float y = sea_height(sea, x, z, time, footprint);
        const u32 o = out_base + i;
        cx[o] = P.m[0][0] * x + P.m[1][0] * y + P.m[2][0] * z + P.m[3][0];
        cy[o] = P.m[0][1] * x + P.m[1][1] * y + P.m[2][1] * z + P.m[3][1];
        cz[o] = P.m[0][2] * x + P.m[1][2] * y + P.m[2][2] * z + P.m[3][2];
        cw[o] = P.m[0][3] * x + P.m[1][3] * y + P.m[2][3] * z + P.m[3][3];
        wx[o] = x;
        wy[o] = y;
        wz[o] = z;
        nx[o] = 0.0f;
        ny[o] = 1.0f;
        nz[o] = 0.0f;
    }
}

// transform_range for ground that moves (MeshInstance::height_field): each vertex keeps its
// world x, z and takes the field's height and slope there.
void transform_ground_range(const Mat4& view_proj, const Mat4& model, const Mesh& m, u32 begin, u32 end,
                            u32 out_base, const HeightField& hf, float spacing, Vec3 eye,
                            float* TW_RESTRICT cx, float* TW_RESTRICT cy, float* TW_RESTRICT cz,
                            float* TW_RESTRICT cw, float* TW_RESTRICT wx, float* TW_RESTRICT wy,
                            float* TW_RESTRICT wz, float* TW_RESTRICT nx, float* TW_RESTRICT ny,
                            float* TW_RESTRICT nz) {
    const Mat4 P = view_proj, M = model;
    for (u32 i = begin; i < end; ++i) {
        const float px = m.px[i], py = m.py[i], pz = m.pz[i];
        const float x = M.m[0][0] * px + M.m[1][0] * py + M.m[2][0] * pz + M.m[3][0];
        const float z = M.m[0][2] * px + M.m[1][2] * py + M.m[2][2] * pz + M.m[3][2];
        const float dx = x - eye.x, dz = z - eye.z;
        float gx, gz;
        const float y = hf.sample(x, z, std::sqrt(dx * dx + dz * dz) * spacing, gx, gz);
        const u32 o = out_base + i;
        cx[o] = P.m[0][0] * x + P.m[1][0] * y + P.m[2][0] * z + P.m[3][0];
        cy[o] = P.m[0][1] * x + P.m[1][1] * y + P.m[2][1] * z + P.m[3][1];
        cz[o] = P.m[0][2] * x + P.m[1][2] * y + P.m[2][2] * z + P.m[3][2];
        cw[o] = P.m[0][3] * x + P.m[1][3] * y + P.m[2][3] * z + P.m[3][3];
        wx[o] = x;
        wy[o] = y;
        wz[o] = z;
        const float inv = 1.0f / std::sqrt(gx * gx + 1.0f + gz * gz);
        nx[o] = -gx * inv;
        ny[o] = inv;
        nz[o] = -gz * inv;
    }
}

// Outcodes of clip-space vertices [begin, end) into `oc`: bit p set when the vertex is outside
// frustum plane p, with exactly the comparisons of clip_and_setup's trivial reject (near, +-x,
// +-y; NaN is never outside). A triangle whose three codes share a bit is trivially rejected there.
// Returns their AND: a bit left set means every vertex is outside that plane.
u32 vertex_outcodes(u32 begin, u32 end, const float* TW_RESTRICT cx, const float* TW_RESTRICT cy,
                    const float* TW_RESTRICT cz, const float* TW_RESTRICT cw, u8* TW_RESTRICT oc) {
    u32 all = 0x1Fu;
    for (u32 i = begin; i < end; ++i) {
        const float x = cx[i], y = cy[i], z = cz[i], w = cw[i];
        const u32 code = (z > w ? 1u : 0u) | (x > w ? 2u : 0u) | (x < -w ? 4u : 0u) | (y > w ? 8u : 0u) |
                         (y < -w ? 16u : 0u);
        oc[i] = u8(code);
        all &= code;
    }
    return all;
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

// Appends setup index `local` to the bins of the tiles (of a map `tiles_x` tiles wide) that the
// triangle's bounding box touches and its edges may cover.
TW_FORCEINLINE void bin_setup(const DepthSetup& ts, u32 local, std::vector<u32>* bins, u32 tiles_x,
                              i32 sample_margin) {
    const i32 tx0 = ts.min_x / i32(kTileSize), tx1 = ts.max_x / i32(kTileSize);
    const i32 ty0 = ts.min_y / i32(kTileSize), ty1 = ts.max_y / i32(kTileSize);
    const bool single = tx0 == tx1 && ty0 == ty1;
    for (i32 ty = ty0; ty <= ty1; ++ty)
        for (i32 tx = tx0; tx <= tx1; ++tx) {
            if (!single && !triangle_may_cover(ts, tx * i32(kTileSize), ty * i32(kTileSize), i32(kTileSize),
                                               sample_margin))
                continue;
            bins[usize(ty) * tiles_x + usize(tx)].push_back(local);
        }
}

// Texture coordinates on a flat triangle as an affine function of world position:
// u = dot(gu, p) + u0, v = dot(gv, p) + v0, with gu, gv in the triangle's plane (the gradients of
// u and v along it). Clipping keeps positions on the triangle, so the map holds for its pieces.
struct CardMap {
    Vec3 gu, gv;
    float u0, v0;
};

CardMap card_map(const Vec3 p[3], float u0, float u1, float u2, float v0, float v1, float v2) {
    const Vec3 e1 = p[1] - p[0], e2 = p[2] - p[0];
    const float g11 = dot(e1, e1), g12 = dot(e1, e2), g22 = dot(e2, e2);
    const float det = g11 * g22 - g12 * g12;
    CardMap m{};
    if (!(det > 1e-20f)) { // degenerate: constant coordinates
        m.u0 = u0;
        m.v0 = v0;
        return m;
    }
    const float inv = 1.0f / det;
    auto grad = [&](float d1, float d2) {
        return e1 * ((g22 * d1 - g12 * d2) * inv) + e2 * ((g11 * d2 - g12 * d1) * inv);
    };
    m.gu = grad(u1 - u0, u2 - u0);
    m.gv = grad(v1 - v0, v2 - v0);
    m.u0 = u0 - dot(m.gu, p[0]);
    m.v0 = v0 - dot(m.gv, p[0]);
    return m;
}

// The screen planes of u/w and v/w: the same linear combination of the setup's planes of world
// position / w and 1 / w as the map is of position and 1.
CardSetup card_setup(const TriSetup& t, const CardMap& m) {
    CardSetup c;
    for (int k = 0; k < 3; ++k) {
        c.u_w[k] = m.gu.x * t.attr[3][k] + m.gu.y * t.attr[4][k] + m.gu.z * t.attr[5][k] + m.u0 * t.inv_w[k];
        c.v_w[k] = m.gv.x * t.attr[3][k] + m.gv.y * t.attr[4][k] + m.gv.z * t.attr[5][k] + m.v0 * t.inv_w[k];
    }
    c.tu = normalize(m.gu);
    c.tv = normalize(m.gv);
    return c;
}

} // namespace

void Pipeline::render(std::span<const MeshInstance> instances, const Camera& camera, const Lighting& lighting,
                      Framebuffer& fb, std::span<const MeshInstance> static_casters) {
    Stopwatch total;
    stats_ = {};

    const float aspect = float(fb.width()) / float(fb.height());
    const Mat4 view = look_at(camera.position, camera.target, camera.up);
    const Mat4 proj = perspective_reverse_z(camera.fovy_radians, aspect, camera.near_z);
    const Mat4 view_proj = proj * view;

    const ShadowSettings& ss = lighting.shadow;
    TW_CHECK(ss.cascades <= kMaxShadowCascades);
    TW_CHECK(lighting.point_count <= kMaxPointLights);
    shadow_.cascades = 0;
    shadow_.transmit_slot = nullptr;
    shadow_.transmit = nullptr;
    caching_ = false;
    if (ss.cascades > 0) fit_shadow_cascades(ss, lighting.key_dir, camera, aspect, static_casters);
    layout_shadow_maps(ss, lighting);
    const bool shadows = shadow_tiles_ > 0;

    const std::span<const MaterialDesc> materials =
        lighting.materials.empty() ? default_materials() : lighting.materials;
    for (const MaterialDesc& m : materials) {
        TW_CHECK(m.texture < i32(lighting.textures.size()));
        TW_CHECK(!m.cutout || (m.texture >= 0 && !is_transparent(m)));
    }
    Stopwatch sw;
    transform(instances, materials, view_proj, ss.transmit && shadow_.cascades > 0, lighting,
              camera.position);
    stats_.transform_ms = sw.elapsed_ms();

    if (shadows) {
        sw.reset();
        if (caching_) {
            update_shadow_cache(ss);
            stats_.shadow_cache_ms = sw.elapsed_ms();
        }
        shadow_setup_and_bin(lighting);
        assign_transmit_slots();
        shadow_raster(materials, normalize(lighting.key_dir));
        stats_.shadow_ms = sw.elapsed_ms();
    }

    sw.reset();
    setup_and_bin(Viewport::make(fb.width(), fb.height(), fb.samples()), fb.tiles_x(), fb.tile_count());
    stats_.setup_ms = sw.elapsed_ms();

    ShadeFrame shade;
    shade.lighting = lighting;
    shade.lighting.materials = materials;
    shade.shadow = shadow_;
    shade.camera_pos = camera.position;
    shade.cam_forward = normalize(camera.target - camera.position);
    shade.cam_right = normalize(cross(shade.cam_forward, camera.up));
    shade.cam_up = cross(shade.cam_right, shade.cam_forward);
    shade.chunk_cards = any_textured_ ? card_ptrs_.data() : nullptr;
    shade.capture = capture_;
    shade.tan_half_fovy = std::tan(camera.fovy_radians * 0.5f);
    shade.aspect = aspect;
    shade.near_z = camera.near_z;
    shade.width = fb.width();
    shade.height = fb.height();

    if (lighting.bloom.intensity > 0.0f || !lighting.grade.neutral()) fb.enable_hdr();
    sw.reset();
    raster_and_shade(fb, shade);
    stats_.raster_ms = sw.elapsed_ms();
    if (fb.hdr_enabled()) {
        sw.reset();
        post_process(fb, lighting);
        stats_.post_ms = sw.elapsed_ms();
    }
    stats_.total_ms = total.elapsed_ms();
}

void Pipeline::capture(std::span<const MeshInstance> instances, const Camera& camera, const Lighting& lighting,
                       Framebuffer& fb, const CapturePlanes& out) {
    Lighting plain;
    plain.materials = lighting.materials;
    plain.textures = lighting.textures;
    plain.fog_density = 0.0f;
    plain.fog_height_falloff = 0.0f;
    capture_ = &out;
    render(instances, camera, plain, fb);
    capture_ = nullptr;
}

void Pipeline::transform(std::span<const MeshInstance> instances, std::span<const MaterialDesc> materials,
                         const Mat4& view_proj, bool transmit, const Lighting& lighting, Vec3 eye) {
    const bool light_space = shadow_.cascades > 0;
    ranges_.clear();
    any_transparent_ = false;
    any_textured_ = false;
    any_cutout_ = false;
    any_transmit_ = false;
    u32 vertices = 0, triangles = 0;
    auto add_range = [&](const Mesh* mesh, u32 instance, bool casts, bool transparent, bool cull,
                         bool transmits, bool textured) {
        TW_CHECK(!textured || mesh->has_uv() || mesh->vertex_count() == 0);
        ranges_.push_back({vertices, triangles, triangles + mesh->triangle_count(), mesh, instance,
                           instances[instance].material, casts, transparent, cull, transmits, textured});
        vertices += mesh->vertex_count();
        triangles += mesh->triangle_count();
    };
    for (u32 i = 0; i < instances.size(); ++i) {
        const MeshInstance& inst = instances[i];
        TW_CHECK(inst.mesh != nullptr);
        TW_CHECK(inst.material < materials.size());
        const MaterialDesc& m = materials[inst.material];
        const bool transparent = is_transparent(m);
        any_transparent_ |= transparent;
        // Coloured shadows: a transparent instance without a proxy filters the sun instead.
        const bool transmits =
            transmit && transparent && m.blend != Blend::kAdditive && inst.casts_shadow && !inst.shadow_mesh;
        any_transmit_ |= transmits;
        any_textured_ |= m.texture >= 0 && inst.mesh->triangle_count() > 0;
        any_cutout_ |= m.cutout && inst.mesh->triangle_count() > 0;
        add_range(inst.mesh, i, inst.casts_shadow && !inst.shadow_mesh && !transparent, transparent,
                  !m.two_sided, transmits, m.texture >= 0);
        ranges_.back().sun = !(caching_ && inst.sun_cached);
        TW_CHECK(!inst.sea_surface || lighting.sea != nullptr);
        ranges_.back().sea = inst.sea_surface;
        ranges_.back().ground = inst.height_field;
    }
    stats_.triangles_in = triangles; // the main view draws only these; proxies follow
    if (shadow_tiles_ > 0)
        for (u32 i = 0; i < instances.size(); ++i)
            if (instances[i].shadow_mesh && instances[i].casts_shadow) {
                add_range(instances[i].shadow_mesh, i, true, false, true, false, false);
                ranges_.back().sun = !(caching_ && instances[i].sun_cached);
            }
    shadow_triangles_in_ = triangles;

    for (AlignedArray<float>* s : {&cx_, &cy_, &cz_, &cw_, &wx_, &wy_, &wz_, &nx_, &ny_, &nz_})
        s->resize(vertices);
    outcode_.resize(vertices);
    if (light_space)
        for (AlignedArray<float>* s : {&lx_, &ly_, &ld_}) s->resize(vertices);

    // One parallel_for for all ranges: they are cut into segments of at most kVertexGrain vertices,
    // and consecutive segments packed into pieces of at most kVertexGrain (scenes such as `tree`
    // have thousands of small ranges, and a parallel_for per range cost more than its work). The
    // partition depends only on the vertex counts, and every vertex gets the same math as before.
    range_mvp_.resize(ranges_.size());
    segments_.clear();
    piece_first_.clear();
    u32 piece_fill = kVertexGrain; // a full piece: the first segment starts a new one
    for (u32 r = 0; r < ranges_.size(); ++r) {
        range_mvp_[r] = view_proj * instances[ranges_[r].instance].model;
        const u32 count = ranges_[r].mesh->vertex_count();
        for (u32 b = 0; b < count; b += kVertexGrain) {
            const u32 e = std::min(count, b + kVertexGrain);
            if (piece_fill + (e - b) > kVertexGrain) {
                piece_first_.push_back(u32(segments_.size()));
                piece_fill = 0;
            }
            segments_.push_back({r, b, e, 0});
            piece_fill += e - b;
        }
    }
    const u32 pieces = u32(piece_first_.size());
    piece_first_.push_back(u32(segments_.size()));
    const usize main_ranges = instances.size(); // shadow proxies are never set up in the view
    jobs_.parallel_for(pieces, 1, [&](u32, u32 begin, u32 end) {
        for (u32 p = begin; p < end; ++p)
            for (u32 si = piece_first_[p]; si < piece_first_[p + 1]; ++si) {
                TransformSegment& seg = segments_[si];
                const InstanceRange& range = ranges_[seg.range];
                const u32 base = range.first_vertex;
                if (range.ground)
                    transform_ground_range(view_proj, instances[range.instance].model, *range.mesh, seg.begin,
                                           seg.end, base, *range.ground,
                                           instances[range.instance].height_spacing, eye, cx_.data(),
                                           cy_.data(), cz_.data(), cw_.data(), wx_.data(), wy_.data(),
                                           wz_.data(), nx_.data(), ny_.data(), nz_.data());
                else if (range.sea)
                    transform_sea_range(view_proj, instances[range.instance].model, *range.mesh, seg.begin,
                                        seg.end, base, *lighting.sea, lighting.time, eye, cx_.data(),
                                        cy_.data(), cz_.data(), cw_.data(), wx_.data(), wy_.data(),
                                        wz_.data(), nx_.data(), ny_.data(), nz_.data());
                else
                    transform_range(range_mvp_[seg.range], instances[range.instance].model, *range.mesh,
                                    seg.begin, seg.end, base, cx_.data(), cy_.data(), cz_.data(), cw_.data(),
                                    wx_.data(), wy_.data(), wz_.data(), nx_.data(), ny_.data(), nz_.data());
                if (seg.range < main_ranges)
                    seg.outcodes = vertex_outcodes(base + seg.begin, base + seg.end, cx_.data(), cy_.data(),
                                                   cz_.data(), cw_.data(), outcode_.data());
                // Only casting ranges are read by the shadow setup.
                if (light_space && ((range.casts && range.sun) || range.transmits))
                    light_space_range(shadow_.right, shadow_.up, shadow_.fwd, base + seg.begin,
                                      base + seg.end, wx_.data(), wy_.data(), wz_.data(), lx_.data(),
                                      ly_.data(), ld_.data());
            }
    });
    // A range is off screen when its vertices all share an outside plane: AND over its segments
    // (in order; AND does not depend on it anyway). A range without vertices has no segments.
    for (usize si = 0; si < segments_.size();) {
        const u32 r = segments_[si].range;
        u32 all = ~0u;
        for (; si < segments_.size() && segments_[si].range == r; ++si) all &= segments_[si].outcodes;
        if (r < main_ranges) ranges_[r].offscreen = all != 0;
    }
}

void Pipeline::setup_and_bin(const Viewport& vp, u32 tiles_x, u32 tiles) {
    const u32 triangles = stats_.triangles_in;
    // Chunks also stay within the visibility-id encoding limits: no more setups per chunk than a
    // local id holds (large scenes on few threads get more chunks than usual), and no more chunks
    // than a chunk id holds.
    const u32 max_grain = ((1u << kTriIdLocalBits) - 1) / kMaxClippedTriangles;
    const u32 grain = std::max(std::min(triangle_grain(triangles, jobs_.thread_count()), max_grain),
                               (triangles + kTriIdMaxChunks - 1) / kTriIdMaxChunks);
    TW_CHECK(u64(grain) * kMaxClippedTriangles < (1u << kTriIdLocalBits));
    chunks_ = JobSystem::chunk_count(triangles, grain);
    stats_.setup_chunks = chunks_;

    if (chunk_setups_.size() < chunks_) chunk_setups_.resize(chunks_);
    if (bins_.size() < usize(chunks_) * tiles) bins_.resize(usize(chunks_) * tiles);
    if (any_transparent_ && transparent_bins_.size() < usize(chunks_) * tiles)
        transparent_bins_.resize(usize(chunks_) * tiles);
    chunk_ptrs_.resize(chunks_);
    if (any_textured_) {
        if (chunk_cards_.size() < chunks_) chunk_cards_.resize(chunks_);
        card_ptrs_.resize(chunks_);
    }

    jobs_.parallel_for(triangles, grain, [&](u32 chunk, u32 begin, u32 end) {
        // Setups are written straight into the chunk's array through a local count and pointer:
        // its header shares a cache line with other chunks', so it is touched only to grow and once
        // at the end (updating its size per triangle made 8 threads slower than the copy it saves).
        AlignedArray<TriSetup>& setups = chunk_setups_[chunk];
        setups.resize(0);
        TriSetup* out = setups.data();
        usize count = 0, capacity = setups.capacity();
        std::vector<u32>* bins = &bins_[usize(chunk) * tiles];
        for (u32 t = 0; t < tiles; ++t) bins[t].clear();
        std::vector<u32>* tbins = any_transparent_ ? &transparent_bins_[usize(chunk) * tiles] : nullptr;
        if (tbins)
            for (u32 t = 0; t < tiles; ++t) tbins[t].clear();
        // CardSetups of textured setups, at the setup's local index (written like `setups`).
        AlignedArray<CardSetup>* cards = any_textured_ ? &chunk_cards_[chunk] : nullptr;
        CardSetup* card_out = nullptr;
        usize card_capacity = 0;
        if (cards) {
            cards->resize(0);
            card_out = cards->data();
            card_capacity = cards->capacity();
        }

        // Locate the instance containing `begin`, then walk forward.
        usize inst = 0;
        while (ranges_[inst].end_triangle <= begin) ++inst;

        for (u32 tri = begin; tri < end; ++tri) {
            while (ranges_[inst].end_triangle <= tri) ++inst;
            const InstanceRange& range = ranges_[inst];
            if (range.offscreen) { // all its triangles would be trivially rejected
                tri = std::min(end, range.end_triangle) - 1;
                continue;
            }
            const u32* idx = range.mesh->indices.data() + usize(tri - range.first_triangle) * 3;
            const u32 base = range.first_vertex;
            // Trivially rejected (all three vertices outside one frustum plane): skip it before
            // gathering its vertices; clip_and_setup would return 0.
            if (outcode_[base + idx[0]] & outcode_[base + idx[1]] & outcode_[base + idx[2]]) continue;
            std::vector<u32>* target = range.transparent ? tbins : bins;

            ClipVertex v[3];
            for (int k = 0; k < 3; ++k) {
                const u32 i = base + idx[k];
                v[k] = {cx_[i], cy_[i], cz_[i], cw_[i], {nx_[i], ny_[i], nz_[i], wx_[i], wy_[i], wz_[i]}};
            }

            if (count + kMaxClippedTriangles > capacity) { // grows only while the scene does
                setups.resize(count);
                setups.reserve(2 * (count + kMaxClippedTriangles));
                out = setups.data();
                capacity = setups.capacity();
            }
            const int n = clip_and_setup(v, vp, range.cull, range.material, out + count);
            if (range.textured && n > 0) {
                if (count + usize(n) > card_capacity) {
                    // Entries written so far lie below min(count, capacity): make that the size
                    // (no reallocation), so reserve copies them over.
                    cards->resize(std::min(count, card_capacity));
                    cards->reserve(2 * (count + kMaxClippedTriangles));
                    card_out = cards->data();
                    card_capacity = cards->capacity();
                }
                const Mesh& mesh = *range.mesh;
                const Vec3 p[3] = {{v[0].attr[3], v[0].attr[4], v[0].attr[5]},
                                   {v[1].attr[3], v[1].attr[4], v[1].attr[5]},
                                   {v[2].attr[3], v[2].attr[4], v[2].attr[5]}};
                const CardMap map = card_map(p, mesh.u[idx[0]], mesh.u[idx[1]], mesh.u[idx[2]], mesh.v[idx[0]],
                                             mesh.v[idx[1]], mesh.v[idx[2]]);
                for (int s = 0; s < n; ++s) card_out[count + usize(s)] = card_setup(out[count + usize(s)], map);
            }
            for (int s = 0; s < n; ++s)
                bin_setup(out[count + usize(s)], u32(count) + u32(s), target, tiles_x, vp.sample_margin);
            count += usize(n);
        }
        setups.resize(count);
        chunk_ptrs_[chunk] = setups.data();
        if (cards) card_ptrs_[chunk] = cards->data();
    });

    for (u32 c = 0; c < chunks_; ++c) stats_.triangles_setup += static_cast<u32>(chunk_setups_[c].size());
    assign_fragment_slots(tiles);
}

void Pipeline::assign_fragment_slots(u32 tiles) {
    // Fragment lists only for tiles that have transparent triangles: memory and clearing scale with
    // the transparent part of the screen, not with the framebuffer.
    fragment_slot_.resize(tiles);
    fragment_slots_ = 0;
    for (u32 t = 0; t < tiles; ++t) {
        bool any = false;
        for (u32 c = 0; c < chunks_ && any_transparent_ && !any; ++c)
            any = !transparent_bins_[usize(c) * tiles + t].empty();
        fragment_slot_[t] = any ? fragment_slots_++ : kNoSlot;
    }
    stats_.transparent_tiles = fragment_slots_;
    const usize pixels = usize(fragment_slots_) * kTilePixels;
    frag_count_.resize(pixels);
    frag_depth_.resize(pixels * kMaxFragments);
    frag_id_.resize(pixels * kMaxFragments);
    frag_mask_.resize(pixels * kMaxFragments);
}

FragmentTile Pipeline::fragment_tile(u32 slot) {
    const usize p = usize(slot) * kTilePixels;
    return {frag_count_.data() + p, frag_depth_.data() + p * kMaxFragments,
            frag_id_.data() + p * kMaxFragments, frag_mask_.data() + p * kMaxFragments};
}

void Pipeline::fit_shadow_cascades(const ShadowSettings& ss, Vec3 key_dir, const Camera& camera, float aspect,
                                   std::span<const MeshInstance> static_casters) {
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
    caching_ = ss.cache_static && cache_.set_casters(static_casters, ss.static_version, sf.right, sf.up, sf.fwd);
    // Cached: one depth range for the whole scene (the static casters' extent, plus the reach
    // towards the light), so cached depths stay valid wherever the cascades move.
    float cache_d_far = 0.0f, cache_inv_range = 0.0f;
    if (caching_) {
        cache_d_far = cache_.d_max() + 1.0f;
        cache_inv_range = 1.0f / (cache_d_far - (cache_.d_min() - 1.0f - ss.caster_reach));
    }

    // Each cascade covers the bounding sphere of one view-frustum slice [near, split]. The sphere's
    // radius depends only on the projection and the splits, so the map scale never changes as the
    // camera turns; its centre is snapped to whole texels so the texel grid stays fixed in the
    // world (no crawling shadow edges while the camera moves).
    const Vec3 view_dir = normalize(camera.target - camera.position);
    const float ty = std::tan(camera.fovy_radians * 0.5f), tx = ty * aspect;
    const float k2 = tx * tx + ty * ty; // squared slope of the frustum corner rays
    float near = camera.near_z;
    for (u32 i = 0; i < ss.cascades; ++i) {
        const float far = ss.splits[i];
        TW_CHECK(far > near);
        const float zc = std::min(0.5f * (far + near) * (1.0f + k2), far);
        const float r = std::sqrt(
            std::max(far * far * k2 + (far - zc) * (far - zc), near * near * k2 + (zc - near) * (zc - near)));
        const Vec3 centre = camera.position + view_dir * zc;
        ShadowCascade& c = sf.cascade[i];
        float texel;
        if (caching_) {
            // The window moves in whole tiles of a light-space texel grid: a tile of margin (half
            // on each side) keeps the sphere inside wherever the snapping leaves it.
            texel = 2.0f * r / float(res - kTileSize);
            const float inv_t = 1.0f / texel;
            const float gx = dot(centre, sf.right) * inv_t, gy = -dot(centre, sf.up) * inv_t; // y down
            const i32 tx0 = i32(std::floor((gx - 0.5f * float(res)) / float(kTileSize) + 0.5f));
            const i32 ty0 = i32(std::floor((gy - 0.5f * float(res)) / float(kTileSize) + 0.5f));
            const i32 ox = tx0 * i32(kTileSize) + i32(res / 2), oy = ty0 * i32(kTileSize) + i32(res / 2);
            windows_[i] = {tx0, ty0, texel};
            c.cx = float(ox) * texel;
            c.cy = -float(oy) * texel;
            c.inv_half_extent = 1.0f / (0.5f * float(res) * texel);
            c.d_far = cache_d_far;
            c.inv_range = cache_inv_range;
            cascade_map_[i] = {inv_t, float(ox), -float(oy), 2.0f / float(res)};
        } else {
            texel = 2.0f * r / float(res);
            c.cx = std::floor(dot(centre, sf.right) / texel) * texel;
            c.cy = std::floor(dot(centre, sf.up) / texel) * texel;
            c.inv_half_extent = 1.0f / r;
            const float cd = dot(centre, sf.fwd);
            c.d_far = cd + r;
            const float d_near = cd - r - ss.caster_reach;
            c.inv_range = 1.0f / (c.d_far - d_near);
            cascade_map_[i] = {1.0f, c.cx, c.cy, c.inv_half_extent};
        }
        c.offset = ss.normal_offset * texel;
        c.bias = ss.depth_bias * texel * c.inv_range;
        // A receiver takes a transparent caster's tint only from two texels behind it on: the
        // caster (glass in a window) does not tint itself or what it touches on the light's side.
        c.transmit_bias = 2.0f * texel * c.inv_range;
        near = far;
    }
    sf.cascades = ss.cascades;
}

// Renders the static casters into the cache tiles the cascade windows now need. Cached cascades
// share one depth range (fit_shadow_cascades).
void Pipeline::update_shadow_cache(const ShadowSettings& ss) {
    const ShadowCascade& c0 = shadow_.cascade[0];
    stats_.shadow_cache_tiles = cache_.update(shadow_.cascades, shadow_.resolution, windows_, c0.d_far,
                                              c0.inv_range, ss.far_from, ss.cache_prefetch);
}

void Pipeline::layout_shadow_maps(const ShadowSettings& ss, const Lighting& lighting) {
    // Every map this frame, in tile order: the sun's cascades, then six cube faces per shadowed
    // point light. Tiles of all maps form one index space for binning and rasterization.
    shadow_maps_.clear();
    u32 tiles = 0;
    usize texels = 0;
    auto add_map = [&](u32 res) {
        const u32 tiles_x = res / kTileSize;
        shadow_maps_.push_back({res, tiles_x, tiles, texels});
        tiles += tiles_x * tiles_x;
        texels += usize(res) * res;
    };
    for (u32 c = 0; c < shadow_.cascades; ++c) add_map(shadow_.resolution);

    ShadowFrame& sf = shadow_;
    sf.point_resolution = 0;
    for (const float*& d : sf.point_depth) d = nullptr;
    point_slots_ = 0;
    if (ss.point_resolution > 0) {
        const u32 res = ss.point_resolution;
        TW_CHECK(res >= kTileSize && res % kTileSize == 0 && res <= 4096);
        TW_CHECK(ss.point_near > 0.0f);
        for (u32 i = 0; i < lighting.point_count; ++i) {
            if (!lighting.points[i].casts_shadows) continue;
            point_slot_light_[point_slots_++] = i;
            for (int f = 0; f < 6; ++f) add_map(res);
        }
        if (point_slots_ > 0) {
            // Faces span a little more than 90 degrees, leaving 4 texels of border on each side
            // for the filter and the normal offset at the cube edges.
            sf.point_resolution = res;
            sf.point_scale = 1.0f - 8.0f / float(res);
            sf.point_near = ss.point_near;
            // A texel at distance D along the face axis is 2 D / (scale * res) wide.
            const float texel_per_distance = 2.0f / (sf.point_scale * float(res));
            sf.point_offset = ss.point_normal_offset * texel_per_distance;
            sf.point_bias = ss.point_depth_bias * texel_per_distance;
        }
    }

    shadow_tiles_ = tiles;
    shadow_depth_.resize(texels);
    shadow_tile_map_.resize(tiles);
    for (u32 m = 0; m < shadow_maps_.size(); ++m) {
        const ShadowMapInfo& info = shadow_maps_[m];
        std::fill_n(shadow_tile_map_.data() + info.first_tile, info.tiles_x * info.tiles_x, m);
    }
    for (u32 c = 0; c < sf.cascades; ++c)
        sf.cascade[c].depth = shadow_depth_.data() + shadow_maps_[c].depth_offset;
    for (u32 j = 0; j < point_slots_; ++j)
        sf.point_depth[point_slot_light_[j]] =
            shadow_depth_.data() + shadow_maps_[sf.cascades + j * 6].depth_offset;
}

void Pipeline::shadow_setup_and_bin(const Lighting& lighting) {
    const u32 triangles = shadow_triangles_in_;
    const u32 tiles = shadow_tiles_;
    const u32 cascades = shadow_.cascades;
    const u32 points = point_slots_;

    const u32 grain = triangle_grain(triangles, jobs_.thread_count());
    shadow_chunks_ = JobSystem::chunk_count(triangles, grain);
    if (shadow_setups_.size() < shadow_chunks_) shadow_setups_.resize(shadow_chunks_);
    if (shadow_bins_.size() < usize(shadow_chunks_) * tiles)
        shadow_bins_.resize(usize(shadow_chunks_) * tiles);
    shadow_ptrs_.resize(shadow_chunks_);
    // The sun's cascades come first in the shadow tile space.
    sun_tiles_ = 0;
    for (u32 c = 0; c < cascades; ++c) sun_tiles_ += shadow_maps_[c].tiles_x * shadow_maps_[c].tiles_x;
    const bool transmit = any_transmit_ && cascades > 0;
    if (transmit) {
        if (transmit_setups_.size() < shadow_chunks_) transmit_setups_.resize(shadow_chunks_);
        if (transmit_bins_.size() < usize(shadow_chunks_) * sun_tiles_)
            transmit_bins_.resize(usize(shadow_chunks_) * sun_tiles_);
    }

    // Map-space parameters per cascade, as locals (read for every triangle).
    float cx[kMaxShadowCascades], cy[kMaxShadowCascades], half[kMaxShadowCascades];
    float d_far[kMaxShadowCascades], inv_range[kMaxShadowCascades];
    float ms[kMaxShadowCascades], mox[kMaxShadowCascades], moy[kMaxShadowCascades], mk[kMaxShadowCascades];
    for (u32 c = 0; c < cascades; ++c) {
        ms[c] = cascade_map_[c].s;
        mox[c] = cascade_map_[c].ox;
        moy[c] = cascade_map_[c].oy;
        mk[c] = cascade_map_[c].k;
        const ShadowCascade& sc = shadow_.cascade[c];
        cx[c] = sc.cx;
        cy[c] = sc.cy;
        half[c] = 1.0f / sc.inv_half_extent;
        d_far[c] = sc.d_far;
        inv_range[c] = sc.inv_range;
    }
    const Viewport sun_vp =
        Viewport::make(cascades ? shadow_.resolution : kTileSize, cascades ? shadow_.resolution : kTileSize);

    struct PointCaster {
        Vec3 pos;
        float r2;
        u32 self_instance, first_map;
    };
    PointCaster casters[kMaxPointLights];
    for (u32 j = 0; j < points; ++j) {
        const PointLight& pl = lighting.points[point_slot_light_[j]];
        casters[j] = {pl.position, pl.radius * pl.radius, pl.self_instance, cascades + j * 6};
    }
    const float pscale = shadow_.point_scale, pnear = shadow_.point_near;
    const u32 pres = points ? shadow_.point_resolution : kTileSize;
    const Viewport point_vp = Viewport::make(pres, pres);

    jobs_.parallel_for(triangles, grain, [&](u32 chunk, u32 begin, u32 end) {
        // A local count and pointer, as in setup_and_bin: the array's header shares a cache line
        // with other chunks'.
        AlignedArray<DepthSetup>& setups = shadow_setups_[chunk];
        setups.resize(0);
        DepthSetup* dst = setups.data();
        usize count = 0, capacity = setups.capacity();
        std::vector<u32>* bins = &shadow_bins_[usize(chunk) * tiles];
        for (u32 t = 0; t < tiles; ++t) bins[t].clear();

        AlignedArray<TransmitSetup>* tsetups = transmit ? &transmit_setups_[chunk] : nullptr;
        std::vector<u32>* tbins = transmit ? &transmit_bins_[usize(chunk) * sun_tiles_] : nullptr;
        if (transmit) {
            tsetups->resize(0);
            for (u32 t = 0; t < sun_tiles_; ++t) tbins[t].clear();
        }
        auto emit_transmit = [&](const DepthSetup& ts, u32 cascade, Vec3 n, u32 material) {
            const usize k = tsetups->size();
            if (k == tsetups->capacity()) tsetups->reserve(2 * k + kMaxClippedTriangles);
            tsetups->resize(k + 1);
            (*tsetups)[k] = {ts, n, material};
            const ShadowMapInfo& info = shadow_maps_[cascade];
            bin_setup(ts, u32(k), tbins + info.first_tile, info.tiles_x, 0);
        };

        auto emit = [&](const DepthSetup& ts, u32 map) {
            if (count == capacity) { // grows only while the scene does
                setups.resize(count);
                setups.reserve(2 * count + kMaxClippedTriangles);
                dst = setups.data();
                capacity = setups.capacity();
            }
            const ShadowMapInfo& info = shadow_maps_[map];
            dst[count] = ts;
            bin_setup(ts, u32(count), bins + info.first_tile, info.tiles_x, 0);
            ++count;
        };

        usize inst = 0;
        while (ranges_[inst].end_triangle <= begin) ++inst;

        DepthSetup clipped[kMaxClippedTriangles];
        for (u32 tri = begin; tri < end; ++tri) {
            while (ranges_[inst].end_triangle <= tri) ++inst;
            const InstanceRange& range = ranges_[inst];
            // Nothing to cast: a proxy casts for this instance, or none does, or only the cached
            // sun would and no point light shadows.
            if (!range.transmits && !(range.casts && (range.sun || points))) {
                tri = std::min(end, range.end_triangle) - 1;
                continue;
            }
            const u32* idx = range.mesh->indices.data() + usize(tri - range.first_triangle) * 3;
            const u32 base = range.first_vertex;
            if (range.transmits) {
                // Coloured shadows, sun cascades only. One layer per surface the light crosses:
                // the faces turned towards the light (vertex order kept), or both sides of a
                // two-sided surface (a pane of glass).
                const u32 ti[3] = {base + idx[0], base + idx[1], base + idx[2]};
                const float x[3] = {lx_[ti[0]], lx_[ti[1]], lx_[ti[2]]};
                const float y[3] = {ly_[ti[0]], ly_[ti[1]], ly_[ti[2]]};
                const float d[3] = {ld_[ti[0]], ld_[ti[1]], ld_[ti[2]]};
                const float facing = (x[1] - x[0]) * (y[2] - y[0]) - (y[1] - y[0]) * (x[2] - x[0]);
                if (range.cull && !(facing > 0.0f)) continue;
                const Vec3 p0{wx_[ti[0]], wy_[ti[0]], wz_[ti[0]]};
                const Vec3 n = normalize(cross(Vec3{wx_[ti[1]], wy_[ti[1]], wz_[ti[1]]} - p0,
                                               Vec3{wx_[ti[2]], wy_[ti[2]], wz_[ti[2]]} - p0));
                const float x0 = min3(x[0], x[1], x[2]), x1 = max3(x[0], x[1], x[2]);
                const float y0 = min3(y[0], y[1], y[2]), y1 = max3(y[0], y[1], y[2]);
                const float d0 = min3(d[0], d[1], d[2]);
                for (u32 c = 0; c < cascades; ++c) {
                    if (x1 < cx[c] - half[c] || x0 > cx[c] + half[c] || y1 < cy[c] - half[c] ||
                        y0 > cy[c] + half[c] || d0 > d_far[c])
                        continue;
                    ClipVertex v[3];
                    for (int k = 0; k < 3; ++k)
                        v[k] = {(x[k] * ms[c] - mox[c]) * mk[c],
                                (y[k] * ms[c] - moy[c]) * mk[c],
                                std::min((d_far[c] - d[k]) * inv_range[c], 1.0f),
                                1.0f,
                                {}};
                    const int ns = clip_and_setup_depth_ortho(v, sun_vp, range.cull, clipped);
                    for (int k = 0; k < ns; ++k) emit_transmit(clipped[k], c, n, range.material);
                }
                continue;
            }
            // Vertices 1 and 2 swapped: faces turned away from the light become "front" faces,
            // so back-face culling keeps exactly the faces turned away from the light.
            const u32 vi[3] = {base + idx[0], base + idx[2], base + idx[1]};

            if (cascades && range.sun) {
                const float x[3] = {lx_[vi[0]], lx_[vi[1]], lx_[vi[2]]};
                const float y[3] = {ly_[vi[0]], ly_[vi[1]], ly_[vi[2]]};
                const float d[3] = {ld_[vi[0]], ld_[vi[1]], ld_[vi[2]]};
                const float x0 = min3(x[0], x[1], x[2]), x1 = max3(x[0], x[1], x[2]);
                const float y0 = min3(y[0], y[1], y[2]), y1 = max3(y[0], y[1], y[2]);
                const float d0 = min3(d[0], d[1], d[2]);
                // Orthographic light: facing is the same in every cascade (they only scale and
                // shift light space), so cull here once instead of after a full setup per
                // cascade. Kept: CCW in light space after the swap above, like the setup's test.
                const float facing = (x[1] - x[0]) * (y[2] - y[0]) - (y[1] - y[0]) * (x[2] - x[0]);
                for (u32 c = 0; c < cascades && facing > 0.0f; ++c) {
                    if (x1 < cx[c] - half[c] || x0 > cx[c] + half[c] || y1 < cy[c] - half[c] ||
                        y0 > cy[c] + half[c] || d0 > d_far[c])
                        continue;
                    // Orthographic, w = 1. Depth is clamped at the near end ("pancaking"): casters
                    // between the light and the cascade still occlude everything behind them.
                    ClipVertex v[3];
                    for (int k = 0; k < 3; ++k)
                        v[k] = {(x[k] * ms[c] - mox[c]) * mk[c],
                                (y[k] * ms[c] - moy[c]) * mk[c],
                                std::min((d_far[c] - d[k]) * inv_range[c], 1.0f),
                                1.0f,
                                {}};
                    const int n = clip_and_setup_depth_ortho(v, sun_vp, true, clipped);
                    for (int s = 0; s < n; ++s) emit(clipped[s], c);
                }
            }

            if (points) {
                const Vec3 p[3] = {{wx_[vi[0]], wy_[vi[0]], wz_[vi[0]]},
                                   {wx_[vi[1]], wy_[vi[1]], wz_[vi[1]]},
                                   {wx_[vi[2]], wy_[vi[2]], wz_[vi[2]]}};
                const Vec3 lo{min3(p[0].x, p[1].x, p[2].x), min3(p[0].y, p[1].y, p[2].y),
                              min3(p[0].z, p[1].z, p[2].z)};
                const Vec3 hi{max3(p[0].x, p[1].x, p[2].x), max3(p[0].y, p[1].y, p[2].y),
                              max3(p[0].z, p[1].z, p[2].z)};
                // Normal of the swapped triangle: it points towards the light exactly when the
                // original face is turned away from it.
                const Vec3 ng = cross(p[1] - p[0], p[2] - p[0]);
                for (u32 j = 0; j < points; ++j) {
                    const PointCaster& pc = casters[j];
                    if (range.instance == pc.self_instance) continue;
                    const Vec3 L = pc.pos;
                    const Vec3 out{std::max({lo.x - L.x, 0.0f, L.x - hi.x}),
                                   std::max({lo.y - L.y, 0.0f, L.y - hi.y}),
                                   std::max({lo.z - L.z, 0.0f, L.z - hi.z})};
                    if (dot(out, out) >= pc.r2) continue;      // outside the light's radius
                    if (!(dot(ng, L - p[0]) > 0.0f)) continue; // faces the light: not a caster here
                    const Vec3 d[3] = {p[0] - L, p[1] - L, p[2] - L};
                    // Fast path: a triangle whose vertices all lie on one face, away from that
                    // face's border (|s.d|, |u.d| < scale * f.d), cannot reach any neighbouring
                    // face's widened frustum; that cone is convex, so the whole triangle stays
                    // inside it. Typical for small triangles; others try all six faces.
                    u32 f_begin = 0, f_end = 6;
                    {
                        const u32 f = cube_face_of(d[0]);
                        const CubeFace& cf = kCubeFaces[f];
                        bool inside = true;
                        for (int k = 0; k < 3; ++k) {
                            const float lim = pscale * dot(cf.f, d[k]);
                            inside &= std::fabs(dot(cf.s, d[k])) < lim && std::fabs(dot(cf.u, d[k])) < lim;
                        }
                        if (inside) {
                            f_begin = f;
                            f_end = f + 1;
                        }
                    }
                    for (u32 f = f_begin; f < f_end; ++f) {
                        const CubeFace& cf = kCubeFaces[f];
                        float x[3], y[3], w[3];
                        for (int k = 0; k < 3; ++k) {
                            x[k] = pscale * dot(cf.s, d[k]);
                            y[k] = pscale * dot(cf.u, d[k]);
                            w[k] = dot(cf.f, d[k]);
                        }
                        // Trivial reject against the face frustum and its near plane.
                        if ((x[0] > w[0] && x[1] > w[1] && x[2] > w[2]) ||
                            (x[0] < -w[0] && x[1] < -w[1] && x[2] < -w[2]) ||
                            (y[0] > w[0] && y[1] > w[1] && y[2] > w[2]) ||
                            (y[0] < -w[0] && y[1] < -w[1] && y[2] < -w[2]) ||
                            (w[0] < pnear && w[1] < pnear && w[2] < pnear))
                            continue;
                        // Reverse-Z infinite perspective: z_clip = near, w = distance along the
                        // face axis. Facing was decided above, so no culling in the setup.
                        ClipVertex v[3];
                        for (int k = 0; k < 3; ++k) v[k] = {x[k], y[k], pnear, w[k], {}};
                        const int n = clip_and_setup_depth(v, point_vp, false, clipped);
                        for (int s = 0; s < n; ++s) emit(clipped[s], pc.first_map + f);
                    }
                }
            }
        }
        setups.resize(count);
        shadow_ptrs_[chunk] = setups.data();
    });

    for (u32 c = 0; c < shadow_chunks_; ++c)
        stats_.shadow_triangles += static_cast<u32>(shadow_setups_[c].size());
}

void Pipeline::assign_transmit_slots() {
    // Transmittance planes only for the sun tiles that transparent casters touch.
    transmit_slots_ = 0;
    transmit_slot_.resize(sun_tiles_);
    const bool transmit = any_transmit_ && shadow_.cascades > 0;
    for (u32 t = 0; t < sun_tiles_; ++t) {
        bool any = false;
        for (u32 c = 0; c < shadow_chunks_ && transmit && !any; ++c)
            any = !transmit_bins_[usize(c) * sun_tiles_ + t].empty();
        transmit_slot_[t] = any ? transmit_slots_++ : kNoTransmit;
    }
    stats_.transmit_tiles = transmit_slots_;
    transmit_.resize(usize(transmit_slots_) * 4 * kTilePixels);
    if (transmit_slots_ > 0) {
        shadow_.transmit_slot = transmit_slot_.data();
        shadow_.transmit = transmit_.data();
    }
}

void Pipeline::shadow_raster(std::span<const MaterialDesc> materials, Vec3 key_dir) {
    const u32 tiles = shadow_tiles_;
    const ShadowFrame& sf = shadow_;
    // Depth-only max is order independent, but bins are still walked in chunk order.
    jobs_.parallel_for(tiles, 1, [&](u32, u32 tile, u32) {
        const u32 map = shadow_tile_map_[tile];
        const ShadowMapInfo& info = shadow_maps_[map];
        const u32 local = tile - info.first_tile;
        const i32 x0 = i32(local % info.tiles_x * kTileSize);
        const i32 y0 = i32(local / info.tiles_x * kTileSize);
        float* depth = shadow_depth_.data() + info.depth_offset + usize(local) * kTilePixels;
        if (caching_ && map < sf.cascades) { // the static casters' cached depth, then this frame's
            const ShadowCache::Window& w = windows_[map];
            const float* cached = cache_.tile(map, w.tx0 + i32(local % info.tiles_x), w.ty0 + i32(local / info.tiles_x));
            std::copy_n(cached, kTilePixels, depth);
        } else {
            std::fill_n(depth, kTilePixels, 0.0f);
        }
        for (u32 c = 0; c < shadow_chunks_; ++c) {
            const DepthSetup* setups = shadow_ptrs_[c];
            for (const u32 l : shadow_bins_[usize(c) * tiles + tile])
                raster_depth_in_tile(setups[l], x0, y0, depth);
        }

        // Coloured shadows: the product of the transmittances of every transparent caster over a
        // texel (in chunk order, so the rounding does not depend on the threads), and the depth of
        // the one nearest the light (a max: order independent).
        const u32 slot = tile < sun_tiles_ ? transmit_slot_[tile] : kNoTransmit;
        if (slot == kNoTransmit) return;
        float* td = transmit_.data() + usize(slot) * 4 * kTilePixels;
        float* tr = td + kTilePixels;
        float* tg = tr + kTilePixels;
        float* tb = tg + kTilePixels;
        std::fill_n(td, kTilePixels, 0.0f);
        std::fill_n(tr, 3 * kTilePixels, 1.0f);
        const ShadowCascade& sc = sf.cascade[map];
        const float half = 0.5f * float(info.res);
        const float extent = 1.0f / sc.inv_half_extent, range = 1.0f / sc.inv_range;
        const float footprint = 2.0f * extent / float(info.res); // one texel, world units
        alignas(64) u8 cover[kTilePixels] = {};
        alignas(64) float zc[kTilePixels];
        for (u32 c = 0; c < shadow_chunks_; ++c) {
            const TransmitSetup* setups = transmit_setups_[c].data();
            for (const u32 l : transmit_bins_[usize(c) * sun_tiles_ + tile]) {
                const TransmitSetup& ts = setups[l];
                raster_cover_in_tile(ts.ds, x0, y0, cover, zc);
                const MaterialDesc& m = materials[ts.material];
                const i32 ya = std::max(ts.ds.min_y, y0), yb = std::min(ts.ds.max_y, y0 + i32(kTileSize) - 1);
                const i32 xa = std::max(ts.ds.min_x, x0), xb = std::min(ts.ds.max_x, x0 + i32(kTileSize) - 1);
                for (i32 y = ya; y <= yb; ++y)
                    for (i32 x = xa; x <= xb; ++x) {
                        const u32 i = tile_local_index(u32(x - x0), u32(y - y0));
                        if (!cover[i]) continue;
                        cover[i] = 0;
                        // The texel's centre in light space, then in the world.
                        const float z = zc[i];
                        const float u = (float(x) + 0.5f) / half - 1.0f, v = 1.0f - (float(y) + 0.5f) / half;
                        const Vec3 pos = sf.right * (sc.cx + u * extent) + sf.up * (sc.cy + v * extent) +
                                         sf.fwd * (sc.d_far - z * range);
                        const Vec3 t = shadow_transmittance(m, pos, ts.n, key_dir, footprint);
                        tr[i] *= t.x;
                        tg[i] *= t.y;
                        tb[i] *= t.z;
                        td[i] = std::max(td[i], z);
                    }
            }
        }
    });
}

void Pipeline::raster_and_shade(Framebuffer& fb, ShadeFrame& shade) {
    const u32 tiles_x = fb.tiles_x();
    const u32 tiles = fb.tile_count();
    const u32 stride = fb.stride();
    const u32 samples = fb.samples();
    u32* color = fb.color();
    tile_cpu_ms_.resize(usize(tiles) * kTileTimes);
    tile_shaded_.resize(tiles);
    tile_fragments_.resize(tiles);
    double* tile_cpu_ms = tile_cpu_ms_.data();
    u32* tile_shaded = tile_shaded_.data();
    u32* tile_fragments = tile_fragments_.data();
    const bool depth_bounds = shade.lighting.depth_bounds;
    float* hdr[3] = {};
    if (fb.hdr_enabled())
        for (u32 c = 0; c < 3; ++c) hdr[c] = fb.hdr(c);
    float* const* hdr_planes = fb.hdr_enabled() ? hdr : nullptr;

    auto raster_tile = [&](u32 tile) {
        const i32 x0 = i32(tile % tiles_x * kTileSize);
        const i32 y0 = i32(tile / tiles_x * kTileSize);
        // Block-linear, kTilePixels contiguous per sample plane.
        float* depth[kMaxSamples];
        u32* vis[kMaxSamples];
        // Lighting::depth_bounds: per-sample lower bounds on each block's stored depth, job-local
        // like the tile itself.
        float block_min_store[kMaxSamples][kTileBlocks];
        float* block_min[kMaxSamples];
        Stopwatch sw;
        for (u32 s = 0; s < samples; ++s) {
            depth[s] = fb.tile_sample_depth(tile, s);
            vis[s] = fb.tile_sample_visibility(tile, s);
            std::fill_n(depth[s], kTilePixels, 0.0f);
            std::fill_n(vis[s], kTilePixels, kNoTriangle);
            block_min[s] = block_min_store[s];
            if (depth_bounds) std::fill_n(block_min[s], kTileBlocks, 0.0f);
        }
        for (u32 c = 0; c < chunks_; ++c) {
            const std::vector<u32>& bin = bins_[usize(c) * tiles + tile];
            const TriSetup* setups = chunk_ptrs_[c];
            if (any_cutout_) { // per triangle: alpha-tested or not
                const MaterialDesc* mats = shade.lighting.materials.data();
                const CardSetup* cards = card_ptrs_[c];
                for (const u32 local : bin) {
                    const TriSetup& ts = setups[local];
                    const MaterialDesc& m = mats[ts.material];
                    if (m.cutout) {
                        const CardSetup& cs = cards[local];
                        CutoutTest cut;
                        for (int k = 0; k < 3; ++k) {
                            cut.u_w[k] = cs.u_w[k];
                            cut.v_w[k] = cs.v_w[k];
                            cut.inv_w[k] = ts.inv_w[k];
                        }
                        cut.texture = &shade.lighting.textures[usize(m.texture)];
                        raster_cutout_samples_in_tile(ts, cut, make_tri_id(c, local), x0, y0, samples, depth, vis,
                                                      depth_bounds ? block_min : nullptr);
                    } else if (depth_bounds) {
                        raster_triangle_samples_in_tile_bounded(ts, make_tri_id(c, local), x0, y0, samples, depth,
                                                                vis, block_min);
                    } else {
                        raster_triangle_samples_in_tile(ts, make_tri_id(c, local), x0, y0, samples, depth, vis);
                    }
                }
                continue;
            }
            if (depth_bounds)
                for (const u32 local : bin)
                    raster_triangle_samples_in_tile_bounded(setups[local], make_tri_id(c, local), x0, y0,
                                                            samples, depth, vis, block_min);
            else
                for (const u32 local : bin)
                    raster_triangle_samples_in_tile(setups[local], make_tri_id(c, local), x0, y0, samples,
                                                    depth, vis);
        }
        // Transparent triangles after all opaque ones: they test against the finished opaque depth
        // and never write it. Bins in chunk order, though the lists do not depend on it.
        u32 fragments = 0;
        if (const u32 slot = fragment_slot_[tile]; slot != kNoSlot) {
            const FragmentTile ft = fragment_tile(slot);
            std::fill_n(ft.count, kTilePixels, u8(0));
            for (u32 c = 0; c < chunks_; ++c) {
                const TriSetup* setups = chunk_ptrs_[c];
                for (const u32 local : transparent_bins_[usize(c) * tiles + tile])
                    raster_fragments_in_tile(setups[local], make_tri_id(c, local), x0, y0, samples, depth,
                                             ft);
            }
            for (u32 i = 0; i < kTilePixels; ++i) fragments += ft.count[i];
        }
        tile_fragments[tile] = fragments;
        tile_cpu_ms[usize(tile) * kTileTimes] = sw.elapsed_ms();
    };
    auto shade_one = [&](u32 tile) {
        const u32* vis[kMaxSamples];
        const float* depth[kMaxSamples];
        for (u32 s = 0; s < samples; ++s) {
            vis[s] = fb.tile_sample_visibility(tile, s);
            depth[s] = fb.tile_sample_depth(tile, s);
        }
        const u32 slot = fragment_slot_[tile];
        FragmentTile ft{};
        if (slot != kNoSlot) ft = fragment_tile(slot);
        Stopwatch sw;
        tile_shaded[tile] =
            shade_tile(shade, chunk_ptrs_.data(), vis, depth, samples, slot != kNoSlot ? &ft : nullptr, color,
                       hdr_planes, stride, i32(tile % tiles_x * kTileSize), i32(tile / tiles_x * kTileSize));
        tile_cpu_ms[usize(tile) * kTileTimes + 1] = sw.elapsed_ms();
    };

    const AoSettings& aos = shade.lighting.ao;
    const bool ao_on = aos.radius > 0.0f;
    const bool shafts_on = shade.lighting.shafts.density > 0.0f && shade.shadow.cascades > 0;
    shade.ao = ao_view_ = {};
    shade.shafts = {};
    if (!ao_on && !shafts_on) {
        // One job per tile does both: its depth and visibility are still in cache for shading.
        jobs_.parallel_for(tiles, 1, [&](u32, u32 tile, u32) {
            raster_tile(tile);
            shade_one(tile);
            tile_cpu_ms[usize(tile) * kTileTimes + 2] = 0.0;
            tile_cpu_ms[usize(tile) * kTileTimes + 3] = 0.0;
        });
    } else {
        // SSAO and the shafts read depth across tile borders: every tile must be rasterized before
        // any of their texels is computed, and every raw texel before a blur reads its
        // neighbourhood.
        jobs_.parallel_for(tiles, 1, [&](u32, u32 tile, u32) {
            raster_tile(tile);
            tile_cpu_ms[usize(tile) * kTileTimes + 2] = 0.0;
            tile_cpu_ms[usize(tile) * kTileTimes + 3] = 0.0;
        });
    }
    if (ao_on) {
        Stopwatch ao_sw;
        AoFrame ao;
        ao.settings = aos;
        ao.cam_right = shade.cam_right;
        ao.cam_up = shade.cam_up;
        ao.cam_forward = shade.cam_forward;
        ao.near_z = shade.near_z;
        ao.tan_half_fovy = shade.tan_half_fovy;
        ao.aspect = shade.aspect;
        ao.width = fb.width();
        ao.height = fb.height();
        ao.tiles_x = tiles_x;
        ao.depth = fb.depth();
        ao.visibility = fb.visibility();
        ao.stride = stride / 2;
        ao.half_width = (fb.width() + 1) / 2;
        ao.half_height = (fb.height() + 1) / 2;
        const usize texels = usize(ao.stride) * (fb.padded_height() / 2);
        for (AlignedArray<float>* a : {&ao_raw_, &ao_, &ao_depth_}) a->resize(texels);
        ao.raw = ao_raw_.data();
        ao.ao = ao_.data();
        ao.view_depth = ao_depth_.data();

        jobs_.parallel_for(tiles, 1, [&](u32, u32 tile, u32) {
            Stopwatch sw;
            ssao_tile(ao, chunk_ptrs_.data(), tile);
            tile_cpu_ms[usize(tile) * kTileTimes + 2] = sw.elapsed_ms();
        });
        jobs_.parallel_for(tiles, 1, [&](u32, u32 tile, u32) {
            Stopwatch sw;
            ssao_blur_tile(ao, tile);
            tile_cpu_ms[usize(tile) * kTileTimes + 2] += sw.elapsed_ms();
        });
        stats_.ao_ms = ao_sw.elapsed_ms();

        shade.ao = ao_view_ = {ao.ao, ao.view_depth, ao.stride, ao.half_width, ao.half_height};
    }
    if (shafts_on) {
        Stopwatch shafts_sw;
        ShaftFrame sh;
        sh.settings = shade.lighting.shafts;
        sh.shadow = &shade.shadow;
        sh.key_dir = normalize(shade.lighting.key_dir);
        sh.key_color = shade.lighting.key_color;
        sh.fog_density = shade.lighting.fog_density;
        sh.camera_pos = shade.camera_pos;
        sh.cam_right = shade.cam_right;
        sh.cam_up = shade.cam_up;
        sh.cam_forward = shade.cam_forward;
        sh.near_z = shade.near_z;
        sh.tan_half_fovy = shade.tan_half_fovy;
        sh.aspect = shade.aspect;
        sh.width = fb.width();
        sh.height = fb.height();
        sh.tiles_x = tiles_x;
        sh.depth = fb.depth();
        sh.stride = stride / 2;
        sh.half_width = (fb.width() + 1) / 2;
        sh.half_height = (fb.height() + 1) / 2;
        const usize texels = usize(sh.stride) * (fb.padded_height() / 2);
        for (int c = 0; c < 3; ++c) {
            shaft_raw_[c].resize(texels);
            shaft_[c].resize(texels);
            sh.raw[c] = shaft_raw_[c].data();
            sh.out[c] = shaft_[c].data();
        }
        shaft_depth_.resize(texels);
        sh.view_depth = shaft_depth_.data();

        jobs_.parallel_for(tiles, 1, [&](u32, u32 tile, u32) {
            Stopwatch sw;
            shafts_tile(sh, tile);
            tile_cpu_ms[usize(tile) * kTileTimes + 3] = sw.elapsed_ms();
        });
        jobs_.parallel_for(tiles, 1, [&](u32, u32 tile, u32) {
            Stopwatch sw;
            shafts_blur_tile(sh, tile);
            tile_cpu_ms[usize(tile) * kTileTimes + 3] += sw.elapsed_ms();
        });
        stats_.shafts_ms = shafts_sw.elapsed_ms();
        shade.shafts = {
            {sh.out[0], sh.out[1], sh.out[2]}, sh.view_depth, sh.stride, sh.half_width, sh.half_height};
    }
    if (ao_on || shafts_on) jobs_.parallel_for(tiles, 1, [&](u32, u32 tile, u32) { shade_one(tile); });

    for (u32 t = 0; t < tiles; ++t) {
        stats_.raster_cpu_ms += tile_cpu_ms[usize(t) * kTileTimes];
        stats_.shade_cpu_ms += tile_cpu_ms[usize(t) * kTileTimes + 1];
        stats_.ao_cpu_ms += tile_cpu_ms[usize(t) * kTileTimes + 2];
        stats_.shafts_cpu_ms += tile_cpu_ms[usize(t) * kTileTimes + 3];
        stats_.shaded_points += tile_shaded[t];
        stats_.fragments += tile_fragments[t];
    }
}

void Pipeline::post_process(Framebuffer& fb, const Lighting& lighting) {
    const float* hdr[3] = {fb.hdr(0), fb.hdr(1), fb.hdr(2)};
    BloomView bloom;
    if (lighting.bloom.intensity > 0.0f)
        bloom = bloom_.run(jobs_, lighting.bloom, hdr, fb.stride(), fb.width(), fb.height());
    // Tonemap, grade and sRGB, rows in bands of 8 (each row written by one job).
    const ColorGrade* grade = lighting.grade.neutral() ? nullptr : &lighting.grade;
    const u8* lut = nullptr;
    if (grade && grade->contrast != 1.0f) {
        if (graded_contrast_ != grade->contrast) {
            graded_srgb_lut(grade->contrast, graded_lut_.data());
            graded_contrast_ = grade->contrast;
        }
        lut = graded_lut_.data();
    }
    const u32 height = fb.height();
    jobs_.parallel_for(height, 8, [&](u32, u32 begin, u32 end) {
        compose_rows(hdr, bloom, fb.color(), fb.stride(), fb.width(), begin, end, grade, lut);
    });
}

} // namespace tw
