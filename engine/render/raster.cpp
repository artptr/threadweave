#include "render/raster.hpp"

#include "core/assert.hpp"
#include "render/framebuffer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>
#include <utility>

namespace tw {

Viewport Viewport::make(u32 width, u32 height, u32 samples) {
    Viewport vp;
    vp.sample_margin = samples > 1 ? kSampleMargin4 : 0;
    vp.width = width;
    vp.height = height;
    // Keep snapped coordinates within roughly +-8k pixels of the screen. With 4 sub-pixel bits
    // that is < 2^18, so edge-function products stay far below 2^63.
    vp.guard_x = 16384.0f / float(width);
    vp.guard_y = 16384.0f / float(height);
    return vp;
}

namespace {

constexpr int kPlaneCount = 5;

// Signed distance to clip plane `p` (>= 0 is inside).
// 0: near (z <= w)   1,2: guard x   3,4: guard y
TW_FORCEINLINE float plane_distance(const ClipVertex& v, int p, float gx, float gy) {
    switch (p) {
    case 0: return v.w - v.z;
    case 1: return gx * v.w - v.x;
    case 2: return gx * v.w + v.x;
    case 3: return gy * v.w - v.y;
    default: return gy * v.w + v.y;
    }
}

ClipVertex lerp_vertex(const ClipVertex& a, const ClipVertex& b, float t) {
    ClipVertex r;
    r.x = a.x + (b.x - a.x) * t;
    r.y = a.y + (b.y - a.y) * t;
    r.z = a.z + (b.z - a.z) * t;
    r.w = a.w + (b.w - a.w) * t;
    for (int i = 0; i < kAttrCount; ++i) r.attr[i] = a.attr[i] + (b.attr[i] - a.attr[i]) * t;
    return r;
}

// Builds the plane (value at origin, d/dx, d/dy) through three screen-space samples.
TW_FORCEINLINE void make_plane(float out[3], float f0, float f1, float f2, float ex1, float ey1, float ex2,
                               float ey2, float inv_det) {
    const float d1 = f1 - f0, d2 = f2 - f0;
    out[0] = f0;
    out[1] = (d1 * ey2 - d2 * ey1) * inv_det;
    out[2] = (d2 * ex1 - d1 * ex2) * inv_det;
}

// kOrtho: every vertex has w = 1 exactly (orthographic shadow maps), so 1 / w is 1 and the
// divides, which sit on the path to the snapped vertices, are skipped: the same values.
template <class Setup, bool kOrtho = false>
bool setup_triangle(const ClipVertex* const in[3], const Viewport& vp, bool cull_backfaces, u32 material,
                    Setup& t) {
    const ClipVertex* v[3] = {in[0], in[1], in[2]};
    float inv_w[3];
    i32 X[3], Y[3];
    for (int k = 0; k < 3; ++k) {
        TW_ASSERT(!kOrtho || v[k]->w == 1.0f);
        if (!(v[k]->w > 1e-7f)) return false;
        inv_w[k] = kOrtho ? 1.0f : 1.0f / v[k]->w;
        const float sx = (v[k]->x * inv_w[k] * 0.5f + 0.5f) * float(vp.width);
        const float sy = (0.5f - v[k]->y * inv_w[k] * 0.5f) * float(vp.height);
        X[k] = static_cast<i32>(std::floor(sx * float(kSubpixel) + 0.5f));
        Y[k] = static_cast<i32>(std::floor(sy * float(kSubpixel) + 0.5f));
    }

    // Twice the signed area in sub-pixel units, screen space (y down). Negative = CCW in NDC = front.
    i64 area = i64(X[1] - X[0]) * (Y[2] - Y[0]) - i64(Y[1] - Y[0]) * (X[2] - X[0]);
    if (area == 0) return false;
    if (area < 0) {
        std::swap(v[1], v[2]);
        std::swap(inv_w[1], inv_w[2]);
        std::swap(X[1], X[2]);
        std::swap(Y[1], Y[2]);
        area = -area;
    } else if (cull_backfaces) {
        return false;
    }

    // Pixel bbox: pixel p is a candidate iff some sample point within the margin of its centre
    // (p*16 + 8 +- margin) lies inside [min, max].
    const i32 lo_off = kSubpixel / 2 + vp.sample_margin, hi_off = kSubpixel / 2 - vp.sample_margin;
    const i32 min_x = (std::min({X[0], X[1], X[2]}) - lo_off + kSubpixel - 1) >> kSubpixelBits;
    const i32 min_y = (std::min({Y[0], Y[1], Y[2]}) - lo_off + kSubpixel - 1) >> kSubpixelBits;
    const i32 max_x = (std::max({X[0], X[1], X[2]}) - hi_off) >> kSubpixelBits;
    const i32 max_y = (std::max({Y[0], Y[1], Y[2]}) - hi_off) >> kSubpixelBits;
    t.min_x = std::max(min_x, 0);
    t.min_y = std::max(min_y, 0);
    t.max_x = std::min(max_x, i32(vp.width) - 1);
    t.max_y = std::min(max_y, i32(vp.height) - 1);
    if (t.min_x > t.max_x || t.min_y > t.max_y) return false;

    // Edge k runs v[k] -> v[k+1]; E = dx*(py - ay) - dy*(px - ax), positive inside.
    for (int k = 0; k < 3; ++k) {
        const int n = k == 2 ? 0 : k + 1;
        const i64 dx = X[n] - X[k], dy = Y[n] - Y[k];
        const i64 a = -dy, b = dx;
        i64 c = dy * X[k] - dx * Y[k];
        // Top-left rule: pixels exactly on an edge belong to it only if it is a top or left edge.
        const bool top_left = (dy == 0 && dx > 0) || dy < 0;
        if (!top_left) c -= 1;
        // Re-express in whole pixels sampled at pixel centres.
        t.a[k] = a * kSubpixel;
        t.b[k] = b * kSubpixel;
        t.c[k] = c + (a + b) * (kSubpixel / 2);
    }

    const float sx0 = float(X[0]) / kSubpixel, sy0 = float(Y[0]) / kSubpixel;
    const float ex1 = float(X[1]) / kSubpixel - sx0, ey1 = float(Y[1]) / kSubpixel - sy0;
    const float ex2 = float(X[2]) / kSubpixel - sx0, ey2 = float(Y[2]) / kSubpixel - sy0;
    const float inv_det = 1.0f / (ex1 * ey2 - ex2 * ey1);
    t.ox = sx0;
    t.oy = sy0;
    make_plane(t.z, v[0]->z * inv_w[0], v[1]->z * inv_w[1], v[2]->z * inv_w[2], ex1, ey1, ex2, ey2, inv_det);
    if constexpr (std::is_same_v<Setup, TriSetup>) {
        make_plane(t.inv_w, inv_w[0], inv_w[1], inv_w[2], ex1, ey1, ex2, ey2, inv_det);
        for (int i = 0; i < kAttrCount; ++i)
            make_plane(t.attr[i], v[0]->attr[i] * inv_w[0], v[1]->attr[i] * inv_w[1],
                       v[2]->attr[i] * inv_w[2], ex1, ey1, ex2, ey2, inv_det);
        t.material = material;
    } else {
        (void)material;
    }
    return true;
}

template <class Setup, bool kOrtho = false>
int clip_and_setup_impl(const ClipVertex tri[3], const Viewport& vp, bool cull_backfaces, u32 material,
                        Setup* out) {
    const float gx = vp.guard_x, gy = vp.guard_y;

    // Trivial reject against the real view frustum (not the guard band).
    {
        auto all_outside = [&](auto&& f) { return f(tri[0]) && f(tri[1]) && f(tri[2]); };
        if (all_outside([](const ClipVertex& v) { return v.z > v.w; })) return 0;
        if (all_outside([](const ClipVertex& v) { return v.x > v.w; })) return 0;
        if (all_outside([](const ClipVertex& v) { return v.x < -v.w; })) return 0;
        if (all_outside([](const ClipVertex& v) { return v.y > v.w; })) return 0;
        if (all_outside([](const ClipVertex& v) { return v.y < -v.w; })) return 0;
    }

    unsigned outside_mask = 0;
    for (int k = 0; k < 3; ++k)
        for (int p = 0; p < kPlaneCount; ++p)
            if (plane_distance(tri[k], p, gx, gy) < 0.0f) outside_mask |= 1u << p;

    if (outside_mask == 0) {
        const ClipVertex* v[3] = {&tri[0], &tri[1], &tri[2]};
        return setup_triangle<Setup, kOrtho>(v, vp, cull_backfaces, material, out[0]) ? 1 : 0;
    }

    // Sutherland-Hodgman against only the planes some vertex is outside of.
    ClipVertex buf_a[3 + kPlaneCount], buf_b[3 + kPlaneCount];
    ClipVertex* src = buf_a;
    ClipVertex* dst = buf_b;
    int n = 3;
    for (int k = 0; k < 3; ++k) src[k] = tri[k];
    for (int p = 0; p < kPlaneCount && n >= 3; ++p) {
        if (!(outside_mask & (1u << p))) continue;
        int m = 0;
        for (int i = 0; i < n; ++i) {
            const ClipVertex& a = src[i];
            const ClipVertex& b = src[i + 1 == n ? 0 : i + 1];
            const float da = plane_distance(a, p, gx, gy);
            const float db = plane_distance(b, p, gx, gy);
            if (da >= 0.0f) dst[m++] = a;
            if ((da >= 0.0f) != (db >= 0.0f)) dst[m++] = lerp_vertex(a, b, da / (da - db));
        }
        n = m;
        std::swap(src, dst);
    }

    int count = 0;
    for (int i = 1; i + 1 < n; ++i) {
        const ClipVertex* v[3] = {&src[0], &src[i], &src[i + 1]};
        // Clipped vertices keep w = 1 under kOrtho: 1 + (1 - 1) * t.
        if (setup_triangle<Setup, kOrtho>(v, vp, cull_backfaces, material, out[count])) ++count;
    }
    return count;
}

} // namespace

int clip_and_setup(const ClipVertex tri[3], const Viewport& vp, bool cull_backfaces, u32 material,
                   TriSetup* out) {
    return clip_and_setup_impl(tri, vp, cull_backfaces, material, out);
}

int clip_and_setup_depth(const ClipVertex tri[3], const Viewport& vp, bool cull_backfaces, DepthSetup* out) {
    return clip_and_setup_impl(tri, vp, cull_backfaces, 0u, out);
}

int clip_and_setup_depth_ortho(const ClipVertex tri[3], const Viewport& vp, bool cull_backfaces,
                               DepthSetup* out) {
    return clip_and_setup_impl<DepthSetup, true>(tri, vp, cull_backfaces, 0u, out);
}

bool triangle_may_cover(const DepthSetup& t, i32 px0, i32 py0, i32 extent, i32 sample_margin) {
    const i64 span = extent - 1;
    for (int k = 0; k < 3; ++k) {
        const i64 e = t.a[k] * px0 + t.b[k] * py0 + t.c[k];
        // a, b are per pixel (16x per sub-pixel step): a sample `margin` sub-pixels away adds at
        // most (|a| + |b|) / 16 * margin.
        const i64 reach = (std::abs(t.a[k]) + std::abs(t.b[k])) / kSubpixel * sample_margin;
        const i64 e_max = e + std::max<i64>(t.a[k], 0) * span + std::max<i64>(t.b[k], 0) * span + reach;
        if (e_max < 0) return false;
    }
    return true;
}

namespace {

// Edge state for one 8x8 block in 32-bit lanes. Only edges that actually cross the block are
// kept; for those, every value inside the block lies in [lo, hi] with lo < 0 <= hi and
// hi - lo <= 14 * 2^23, so they fit in int32 and the per-pixel test vectorizes at full width.
struct BlockEdges {
    i32 e[3], a[3], b[3];
};

// Rows y_first..y_last of one 8x8 block, stored as 64 consecutive elements (block-linear tile
// layout): rows outside the triangle's bounding box are skipped (most triangles of dense meshes are
// a few pixels tall). The row loop has a fixed trip count of 8, 32-bit lanes and branch-free
// selects: compilers auto-vectorize it at full width. kEdgeTest=false is the trivially-accepted
// fast path (block fully inside the triangle). kWriteId=false is the depth-only variant (shadow
// maps); `vis` is unused then. z_block is the depth at the block's first sample point.
template <bool kEdgeTest, bool kWriteId>
TW_FORCEINLINE void raster_block(float z_block, float dzdx, float dzdy, u32 id, const BlockEdges& be,
                                 i32 y_first, i32 y_last, float* TW_RESTRICT d, u32* TW_RESTRICT vis) {
    // Copy everything into locals: stores through `vis` (u32) may legally alias i32 fields of `be`,
    // which would force reloads every iteration and block vectorization.
    const i32 a0 = be.a[0], a1 = be.a[1], a2 = be.a[2];
    const i32 b0 = be.b[0], b1 = be.b[1], b2 = be.b[2];
    const i32 c0 = be.e[0], c1 = be.e[1], c2 = be.e[2];
    // One flat loop over the rows' elements, x and y derived from the index as for a whole block:
    // nested loops let the compiler round dzdy * y once per row instead of fusing it into a
    // multiply-add with the rest of z, which changes depth bits.
    const u32 i_end = u32(y_last + 1) * kBlockSize;
    for (u32 i = u32(y_first) * kBlockSize; i < i_end; ++i) {
        const i32 x = i32(i % kBlockSize);
        const i32 y = i32(i / kBlockSize);
        const float z = z_block + dzdx * float(x) + dzdy * float(y);
        // Unconditional loads first: `pass ? id : vis[i]` would otherwise become a branch around a
        // conditional load, which defeats vectorization.
        const float old_z = d[i];
        bool pass = z > old_z;
        if constexpr (kEdgeTest) {
            const i32 inside = (c0 + a0 * x + b0 * y) | (c1 + a1 * x + b1 * y) | (c2 + a2 * x + b2 * y);
            pass = pass & (inside >= 0);
        }
        d[i] = pass ? z : old_z;
        if constexpr (kWriteId) {
            const u32 old_id = vis[i];
            vis[i] = pass ? id : old_id;
        }
    }
}

constexpr i32 kBlock = i32(kBlockSize);

// Depth plane of `t` at screen point (x, y).
TW_FORCEINLINE float depth_at(const DepthSetup& t, float x, float y) {
    return t.z[0] + t.z[1] * (x - t.ox) + t.z[2] * (y - t.oy);
}

// What a triangle's raster loops over one tile share: the tile-clamped pixel range (begin rounded
// down to whole blocks) and, per sample (kSampleOffsets* in 1/16 pixel from the pixel centre), the
// exact integer shift of each edge constant and the sample point relative to the pixel corner.
// kSamples == 1 with a zero offset is the plain pixel-centre path.
template <u32 kSamples>
struct TileSpan {
    i32 x_begin, y_begin, x_end, y_end;
    i64 dc[kSamples][3];
    float sx[kSamples], sy[kSamples];
};
template <u32 kSamples>
TW_FORCEINLINE TileSpan<kSamples> tile_span(const DepthSetup& t, i32 tile_x0, i32 tile_y0) {
    const i32(*offs)[2] = sample_offsets(kSamples);
    TileSpan<kSamples> r;
    r.x_begin = std::max(t.min_x, tile_x0) & ~(kBlock - 1);
    r.y_begin = std::max(t.min_y, tile_y0) & ~(kBlock - 1);
    r.x_end = std::min(t.max_x, tile_x0 + i32(kTileSize) - 1);
    r.y_end = std::min(t.max_y, tile_y0 + i32(kTileSize) - 1);
    for (u32 s = 0; s < kSamples; ++s) {
        for (int k = 0; k < 3; ++k)
            r.dc[s][k] = t.a[k] / kSubpixel * offs[s][0] + t.b[k] / kSubpixel * offs[s][1];
        r.sx[s] = 0.5f + float(offs[s][0]) / float(kSubpixel); // exact: multiples of 1/16
        r.sy[s] = 0.5f + float(offs[s][1]) / float(kSubpixel);
    }
    return r;
}

// Classifies the 8x8 block whose edge functions at its first pixel are e (+ the sample's shift dc)
// against the triangle. Returns false if no pixel can be inside; `accept` if every pixel is.
// `be` receives the edges that cross the block; edges passing everywhere keep zero coefficients.
TW_FORCEINLINE bool classify_block(const DepthSetup& t, const i64 (&e)[3], const i64 (&dc)[3], BlockEdges& be,
                                   bool& accept) {
    constexpr i32 kSpan = kBlock - 1;
    bool reject = false;
    accept = true;
    for (int k = 0; k < 3; ++k) {
        const i64 es = e[k] + dc[k];
        const i64 lo = es + std::min<i64>(t.a[k], 0) * kSpan + std::min<i64>(t.b[k], 0) * kSpan;
        const i64 hi = es + std::max<i64>(t.a[k], 0) * kSpan + std::max<i64>(t.b[k], 0) * kSpan;
        reject |= hi < 0;
        accept &= lo >= 0;
        if (lo < 0) { // edge crosses the block (if not rejected): keep it, it fits in int32
            be.e[k] = i32(es);
            be.a[k] = i32(t.a[k]);
            be.b[k] = i32(t.b[k]);
        }
    }
    return !reject;
}

// Rasterizes into kSamples planes (see TileSpan). Per sample the edge constants shift by exact
// integers and the depth plane is evaluated at the shifted point.
// Hierarchical depth reject (see raster_triangle_samples_in_tile_bounded): whether the
// triangle's depth over rows y_first..y_last of a block, z_block + dzdx x + dzdy y for x in 0..7,
// stays at or behind `bound`, so that no sample can pass the GREATER test. The plane is evaluated
// at the four corners (rounding is monotone, so the per-pixel values lie between them up to how
// the compiler fuses the multiply-adds) and raised by a relative 2^-19, far more than that.
TW_FORCEINLINE bool block_occluded(float z_block, float dzdx, float dzdy, i32 y_first, i32 y_last,
                                   float bound) {
    const float x1 = float(kBlockSize - 1), ya = float(y_first), yb = float(y_last);
    const float zmax = std::max(std::max(z_block + dzdy * ya, z_block + dzdx * x1 + dzdy * ya),
                                std::max(z_block + dzdy * yb, z_block + dzdx * x1 + dzdy * yb));
    return zmax + std::fabs(zmax) * (1.0f / 524288.0f) <= bound;
}

// Smallest depth stored in one 8x8 block. Depths are never negative (cleared to 0, only ever
// raised), so their bit patterns order like the values: a fixed-trip integer min, which
// vectorizes (a float one is a chain of dependent selects without fast-math).
TW_FORCEINLINE float block_min_depth(const float* TW_RESTRICT d) {
    u32 bits[kBlockPixels];
    std::memcpy(bits, d, sizeof bits);
    u32 m = ~0u;
    for (u32 i = 0; i < kBlockPixels; ++i) m = std::min(m, bits[i]);
    float r;
    std::memcpy(&r, &m, sizeof r);
    return r;
}

// kBounds: keep and use block_min (a separate instantiation, so the plain path is unchanged: the
// bookkeeping costs more than it saves in scenes of small triangles).
template <bool kWriteId, u32 kSamples, bool kBounds = false>
void raster_in_tile(const DepthSetup& t, u32 id, i32 tile_x0, i32 tile_y0, float* const* tile_depth,
                    u32* const* tile_visibility, float* const* block_min = nullptr) {
    const TileSpan<kSamples> span = tile_span<kSamples>(t, tile_x0, tile_y0);
    const i32 x_end = span.x_end, y_end = span.y_end;

    // Small triangles (common in shadow maps and in the distance) cover only a few pixels: test
    // those pixels directly instead of running whole 8x8 blocks. Same exact edge functions and
    // the same depth expression as raster_block, so the result does not depend on the path.
    const i32 px_begin = std::max(t.min_x, tile_x0), py_begin = std::max(t.min_y, tile_y0);
    if (x_end - px_begin < 3 && y_end - py_begin < 3) {
        for (i32 py = py_begin; py <= y_end; ++py)
            for (i32 px = px_begin; px <= x_end; ++px) {
                i64 e[3];
                for (int k = 0; k < 3; ++k) e[k] = t.a[k] * px + t.b[k] * py + t.c[k];
                const i32 bx = px & ~(kBlock - 1), by = py & ~(kBlock - 1);
                const usize i = tile_local_index(u32(px - tile_x0), u32(py - tile_y0));
                for (u32 s = 0; s < kSamples; ++s) {
                    bool inside = true;
                    for (int k = 0; k < 3; ++k) inside &= e[k] + span.dc[s][k] >= 0;
                    if (!inside) continue;
                    const float z_block = depth_at(t, float(bx) + span.sx[s], float(by) + span.sy[s]);
                    const float z = z_block + t.z[1] * float(px - bx) + t.z[2] * float(py - by);
                    if (z > tile_depth[s][i]) {
                        tile_depth[s][i] = z;
                        if constexpr (kWriteId) tile_visibility[s][i] = id;
                    }
                }
            }
        return;
    }

    for (i32 by = span.y_begin; by <= y_end; by += kBlock) {
        // Rows of this block within the bounding box: no sample of the others is inside (the same
        // bound the small-triangle path above relies on).
        const i32 y_first = std::max(py_begin - by, 0), y_last = std::min(y_end - by, kBlock - 1);
        for (i32 bx = span.x_begin; bx <= x_end; bx += kBlock) {
            i64 e[3];
            for (int k = 0; k < 3; ++k) e[k] = t.a[k] * bx + t.b[k] * by + t.c[k];
            const usize block = tile_local_index(u32(bx - tile_x0), u32(by - tile_y0));
            for (u32 s = 0; s < kSamples; ++s) {
                BlockEdges be{};
                bool accept;
                if (!classify_block(t, e, span.dc[s], be, accept)) continue;
                const float z_block = depth_at(t, float(bx) + span.sx[s], float(by) + span.sy[s]);
                if constexpr (kBounds) {
                    if (block_occluded(z_block, t.z[1], t.z[2], y_first, y_last,
                                       block_min[s][block / kBlockPixels]))
                        continue;
                }
                u32* vis = kWriteId ? tile_visibility[s] + block : nullptr;
                if (accept)
                    raster_block<false, kWriteId>(z_block, t.z[1], t.z[2], id, be, y_first, y_last,
                                                  tile_depth[s] + block, vis);
                else
                    raster_block<true, kWriteId>(z_block, t.z[1], t.z[2], id, be, y_first, y_last,
                                                 tile_depth[s] + block, vis);
                if constexpr (kBounds)
                    block_min[s][block / kBlockPixels] = block_min_depth(tile_depth[s] + block);
            }
        }
    }
}

// Transparent coverage of one 8x8 block for one sample: sets `bit` in mask[i] where the sample is
// inside the triangle and nearer than the opaque surface. Same lanes, depth expression and edge
// test as raster_block, fixed trip count and branch-free.
template <bool kEdgeTest>
TW_FORCEINLINE void cover_block(float z_block, float dzdx, float dzdy, const BlockEdges& be,
                                const float* TW_RESTRICT d, u8* TW_RESTRICT mask, u8 bit) {
    const i32 a0 = be.a[0], a1 = be.a[1], a2 = be.a[2];
    const i32 b0 = be.b[0], b1 = be.b[1], b2 = be.b[2];
    const i32 c0 = be.e[0], c1 = be.e[1], c2 = be.e[2];
    for (u32 i = 0; i < kBlockPixels; ++i) {
        const i32 x = i32(i % kBlockSize);
        const i32 y = i32(i / kBlockSize);
        const float z = z_block + dzdx * float(x) + dzdy * float(y);
        bool pass = z > d[i];
        if constexpr (kEdgeTest) {
            const i32 inside = (c0 + a0 * x + b0 * y) | (c1 + a1 * x + b1 * y) | (c2 + a2 * x + b2 * y);
            pass = pass & (inside >= 0);
        }
        mask[i] = u8(mask[i] | (pass ? bit : u8(0)));
    }
}

// Plain coverage of one 8x8 block (raster_cover_in_tile): cover and depth where inside.
template <bool kEdgeTest>
TW_FORCEINLINE void plain_cover_block(float z_block, float dzdx, float dzdy, const BlockEdges& be,
                                      u8* TW_RESTRICT cover, float* TW_RESTRICT d) {
    const i32 a0 = be.a[0], a1 = be.a[1], a2 = be.a[2];
    const i32 b0 = be.b[0], b1 = be.b[1], b2 = be.b[2];
    const i32 c0 = be.e[0], c1 = be.e[1], c2 = be.e[2];
    for (u32 i = 0; i < kBlockPixels; ++i) {
        const i32 x = i32(i % kBlockSize);
        const i32 y = i32(i / kBlockSize);
        const float z = z_block + dzdx * float(x) + dzdy * float(y);
        bool pass = true;
        if constexpr (kEdgeTest) {
            const i32 inside = (c0 + a0 * x + b0 * y) | (c1 + a1 * x + b1 * y) | (c2 + a2 * x + b2 * y);
            pass = inside >= 0;
        }
        const float old_z = d[i];
        const u8 old_c = cover[i];
        d[i] = pass ? z : old_z;
        cover[i] = pass ? u8(1) : old_c;
    }
}

// Inserts a fragment into pixel i's list, keeping the kMaxFragments nearest sorted nearest first.
TW_FORCEINLINE void insert_fragment(const FragmentTile& ft, usize i, float z, u32 id, u8 mask) {
    const u32 n = ft.count[i];
    u32 p = 0;
    for (; p < n; ++p) {
        const float zp = ft.depth[p * kTilePixels + i];
        if (z > zp || (z == zp && id < ft.id[p * kTilePixels + i])) break;
    }
    if (p == kMaxFragments) return; // behind all kept fragments of a full list
    for (u32 l = std::min(n, kMaxFragments - 1); l > p; --l) {
        ft.depth[l * kTilePixels + i] = ft.depth[(l - 1) * kTilePixels + i];
        ft.id[l * kTilePixels + i] = ft.id[(l - 1) * kTilePixels + i];
        ft.mask[l * kTilePixels + i] = ft.mask[(l - 1) * kTilePixels + i];
    }
    ft.depth[p * kTilePixels + i] = z;
    ft.id[p * kTilePixels + i] = id;
    ft.mask[p * kTilePixels + i] = mask;
    ft.count[i] = u8(std::min(n + 1, kMaxFragments));
}

template <u32 kSamples>
void fragments_in_tile(const DepthSetup& t, u32 id, i32 tile_x0, i32 tile_y0, const float* const* opaque,
                       const FragmentTile& out) {
    const TileSpan<kSamples> span = tile_span<kSamples>(t, tile_x0, tile_y0);
    for (i32 by = span.y_begin; by <= span.y_end; by += kBlock) {
        for (i32 bx = span.x_begin; bx <= span.x_end; bx += kBlock) {
            i64 e[3];
            for (int k = 0; k < 3; ++k) e[k] = t.a[k] * bx + t.b[k] * by + t.c[k];
            const usize block = tile_local_index(u32(bx - tile_x0), u32(by - tile_y0));
            alignas(64) u8 mask[kBlockPixels] = {};
            bool any = false;
            for (u32 s = 0; s < kSamples; ++s) {
                BlockEdges be{};
                bool accept;
                if (!classify_block(t, e, span.dc[s], be, accept)) continue;
                any = true;
                const float z_block = depth_at(t, float(bx) + span.sx[s], float(by) + span.sy[s]);
                const u8 bit = u8(1u << s);
                if (accept)
                    cover_block<false>(z_block, t.z[1], t.z[2], be, opaque[s] + block, mask, bit);
                else
                    cover_block<true>(z_block, t.z[1], t.z[2], be, opaque[s] + block, mask, bit);
            }
            if (!any) continue;
            // Sort key: depth at the pixel centre (also for fragments that miss the centre sample).
            const float zc = depth_at(t, float(bx) + 0.5f, float(by) + 0.5f);
            for (u32 i = 0; i < kBlockPixels; ++i) {
                if (!mask[i]) continue;
                const i32 x = i32(i % kBlockSize), y = i32(i / kBlockSize);
                insert_fragment(out, block + i, zc + t.z[1] * float(x) + t.z[2] * float(y), id, mask[i]);
            }
        }
    }
}

} // namespace

void raster_fragments_in_tile(const DepthSetup& t, u32 id, i32 tile_x0, i32 tile_y0, u32 samples,
                              const float* const* opaque_depth, const FragmentTile& out) {
    if (samples == 1)
        fragments_in_tile<1>(t, id, tile_x0, tile_y0, opaque_depth, out);
    else
        fragments_in_tile<kMaxSamples>(t, id, tile_x0, tile_y0, opaque_depth, out);
}

void raster_cover_in_tile(const DepthSetup& t, i32 tile_x0, i32 tile_y0, u8* cover, float* depth) {
    const TileSpan<1> span = tile_span<1>(t, tile_x0, tile_y0);
    for (i32 by = span.y_begin; by <= span.y_end; by += kBlock)
        for (i32 bx = span.x_begin; bx <= span.x_end; bx += kBlock) {
            i64 e[3];
            for (int k = 0; k < 3; ++k) e[k] = t.a[k] * bx + t.b[k] * by + t.c[k];
            BlockEdges be{};
            bool accept;
            if (!classify_block(t, e, span.dc[0], be, accept)) continue;
            const usize block = tile_local_index(u32(bx - tile_x0), u32(by - tile_y0));
            const float z_block = depth_at(t, float(bx) + span.sx[0], float(by) + span.sy[0]);
            if (accept)
                plain_cover_block<false>(z_block, t.z[1], t.z[2], be, cover + block, depth + block);
            else
                plain_cover_block<true>(z_block, t.z[1], t.z[2], be, cover + block, depth + block);
        }
}

void raster_triangle_in_tile(const DepthSetup& t, u32 id, i32 tile_x0, i32 tile_y0, float* tile_depth,
                             u32* tile_visibility) {
    raster_in_tile<true, 1>(t, id, tile_x0, tile_y0, &tile_depth, &tile_visibility);
}

void raster_triangle_samples_in_tile(const DepthSetup& t, u32 id, i32 tile_x0, i32 tile_y0, u32 samples,
                                     float* const* tile_depth, u32* const* tile_visibility) {
    if (samples == 1)
        raster_in_tile<true, 1>(t, id, tile_x0, tile_y0, tile_depth, tile_visibility);
    else
        raster_in_tile<true, kMaxSamples>(t, id, tile_x0, tile_y0, tile_depth, tile_visibility);
}

void raster_triangle_samples_in_tile_bounded(const DepthSetup& t, u32 id, i32 tile_x0, i32 tile_y0,
                                             u32 samples, float* const* tile_depth,
                                             u32* const* tile_visibility, float* const* block_min) {
    if (samples == 1)
        raster_in_tile<true, 1, true>(t, id, tile_x0, tile_y0, tile_depth, tile_visibility, block_min);
    else
        raster_in_tile<true, kMaxSamples, true>(t, id, tile_x0, tile_y0, tile_depth, tile_visibility,
                                                block_min);
}

void raster_depth_in_tile(const DepthSetup& t, i32 tile_x0, i32 tile_y0, float* tile_depth) {
    u32* no_vis = nullptr;
    raster_in_tile<false, 1>(t, 0, tile_x0, tile_y0, &tile_depth, &no_vis);
}

} // namespace tw
