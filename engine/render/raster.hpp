#pragma once

#include "core/types.hpp"
#include "render/framebuffer.hpp"

#include <algorithm>

namespace tw {

class Texture;

// Interpolated per-vertex attributes: world-space normal (3) + world-space position (3).
inline constexpr int kAttrCount = 6;

// Sub-pixel precision of snapped vertex positions (1/16 px). Edge functions are exact integers.
inline constexpr int kSubpixelBits = 4;
inline constexpr i32 kSubpixel = 1 << kSubpixelBits;

// Clipping 3 vertices against 5 planes yields at most 8 vertices -> 6 fan triangles.
inline constexpr int kMaxClippedTriangles = 6;

// Triangles per setup chunk: enough chunks to load-balance (several per thread), few enough that
// per-tile bin walking stays cheap.
inline u32 triangle_grain(u32 triangles, unsigned threads) {
    constexpr u32 kMinTriangleGrain = 512;
    const u32 jobs = threads * 8;
    return std::max(kMinTriangleGrain, (triangles + jobs - 1) / jobs);
}

TW_FORCEINLINE float min3(float a, float b, float c) {
    return std::min(a, std::min(b, c));
}
TW_FORCEINLINE float max3(float a, float b, float c) {
    return std::max(a, std::max(b, c));
}

struct ClipVertex {
    float x, y, z, w;
    float attr[kAttrCount];
};

struct Viewport {
    u32 width = 0, height = 0;
    // Guard band half-extent in NDC units. Triangles inside it skip clipping entirely; it bounds
    // snapped coordinates so 64-bit edge functions can never overflow.
    float guard_x = 1.0f, guard_y = 1.0f;
    // Largest |sample offset| from the pixel centre, in 1/16 pixel (0: one sample at the centre).
    // The setup's pixel bbox is widened by it so triangles covering only off-centre samples stay.
    i32 sample_margin = 0;

    static Viewport make(u32 width, u32 height, u32 samples = 1);
};

// Edge functions, pixel bbox and depth plane: everything a depth-only pass (shadow maps) needs.
// Edge functions are expressed per pixel: E(px, py) = a*px + b*py + c evaluated at the pixel
// centre, with the top-left fill rule folded into c (pixel covered iff all E >= 0).
// Float planes are evaluated relative to (ox, oy): v = p[0] + p[1]*(x - ox) + p[2]*(y - oy)
// at pixel centres x = px + 0.5, y = py + 0.5.
// a and b are multiples of kSubpixel, so moving the sample point by whole 1/16-pixel steps
// (MSAA sample offsets) keeps E an exact integer.
struct DepthSetup {
    i64 a[3], b[3], c[3];
    i32 min_x, min_y, max_x, max_y; // inclusive pixel bbox, clamped to the viewport (with margin)
    float ox, oy;
    float z[3];                     // NDC depth (reverse-Z), linear in screen space
};

// Everything the rasterizer and the deferred shading pass need for one screen-space triangle.
struct TriSetup : DepthSetup {
    float inv_w[3];                 // 1/w, for perspective-correct attributes
    float attr[kAttrCount][3];      // attr/w
    u32 material;
};

// Clips a clip-space triangle against the near plane and the guard band, then emits screen-space
// setups (fan-triangulated) into `out`. Returns how many were written (0..kMaxClippedTriangles).
// Back faces (clockwise in NDC) are dropped when cull_backfaces is set; otherwise they are
// re-wound so they rasterize like front faces.
int clip_and_setup(const ClipVertex tri[3], const Viewport& vp, bool cull_backfaces, u32 material,
                   TriSetup* out);

// Same clipping and setup, emitting only edges, bbox and depth (attributes are ignored).
int clip_and_setup_depth(const ClipVertex tri[3], const Viewport& vp, bool cull_backfaces, DepthSetup* out);
// The same for a triangle with w = 1 at every vertex (orthographic: sun shadow cascades), without
// the perspective divides; identical output.
int clip_and_setup_depth_ortho(const ClipVertex tri[3], const Viewport& vp, bool cull_backfaces,
                               DepthSetup* out);

// Conservative test: false only if the triangle cannot cover any pixel centre in the square
// [px0, px0 + extent) x [py0, py0 + extent), or any sample within `sample_margin` sub-pixels of one.
bool triangle_may_cover(const DepthSetup& t, i32 px0, i32 py0, i32 extent, i32 sample_margin = 0);

// Rasterizes one triangle into the tile whose top-left pixel is (tile_x0, tile_y0): depth test
// GREATER (reverse-Z), writes depth and `id` for every covered pixel that passes.
// `tile_depth` / `tile_visibility` point at that tile's kTilePixels elements in block-linear
// layout (see tile_local_index / Framebuffer::tile_depth). Processes whole 8x8 blocks.
void raster_triangle_in_tile(const DepthSetup& t, u32 id, i32 tile_x0, i32 tile_y0, float* tile_depth,
                             u32* tile_visibility);

// 8x8 blocks per tile: the size of one per-sample `block_min` plane (below).
inline constexpr u32 kTileBlocks = kTilePixels / kBlockPixels;

// Multisampled variant: `samples` (1 or kMaxSamples) planes per tile, sample s at the pixel centre
// plus sample_offsets(samples)[s] / 16. Same exact edge functions and depth expression per sample
// as the single-sample path (samples == 1 gives identical output). Planes are block-linear tiles.
void raster_triangle_samples_in_tile(const DepthSetup& t, u32 id, i32 tile_x0, i32 tile_y0, u32 samples,
                                     float* const* tile_depth, u32* const* tile_visibility);

// The same with hierarchical depth bounds (Lighting::depth_bounds). `block_min`: per sample
// kTileBlocks floats, all 0 when the tile's depth is cleared and then left to these calls, a
// lower bound on the depth stored in each 8x8 block (in block-linear order). A block where the
// triangle cannot be nearer than that is skipped. Identical output, less work where large
// triangles hide each other; a separate entry point, so the plain path is unchanged.
void raster_triangle_samples_in_tile_bounded(const DepthSetup& t, u32 id, i32 tile_x0, i32 tile_y0,
                                             u32 samples, float* const* tile_depth,
                                             u32* const* tile_visibility, float* const* block_min);

// Alpha-tested ("cutout") coverage: a sample counts only where the texel of the triangle's
// texture under it has alpha >= the texture's cutoff, so a card shows the silhouette painted on
// it. Texture coordinates come from screen planes like TriSetup's attributes (relative to the
// setup's origin ox, oy): u = plane(u_w) / plane(inv_w), likewise v. Each 8x8 block tests the
// nearest texel of one mip level, chosen from the coordinates' derivatives at the block's centre;
// per-sample tests antialias the silhouette like any edge.
struct CutoutTest {
    float u_w[3], v_w[3], inv_w[3];
    const Texture* texture;
};

// raster_triangle_samples_in_tile (block_min nullptr) or its depth-bounds variant, with the
// cutout test. Same edge functions and depth expression; a sample passing them still needs the
// alpha test.
void raster_cutout_samples_in_tile(const DepthSetup& t, const CutoutTest& cut, u32 id, i32 tile_x0, i32 tile_y0,
                                   u32 samples, float* const* tile_depth, u32* const* tile_visibility,
                                   float* const* block_min);

// Depth-only variant (shadow maps): depth test GREATER, writes depth only.
void raster_depth_in_tile(const DepthSetup& t, i32 tile_x0, i32 tile_y0, float* tile_depth);

// Coverage without a depth test (coloured shadows): for every pixel centre of the tile inside the
// triangle, sets cover[i] = 1 and depth[i] to the triangle's depth there; other pixels are left as
// they are. Same exact edge functions and depth expression as raster_depth_in_tile. Both arrays
// hold kTilePixels elements, block-linear; the caller visits the triangle's bbox and resets cover.
void raster_cover_in_tile(const DepthSetup& t, i32 tile_x0, i32 tile_y0, u8* cover, float* depth);

// Order-independent transparency: per pixel, the kMaxFragments nearest transparent fragments
// that lie in front of the opaque surface in at least one sample, sorted nearest first by
// (depth at the pixel centre descending, triangle id ascending). Keeping the k nearest of a set
// under a total order does not depend on the order fragments arrive in, so the lists are
// deterministic; fragments beyond the k nearest are dropped (they are the most occluded ones).
inline constexpr u32 kMaxFragments = 4;

// One tile's fragment lists. Layer l of tile-local pixel i (block-linear, see tile_local_index)
// is element l * kTilePixels + i of depth, id and mask.
struct FragmentTile {
    u8* count;    // [kTilePixels] fragments kept, 0..kMaxFragments
    float* depth; // [kMaxFragments][kTilePixels] reverse-Z depth at the pixel centre
    u32* id;      // [kMaxFragments][kTilePixels] triangle id (as in the visibility buffer)
    u8* mask;     // [kMaxFragments][kTilePixels] bit s: sample s is covered and in front of the
                  // opaque surface of that sample (never 0 for a kept fragment)
};

// Rasterizes a transparent triangle into the fragment lists of one tile (count cleared to 0
// beforehand). Coverage per sample uses the same exact edge functions and depth expression as
// raster_triangle_samples_in_tile; a sample counts only where the triangle is nearer than
// `opaque_depth[s]` (the tile's finished opaque depth planes). Depth and visibility are not written.
void raster_fragments_in_tile(const DepthSetup& t, u32 id, i32 tile_x0, i32 tile_y0, u32 samples,
                              const float* const* opaque_depth, const FragmentTile& out);

} // namespace tw
