#pragma once

#include "core/aligned_array.hpp"
#include "core/types.hpp"
#include "math/vec.hpp"
#include "render/raster.hpp"
#include "render/shading.hpp"

#include <span>
#include <unordered_map>
#include <vector>

namespace tw {

class JobSystem;
struct MeshInstance;
struct Mesh;

// Cached depth of static shadow casters for the sun cascades (ShadowSettings::cache_static).
//
// Each cascade has a texel grid fixed in light space (texel size `texel`; global texel x =
// lx / texel, y = -ly / texel, map y pointing down) cut into 64x64 tiles. The cache keeps the
// tiles of the cascade's window plus a one-tile ring around it, in (T + 2)^2 slots for T tiles per
// window side, slot (gx mod (T + 2), gy mod (T + 2)). A tile is rendered from the static casters
// overlapping it, in coordinates relative to a whole-tile origin, so its depth is a pure
// function of its global tile and the casters, whenever it is rendered.
class ShadowCache {
public:
    // Where cascade c's window lies: its first tile in global tile coordinates, and the texel grid.
    struct Window {
        i32 tx0 = 0, ty0 = 0;
        float texel = 0.0f, inv_texel = 0.0f;
    };

    explicit ShadowCache(JobSystem& jobs) : jobs_(jobs) {}

    // The static casters and the light basis; recomputes their light-space bounds (and drops every
    // tile) when either changed. False if there are none (no caching this frame).
    bool set_casters(std::span<const MeshInstance> casters, u64 version, Vec3 right, Vec3 up, Vec3 fwd);
    // Light-space depth extent of the static casters (valid after set_casters returned true).
    float d_min() const { return d_min_; }
    float d_max() const { return d_max_; }

    // Brings cascade windows `win[0..cascades)` (res texels per side) up to date: renders every
    // window tile not cached now, and up to `prefetch` tiles of the rings ahead. Depth of a texel
    // at light depth d is min((d_far - d) * inv_range, 1), as in the frame's maps. Changing
    // res, a cascade's texel size, d_far, inv_range or far_from drops the affected tiles.
    // Returns the number of tiles rendered.
    u32 update(u32 cascades, u32 res, const Window* win, float d_far, float inv_range, u32 far_from,
               u32 prefetch);

    // Cached depth of global tile (gx, gy) of cascade c, block-linear (kTilePixels floats). The
    // tile must lie in the cascade's current window.
    const float* tile(u32 c, i32 gx, i32 gy) const;

private:
    struct Caster {
        const MeshInstance* inst;
        float x0, x1, y0, y1; // light-space bounds (x right, y up), of both stand-ins
    };
    struct Cascade {
        u32 side = 0; // slots per side (window tiles + 2)
        float texel = 0.0f;
        AlignedArray<float> depth; // [slot][kTilePixels]
        std::vector<i64> key;      // [slot] -> packed global tile held, or kEmpty
    };
    struct Pending {
        i32 gx, gy;
    };
    void render_tiles(u32 c, const Window& w, std::span<const Pending> tiles, u32 far_from);
    usize slot(const Cascade& cc, i32 gx, i32 gy) const;
    static i64 pack(i32 gx, i32 gy) { return (i64(gx) << 32) | i64(u32(gy)); }
    static constexpr i64 kEmpty = INT64_MIN;

    JobSystem& jobs_;
    std::vector<Caster> casters_;
    std::unordered_map<const Mesh*, std::pair<Vec3, Vec3>> mesh_bounds_; // local AABB per mesh
    const MeshInstance* casters_data_ = nullptr;
    usize casters_size_ = 0;
    u64 version_ = ~0ull;
    Vec3 right_{}, up_{}, fwd_{};
    float d_min_ = 0.0f, d_max_ = 0.0f;
    float d_far_ = 0.0f, inv_range_ = 0.0f;
    u32 res_ = 0, far_from_ = 0;
    Cascade cascades_[kMaxShadowCascades];

    // Rendering scratch (kept between calls: no allocation once warm).
    struct Range {
        const Mesh* mesh;
        u32 instance; // into casters_
        u32 first_vertex, first_triangle, end_triangle;
    };
    std::vector<Range> ranges_;
    std::vector<u32> candidates_;
    AlignedArray<float> lx_, ly_, ld_;
    std::vector<AlignedArray<DepthSetup>> setups_; // [chunk]
    std::vector<std::vector<u32>> bins_;           // [chunk * tiles + tile]
    std::vector<i32> tile_index_;                  // [local tile] -> index into the pending list, or -1
    std::vector<Pending> pending_;
};

} // namespace tw
