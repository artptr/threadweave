#pragma once

#include "core/aligned_array.hpp"
#include "math/mat4.hpp"
#include "render/framebuffer.hpp"
#include "render/mesh.hpp"
#include "render/raster.hpp"
#include "render/shading.hpp"

#include <span>
#include <vector>

namespace tw {

class JobSystem;

struct MeshInstance {
    const Mesh* mesh = nullptr;
    Mat4 model = Mat4::identity(); // rotation + translation + uniform scale only
    u32 material = kMaterialMetal; // index into Lighting::materials (or default_materials())
};

struct Camera {
    Vec3 position{0, 0, 5};
    Vec3 target{0, 0, 0};
    Vec3 up{0, 1, 0};
    float fovy_radians = 1.0f;
    float near_z = 0.05f;
};

struct FrameStats {
    double transform_ms = 0, setup_ms = 0, raster_ms = 0, total_ms = 0; // wall clock
    // CPU time summed over all tile jobs (all threads); splits raster_ms into its two halves.
    double raster_cpu_ms = 0, shade_cpu_ms = 0;
    u32 triangles_in = 0;    // submitted
    u32 triangles_setup = 0; // survived culling/clipping (after fan split)
    u32 setup_chunks = 0;
};

// Sort-middle tiled renderer:
//   1. transform   parallel over vertices (SoA streams, auto-vectorized)
//   2. setup+bin   parallel over triangle chunks; each chunk clips, sets up and bins its own
//                  triangles into per-(chunk, tile) lists: no atomics, no shared writes
//   3. raster      parallel over 64x64 tiles; each tile walks bins in chunk order (= submission
//                  order, so output is identical for any thread count), fills a depth+visibility
//                  buffer, then shades every visible pixel exactly once (deferred, no overdraw cost)
class Pipeline {
public:
    explicit Pipeline(JobSystem& jobs) : jobs_(jobs) {}

    void render(std::span<const MeshInstance> instances, const Camera& camera, const Lighting& lighting,
                Framebuffer& fb);

    const FrameStats& stats() const { return stats_; }

private:
    struct InstanceRange {
        u32 first_vertex, first_triangle, end_triangle;
    };

    void transform(std::span<const MeshInstance> instances, const Mat4& view_proj);
    void setup_and_bin(std::span<const MeshInstance> instances, const Viewport& vp, u32 tiles_x, u32 tiles);
    void raster_and_shade(Framebuffer& fb, const ShadeFrame& shade);

    JobSystem& jobs_;
    FrameStats stats_;

    // Transformed vertices, SoA: clip position, world position, world normal.
    AlignedArray<float> cx_, cy_, cz_, cw_;
    AlignedArray<float> wx_, wy_, wz_;
    AlignedArray<float> nx_, ny_, nz_;

    std::vector<InstanceRange> ranges_;
    u32 chunk_grain_ = 0;
    u32 chunks_ = 0;
    std::vector<std::vector<TriSetup>> chunk_setups_; // [chunk] -> setups
    std::vector<const TriSetup*> chunk_ptrs_;         // [chunk] -> chunk_setups_[chunk].data()
    std::vector<std::vector<u32>> bins_;              // [chunk * tiles + tile] -> local setup indices
    AlignedArray<double> tile_cpu_ms_;                // [tile * 2 + {0: raster, 1: shade}]
};

} // namespace tw
