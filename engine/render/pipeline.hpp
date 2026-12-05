#pragma once

#include "core/aligned_array.hpp"
#include "math/mat4.hpp"
#include "render/bloom.hpp"
#include "render/framebuffer.hpp"
#include "render/heightfield.hpp"
#include "render/mesh.hpp"
#include "render/raster.hpp"
#include "render/shading.hpp"
#include "render/shadow_cache.hpp"
#include "render/ssao.hpp"

#include <array>
#include <span>
#include <vector>

namespace tw {

class JobSystem;

struct MeshInstance {
    const Mesh* mesh = nullptr;
    Mat4 model = Mat4::identity(); // rotation + translation + uniform scale only
    u32 material = kMaterialMetal; // index into Lighting::materials (or default_materials())
    // A transparent material (MaterialDesc::blend) casts no shadow, unless shadow_mesh is set.
    // Optional lower-detail stand-in that casts this instance's shadows (same transform). Shadow
    // maps rarely resolve fine tessellation, and every caster is set up once per map it touches,
    // so a proxy saves most of the shadow cost of dense meshes. nullptr: `mesh` casts itself.
    // A proxy should not extend beyond the mesh (inscribed), or it shadows the mesh's own surface.
    const Mesh* shadow_mesh = nullptr;
    bool casts_shadow = true; // false: neither the mesh nor shadow_mesh casts
    // Static casters only (Pipeline::render's static_casters): a coarser stand-in cast in the
    // cascades from ShadowSettings::far_from on. nullptr: the same as nearer.
    const Mesh* shadow_mesh_far = nullptr;
    // A sea surface: the transform puts each vertex at the height of Lighting::sea at its x, z
    // (sea_height; the mesh's own y and normals are ignored). Needs Lighting::sea.
    bool sea_surface = false;
    // Ground that moves with the camera: the transform puts each vertex at the height of this
    // field at its world x, z (the mesh's own y and normals are ignored), leaving out detail finer
    // than the mesh resolves at its distance (HeightField::sample's footprint, the vertex's distance
    // from the eye times `height_spacing`).
    const HeightField* height_field = nullptr;
    float height_spacing = 0.02f;
    // Also among Pipeline::render's static_casters: while the shadow cache is in use
    // (ShadowSettings::cache_static), its sun shadow comes from the cache and it casts only into
    // point-light maps. Without the cache it casts into the cascades as usual.
    bool sun_cached = false;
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
    double shadow_ms = 0; // wall clock: shadow map setup + raster (sun cascades + point cubes)
    double ao_ms = 0;     // wall clock: SSAO passes (part of raster_ms; 0 when AO is off)
    double shafts_ms = 0; // wall clock: light shaft passes (part of raster_ms; 0 when off)
    double post_ms = 0;   // wall clock: bloom and the tonemap of the full-precision colour (0 when off)
    // CPU time summed over all tile jobs (all threads); splits raster_ms into its parts.
    double raster_cpu_ms = 0, ao_cpu_ms = 0, shade_cpu_ms = 0, shafts_cpu_ms = 0;
    u32 triangles_in = 0;    // submitted
    u32 triangles_setup = 0; // survived culling/clipping (after fan split)
    u32 setup_chunks = 0;
    u32 shadow_triangles = 0; // depth setups over all shadow maps
    // Shading evaluations (sky included): one per pixel, plus one per extra distinct triangle in
    // pixels whose MSAA samples see several, plus one per transparent fragment. Equals the pixel
    // count without MSAA and transparency.
    u32 shaded_points = 0;
    u32 transparent_tiles = 0; // tiles with transparent triangles binned
    u32 fragments = 0;         // transparent fragments kept (and shaded) over all pixels
    u32 transmit_tiles = 0;    // sun shadow tiles with coloured transmittance (ShadowSettings::transmit)
    u32 shadow_cache_tiles = 0; // static shadow tiles rendered into the cache (ShadowSettings::cache_static)
    double shadow_cache_ms = 0; // wall clock: rendering them (part of shadow_ms)
};

// Sort-middle tiled renderer:
//   1. transform   parallel over vertices (SoA streams, auto-vectorized)
//   2. setup+bin   parallel over triangle chunks; each chunk clips, sets up and bins its own
//                  triangles into per-(chunk, tile) lists: no atomics, no shared writes
//   3. raster      parallel over 64x64 tiles; each tile walks bins in chunk order (= submission
//                  order, so output is identical for any thread count), fills a depth+visibility
//                  buffer, then shades every visible pixel exactly once (deferred, no overdraw cost)
//                  With a multisampled Framebuffer (4x) coverage and depth are per sample; a pixel
//                  is shaded once per distinct triangle among its samples and resolved by coverage.
//                  With Lighting::ao enabled the tile job splits: raster all tiles, SSAO (two passes
//                  over tiles at half resolution, they read depth across tile borders), then shade.
//                  Transparent triangles (MaterialDesc::blend) are binned apart and rasterized after
//                  the opaque ones of a tile into per-pixel lists of the nearest kMaxFragments
//                  fragments in front of the opaque surface; shading composites them back to front.
// When Lighting::shadow enables it, a shadow pass runs between 1 and 2: the same setup/bin and
// tiled raster, depth only, into one orthographic map per sun cascade and a cube map (six
// perspective faces) per shadowed point light (see ShadowSettings). With ShadowSettings::transmit
// transparent casters also fill per-texel colour transmittance of the sun cascades they touch.
// Lighting::shafts adds two half-resolution passes after the raster (march, blur), like SSAO.
// With full-precision colour (Lighting::bloom, or Framebuffer::enable_hdr) shading writes linear
// colour and a post pass (bloom, then tonemap and sRGB) fills the colour plane.
class Pipeline {
public:
    explicit Pipeline(JobSystem& jobs) : jobs_(jobs), cache_(jobs) {}

    // `static_casters`: casters that never move, for ShadowSettings::cache_static (ignored
    // otherwise). They cast through shadow_mesh if set (else mesh) with back faces like stand-ins,
    // never draw, and must not also cast through `instances`.
    void render(std::span<const MeshInstance> instances, const Camera& camera, const Lighting& lighting,
                Framebuffer& fb, std::span<const MeshInstance> static_casters = {});

    // Capture mode: renders like `render` with the camera given, but instead of lit colour fills
    // `out` (fb.width() x fb.height(), row out.stride) with each pixel's albedo, world shading
    // normal and coverage (CapturePlanes). No shadows, AO, shafts, point lights, fog or bloom; only
    // the materials and textures of `lighting` are used. For baking impostors at construction.
    void capture(std::span<const MeshInstance> instances, const Camera& camera, const Lighting& lighting,
                 Framebuffer& fb, const CapturePlanes& out);

    const FrameStats& stats() const { return stats_; }
    // Shadow cascades of the last frame (cascades == 0 if shadows were off); for tests and tools.
    const ShadowFrame& shadow_frame() const { return shadow_; }
    // Filtered SSAO of the last frame (ao == nullptr if AO was off); for tests and tools.
    const AoView& ao_view() const { return ao_view_; }

private:
    // Transformed geometry: one range per instance, then one per shadow proxy.
    struct InstanceRange {
        u32 first_vertex, first_triangle, end_triangle;
        const Mesh* mesh;
        u32 instance;     // index into the submitted instances
        u32 material;     // MeshInstance::material
        bool casts;       // rendered into shadow maps (false when a proxy casts instead, or transparent)
        bool transparent; // binned into transparent_bins_
        bool cull;        // back faces are culled (not two-sided)
        bool transmits;   // a transparent caster of coloured sun shadows (ShadowSettings::transmit)
        bool textured;    // MaterialDesc::texture >= 0: setups get a CardSetup
        bool sun = true;  // casts also into the sun's cascades (false: the shadow cache holds them)
        bool sea = false; // MeshInstance::sea_surface: displaced to the sea's height
        const HeightField* ground = nullptr; // MeshInstance::height_field
        // Main view: every vertex lies outside one and the same frustum plane, so every triangle
        // fails clip_and_setup's trivial reject. Setup skips the range (same result, no gathers).
        bool offscreen = false;
    };

    void transform(std::span<const MeshInstance> instances, std::span<const MaterialDesc> materials,
                   const Mat4& view_proj, bool transmit, const Lighting& lighting, Vec3 eye);
    void assign_fragment_slots(u32 tiles);
    FragmentTile fragment_tile(u32 slot);
    void fit_shadow_cascades(const ShadowSettings& settings, Vec3 key_dir, const Camera& camera, float aspect,
                             std::span<const MeshInstance> static_casters);
    void update_shadow_cache(const ShadowSettings& settings);
    void layout_shadow_maps(const ShadowSettings& settings, const Lighting& lighting);
    void shadow_setup_and_bin(const Lighting& lighting);
    void assign_transmit_slots();
    void shadow_raster(std::span<const MaterialDesc> materials, Vec3 key_dir);
    void setup_and_bin(const Viewport& vp, u32 tiles_x, u32 tiles);
    void raster_and_shade(Framebuffer& fb, ShadeFrame& shade);
    void post_process(Framebuffer& fb, const Lighting& lighting);

    JobSystem& jobs_;
    FrameStats stats_;
    const CapturePlanes* capture_ = nullptr; // set during capture()
    // Cached static shadows (ShadowSettings::cache_static): used this frame, each cascade's
    // window, and how light space maps to each cascade's map NDC: x = (lx * s - ox) * k,
    // y = (ly * s - oy) * k (uncached: s = 1, o = the centre, k = 1 / half extent, as before).
    ShadowCache cache_;
    bool caching_ = false;
    ShadowCache::Window windows_[kMaxShadowCascades];
    struct CascadeMap {
        float s, ox, oy, k;
    };
    CascadeMap cascade_map_[kMaxShadowCascades];

    // Transformed vertices, SoA: clip position, world position, world normal.
    AlignedArray<float> cx_, cy_, cz_, cw_;
    AlignedArray<float> wx_, wy_, wz_;
    AlignedArray<float> nx_, ny_, nz_;
    AlignedArray<u8> outcode_; // main view: frustum planes each vertex is outside (vertex_outcodes)

    std::vector<InstanceRange> ranges_;
    // Transform work (see transform): segments of ranges, packed into pieces of up to kVertexGrain
    // vertices, one parallel_for over the pieces.
    struct TransformSegment {
        u32 range, begin, end; // mesh vertices [begin, end) of ranges_[range]
        u32 outcodes;          // main-view ranges: AND of the segment's vertex outcodes
    };
    std::vector<TransformSegment> segments_;
    std::vector<u32> piece_first_; // [piece] -> first segment, plus one past the last
    std::vector<Mat4> range_mvp_;  // [range] -> view_proj * model
    u32 shadow_triangles_in_ = 0; // triangles over all ranges, proxies included
    u32 chunks_ = 0;
    std::vector<AlignedArray<TriSetup>> chunk_setups_; // [chunk] -> setups
    std::vector<const TriSetup*> chunk_ptrs_;         // [chunk] -> chunk_setups_[chunk].data()
    // [chunk] -> CardSetups of the chunk's textured setups, by local index (only chunks with any
    // textured setup are filled; entries of untextured setups are left unspecified).
    std::vector<AlignedArray<CardSetup>> chunk_cards_;
    std::vector<const CardSetup*> card_ptrs_;
    std::vector<std::vector<u32>> bins_;              // [chunk * tiles + tile] -> local setup indices
    // Transparency: bins of transparent triangles (like bins_, used when any_transparent_), and for
    // each tile that has some, a slot of per-pixel fragment lists (FragmentTile).
    bool any_transparent_ = false;
    bool any_textured_ = false; // some main-view range has a textured material (chunk_cards_)
    bool any_cutout_ = false;   // some main-view range has a cutout material
    std::vector<std::vector<u32>> transparent_bins_;
    std::vector<u32> fragment_slot_; // [tile] -> slot, kNoSlot if the tile has no transparent bins
    u32 fragment_slots_ = 0;
    AlignedArray<u8> frag_count_;      // [slot][kTilePixels]
    AlignedArray<float> frag_depth_;   // [slot][kMaxFragments][kTilePixels]
    AlignedArray<u32> frag_id_;        // [slot][kMaxFragments][kTilePixels]
    AlignedArray<u8> frag_mask_;       // [slot][kMaxFragments][kTilePixels]
    AlignedArray<u32> tile_fragments_; // [tile] -> fragments kept
    AlignedArray<double> tile_cpu_ms_; // [tile * 4 + {0: raster, 1: shade, 2: ao, 3: shafts}]
    AlignedArray<u32> tile_shaded_;    // [tile] -> shading evaluations
    // SSAO planes, half resolution (see AoFrame).
    AlignedArray<float> ao_raw_, ao_, ao_depth_;
    AoView ao_view_;

    // Shadow pass. Vertices in light space (x, y across the map, d along the light).
    AlignedArray<float> lx_, ly_, ld_;
    ShadowFrame shadow_; // cascades fitted this frame; depth points into shadow_depth_
    struct ShadowMapInfo {
        u32 res, tiles_x, first_tile;
        usize depth_offset; // into shadow_depth_
    };
    std::vector<ShadowMapInfo> shadow_maps_; // sun cascades, then 6 cube faces per point slot
    std::vector<u32> shadow_tile_map_;       // shadow tile -> index into shadow_maps_
    u32 shadow_tiles_ = 0;
    u32 point_slots_ = 0;                        // shadowed point lights this frame
    u32 point_slot_light_[kMaxPointLights] = {}; // slot -> index into Lighting::points
    u32 shadow_chunks_ = 0;
    AlignedArray<float> shadow_depth_;                   // [map][tile][kTilePixels], block-linear
    std::vector<AlignedArray<DepthSetup>> shadow_setups_; // [chunk] -> setups
    std::vector<const DepthSetup*> shadow_ptrs_;
    std::vector<std::vector<u32>> shadow_bins_; // [chunk * shadow tiles + tile]
    // Coloured shadows: transparent casters' setups per chunk with what shadow_transmittance needs,
    // bins over the sun cascades' tiles (they come first in the shadow tile space), and a slot of
    // transmittance planes per tile that has any (see ShadowFrame::transmit).
    struct TransmitSetup {
        DepthSetup ds;
        Vec3 n;       // geometric normal, world space
        u32 material; // index into the material table
    };
    bool any_transmit_ = false;
    u32 sun_tiles_ = 0;
    std::vector<AlignedArray<TransmitSetup>> transmit_setups_; // [chunk] -> setups
    std::vector<std::vector<u32>> transmit_bins_;              // [chunk * sun tiles + tile]
    std::vector<u32> transmit_slot_;                           // [sun tile] -> slot or kNoTransmit
    u32 transmit_slots_ = 0;
    AlignedArray<float> transmit_; // [slot][4][kTilePixels]: depth, r, g, b

    BloomChain bloom_;
    std::array<u8, kGradedLutSize> graded_lut_{}; // sRGB table with the grade's contrast
    float graded_contrast_ = -1.0f;               // contrast graded_lut_ was built for

    // Light shafts (Lighting::shafts), half resolution like the SSAO planes.
    AlignedArray<float> shaft_raw_[3], shaft_[3], shaft_depth_;
};

} // namespace tw
