#pragma once

#include "core/types.hpp"
#include "math/vec.hpp"
#include "render/raster.hpp"
#include "render/texture.hpp"

#include <span>

namespace tw {

struct SeaModel;

// How a material is shaded. Each model reads the MaterialDesc fields noted next to it.
enum class ShadingModel : u32 {
    kMetal,    // base, specular, rim_color * rim (fresnel-ish rim)
    kChecker,  // base * checker tone, specular; contact shadow under the origin
    kTerrain,  // base tints grass/rock/sand/snow; param[0] beach top height, param[1] snow line
    kWater,    // base = deep colour, specular; param[0] reflectance at normal incidence;
               // animated waves (Lighting::time) reflecting the sky
    kStone,    // base, specular, marble veins; param[2] > 0 adds polar floor tiles around
               // (param[0], param[1]) with ring spacing param[2] and param[3] tiles in the first ring
    kFoliage,  // base, specular; wrapped diffuse and low-frequency colour variation.
               // param[0] > 0: sunlight shining through backlit leaves (translucency);
               // param[1] > 0: blotches tinted towards rim_color by that much;
               // param[2] > 0: leaf clumps of that strength (shading-normal jitter, and light/dark
               // albedo when param[1] > 0 too);
               // param[3] > 0: thin leaves (two-sided blades): key light falling on the far side
               // passes through the blade, tinted yellow-green, by that much. Their shadow lookup
               // is on the side the light comes from.
    kMatte,    // base, specular
    kCrystal,  // base, specular, rim_color * rim; param[0] self-illumination. Blended (kAlpha), it turns
               // opaque towards grazing angles and tints what it transmits by base
    kEmissive, // base * param[0] glow plus a white-hot core of strength param[1]; unlit. Blended, its
               // opacity falls towards the silhouette (thinner there)

    // base = stone, specular; masonry of param[0]-high courses of param[1]-long blocks (a paving
    // grid on top faces), per-block tone and tilt, rain streaks, lichen; moss of colour rim_color
    // over a fraction rim, thickest on ledges, in joints and below height param[2]; param[3]
    // darkens with dirt/lichen blotches
    kMossyStone,
    // base tints soil/grass/rock; param[0] water level (wet banks up to 1 above it), param[1]
    // radius from the origin beyond which ground reads as forest roof
    kJungleGround,

    // Bump-mapped ashlar masonry: the shading normal follows a procedural height field of
    // param[0]-high courses of ~param[1]-long blocks (rows of random length and offset) with
    // bevelled, chipped edges, slightly domed faces and a rough surface, set in recessed mortar of
    // colour rim_color; rim = relief depth in world units. Top and bottom faces get paving of
    // param[2] x 0.75 param[2] slabs (param[2] = 0: as on walls). base = stone, specular for the
    // block faces. param[3] > 0: soot towards the top of walls (from y = 4), damp at their foot.
    kMasonry,
    // Polished metal (plate armour, blades): base = reflectance at normal incidence (Schlick
    // fresnel), specular scales sharp highlights from the key and point lights; rim_color is the
    // radiance of the surroundings it mirrors (brightest towards the horizon), times rim.
    kPolished,
    // Wood: grain streaks along world axis param[0] (0 = x, 1 = y, 2 = z) of param[1] streaks per
    // unit across; param[2] > 0 adds planks of that width with dark seams. base, specular.
    kWood,
    // Flickering flame, unlit: rim_color at the edges to base in the core, times param[0], with
    // rising turbulence (Lighting::time) and a white-hot core of strength param[1]. Blended
    // (Blend::kAdditive) its edges fade out, so the flame has no hard silhouette.
    kFlame,
    // Glass, transparent only (use Blend::kAlpha): base = transmission tint per channel (1 = clear),
    // specular scales sharp highlights of the key and point lights; param[0] = reflectance at
    // normal incidence (Schlick fresnel); it mirrors the sky, or uniform surroundings of radiance
    // rim_color * rim when rim > 0. param[2] = haze: the fraction of light the glass scatters
    // instead of passing straight through, so old glass glows when lit from either side.
    // param[1] > 0: stained glass, diamond quarries of that size (in the plane of the dominant
    // normal axis) set in dark lead cames, each pane's tint drawn towards a jewel palette by
    // param[3] (0..1).
    kGlass,
    // Bark: plates parted by narrow furrows (ridged noise stretched along y: trunks rise) that tilt
    // the shading normal by relief depth param[1]; param[0] furrows per unit across. base = bark,
    // specular; moss of colour rim_color over a fraction rim, on the damp side (upward, towards -z)
    // and near the ground; param[2] pale lichen patches.
    kBark,
    // Meadow: grass tinted by base in patches of lush and dry, flecked with wildflowers near the
    // eye (param[3] amount); leaf litter and bare soil under a tree within param[0] of
    // (param[1], param[2]) in x, z. specular.
    kMeadow,
    // Grass blades on a kMeadow ground (use two_sided): the meadow's own lush and dry patches,
    // tinted by base, so blades match the ground they grow from (param[0..2] as for kMeadow: under
    // the tree they are drier). Shading normals are taken on the sky side; param[3] = sunlight
    // glowing through the blades when looking towards the sun. specular: waxy sheen.
    kGrass,
    // Textured (MaterialDesc::texture): albedo = base * texture colour, the shading normal from
    // the texture's normals (if it has them) in the surface's tangent frame; diffuse + specular.
    kTextured,
    // Forest floor (textured: the texture's colour channels are masks, not colours): r = a trail
    // (bare, wet soil with stones), g = mossy banks beside it; elsewhere needle litter with patches
    // of moss, more of it on steep ground. base tints everything; specular (wet soil gleams more).
    kForestFloor,
    // Boulder: weathered granite tinted by base, with pale lichen crusts and spots, moss (colour
    // rim_color, amount rim) in patches on the flatter tops, and a grainy relief that bumps the
    // shading normal near the eye; specular.
    kBoulder,
    // Sea surface (Lighting::sea, use Blend::kAlpha on a MeshInstance::sea_surface mesh): the
    // sea's own normals (chop, surf, filtered ripples), fresnel reflection of the sky, a sun glint
    // widened by the ripples filtered away, whitewater in a lace of bubbles, light through thin
    // crests. It transmits (1 - fresnel) of what lies under it, whose shading carries the water's
    // absorption and scattering (see sea_underwater). specular scales the glint.
    // param[0] > 0: a breaker lip mesh (sea_breaker_lips; use two_sided): shaded with its own
    // normal as a sheet of water param[1] metres thick, glowing with the light inside it; the
    // length of its vertex normals above 1 is its whitewater.
    kSea,
    // Coast ground (sand, seabed, hills), meant to lie under a Lighting::sea: base tints the sand;
    // dry sand is pale and grainy, sand the swash wets is darker and shines with the sky while
    // it drains; under water, wave ripples in the sand and dark seagrass meadows (param[0]: depth
    // where they start, param[1]: their share of the seabed). Above param[2] (height) the ground
    // turns into scrub and rock (green rim_color). specular.
    kCoast,
};

// How a material's surfaces combine with what lies behind them. Transparent materials (not
// kOpaque) are rasterized after the opaque surfaces of a tile into per-pixel fragment lists
// (raster.hpp: FragmentTile) and composited back to front in linear HDR, before the tonemap. They
// do not write depth, receive no SSAO and cast no shadows unless the instance has a shadow_mesh.
enum class Blend : u32 {
    kOpaque,
    kAlpha,    // over: colour * opacity + behind * (1 - opacity); kGlass transmits per channel
    kAdditive, // adds colour * opacity (light that emits but does not occlude: flames, glows)
};

struct MaterialDesc {
    ShadingModel model = ShadingModel::kMatte;
    Vec3 base{0.5f, 0.5f, 0.5f};
    float specular = 0.0f; // key-light Blinn highlight strength
    Vec3 rim_color{};
    float rim = 0.0f;
    float param[4] = {};   // model-specific, see ShadingModel
    Blend blend = Blend::kOpaque;
    float opacity = 1.0f;   // kAlpha / kAdditive weight (kGlass derives its own transmission)
    bool two_sided = false; // back faces are drawn too, shaded with the normal facing the eye
    // With MSAA, an edge pixel shades adjacent triangles of this material that continue one
    // surface once instead of once each (see resolve_edge_pixel in shading.cpp). For dense meshes
    // of tiny triangles whose shading has no feature along triangle edges (grass, leaves, finely
    // tessellated terrain), where most pixels are edge pixels. Off by default: elsewhere shading
    // every triangle keeps rim lights, snow lines and the checker's tile edges smooth.
    bool merge_edges = false;
    // Index into Lighting::textures, -1: untextured. Meshes drawn with a textured material need
    // texture coordinates (Mesh::has_uv) and must be flat per triangle (cards): the coordinates
    // are an affine function of the position on each triangle.
    i32 texture = -1;
    // Alpha-tested: samples where the texture's alpha is below its cutoff (Texture::alpha_cutoff)
    // are not covered at all (no depth, no shading), so a card shows the silhouette painted on it.
    // Needs a texture; opaque only. Shadows: give such instances a shadow_mesh (the cutout test is
    // not applied in shadow maps).
    bool cutout = false;
};

constexpr bool is_transparent(const MaterialDesc& m) {
    return m.blend != Blend::kOpaque;
}

// Indices into default_materials(), used when Lighting::materials is empty.
enum Material : u32 {
    kMaterialMetal = 0,   // glossy coloured metal with rim light
    kMaterialChecker = 1, // ground: checker pattern with contact shadow under the origin
};
std::span<const MaterialDesc> default_materials();

inline constexpr u32 kMaxPointLights = 16;
inline constexpr u32 kNoInstance = 0xFFFFFFFFu;

struct PointLight {
    Vec3 position{};
    Vec3 color{};          // intensity at distance ~1
    float radius = 1.0f;   // influence ends smoothly here
    bool casts_shadows = false; // cube shadow map, see ShadowSettings::point_resolution
    // Index of the MeshInstance that is this light's visible body (a glowing bulb or orb). It is
    // left out of the light's own shadow map; it would otherwise enclose the light completely.
    u32 self_instance = kNoInstance;
};

inline constexpr u32 kMaxShadowCascades = 4;

// Cascaded shadow maps for the key light (the sun). Each cascade is an orthographic depth map
// fitted to a bounding sphere of one slice of the view frustum, re-rendered every frame by the
// same tiled rasterizer, so everything that moves casts and receives shadows.
// Only back faces (as seen from the light) are rendered into the maps, which keeps lit surfaces
// from shadowing themselves: casters should be closed meshes; a single-sided surface casts
// only where it faces away from the light.
struct ShadowSettings {
    u32 cascades = 0;                      // 0 disables shadows; at most kMaxShadowCascades
    u32 resolution = 1024;                 // texels per cascade side, multiple of kTileSize
    float splits[kMaxShadowCascades] = {}; // view distance where each cascade ends, increasing
    // Depth range kept in front of each cascade's sphere, towards the light. Casters nearer than
    // that (a mountain between the sun and the scene) are flattened onto the near plane and still
    // occlude; only triangles crossing that plane get distorted depth, so keep it well above the
    // size of the scene's largest shadow-casting triangles.
    float caster_reach = 60.0f;
    float normal_offset = 1.5f; // receivers are pushed along their normal by this many texels
    // Receivers are compared this many texels *away* from the light. The map holds back faces, so
    // where a caster stands on a receiver (column on floor) the stored depth equals the receiver's
    // own; a bias towards the light would leave a lit, texel-dashed line along every such contact.
    // Pushed away, a lit surface self-shadows only within this distance of its own far side
    // (sharp crests, very thin casters), which is cheaper than leaking at every contact.
    float depth_bias = 0.5f; // in texels of the cascade
    // Coloured shadows: transparent casters (MaterialDesc::blend, no shadow_mesh) filter the key
    // light instead of casting nothing. Per sun-cascade texel the pass keeps the product of their
    // transmittance (shadow_transmittance: stained glass throws its pane colours) and the depth of
    // the one nearest the light; receivers behind that depth get the key light times the product.
    // Point-light cube maps ignore transparent casters either way.
    bool transmit = false;

    // Cached shadows of static casters (the `static_casters` passed to Pipeline::render): their
    // depth is rendered once per 64x64 tile of a texel grid fixed in light space and kept while
    // the cascades move over it, and only the frame's own casters are rendered each frame. The
    // cascades then move in whole tiles (with a tile of margin), their depth range spans the
    // static casters (plus caster_reach) instead of following the view, and their shadows never
    // change with the camera. A frame's output does not depend on earlier frames.
    bool cache_static = false;
    u64 static_version = 0; // change it when the static casters change (contents, not just count)
    // Static casters' MeshInstance::shadow_mesh_far (if set) casts in cascades from this on.
    u32 far_from = kMaxShadowCascades;
    // Tiles of the ring around each cascade's window rendered ahead per frame, before the
    // window reaches them (spreads the cost of walking; a jump renders what it needs at once).
    u32 cache_prefetch = 6;

    // Point lights with PointLight::casts_shadows get a cube map: six 90-degree perspective
    // faces around the light, rendered like the cascades (back faces only, depth only).
    u32 point_resolution = 256;       // texels per cube face side, multiple of kTileSize; 0 = off
    float point_near = 0.05f;         // casters nearer to the light than this are clipped
    float point_normal_offset = 1.5f; // in texels at the receiver's distance
    float point_depth_bias = 1.0f;    // in texels at the receiver's distance, away from the light
};

// Light shafts: the key light scattered towards the eye by the air, ray-marched through the sun
// shadow cascades (and their coloured transmittance), so shadowed air stays dark and light
// through a window shows as a beam. Half resolution, then a depth-aware blur and upsample, like
// SSAO (render/shafts.hpp). Needs sun shadows; added to the shaded colour before the tonemap.
struct ShaftSettings {
    float density = 0.0f;       // scattering per world unit; 0 disables shafts
    float anisotropy = 0.6f;    // Henyey-Greenstein g: > 0 scatters forward (bright towards the light)
    float max_distance = 40.0f; // march length cap along each view ray
    u32 steps = 24;             // march steps per ray (offset per texel over a 4x4 pattern)
    // Optional dusty volume: the air inside the world box [volume_min, volume_max] scatters with
    // `density`, the air outside it with density * outside (a smoky hall with clear night air
    // around it). The default box covers everything.
    Vec3 volume_min{-1e30f, -1e30f, -1e30f};
    Vec3 volume_max{1e30f, 1e30f, 1e30f};
    float outside = 1.0f;
};

// Bloom: light from very bright surfaces (flames, glowing orbs, the sun's glints) spreading over
// what is around them, as it does in a lens and in the eye. Needs the full-precision colour
// planes (Framebuffer::enable_hdr, turned on by the pipeline). Computed after shading from the
// linear colour (times exposure): a soft-knee bright pass with fireflies damped, a chain of
// half-resolution levels each blurred and summed back up (render/bloom.hpp), then added to the
// colour before the tonemap.
struct BloomSettings {
    float intensity = 0.0f; // bloom light added per unit of bright-pass light; 0 disables bloom
    float threshold = 1.0f; // linear colour (times exposure) where bloom starts; 1 is near white
    float knee = 0.5f;      // soft transition below the threshold, in the same units
    u32 levels = 6;         // blurred levels, each half the size of the one before (1..8)
};

// Colour grading after the tonemap (needs the full-precision colour planes: a frame with a
// grade that is not neutral turns them on, like bloom). Saturation and tint are applied to the
// tonemapped colour per pixel; contrast is an S-curve on display (sRGB) values around mid grey,
// built into the sRGB table, so it costs nothing per pixel.
struct ColorGrade {
    float saturation = 1.0f;  // 0: grey, 1: unchanged, above: more vivid
    float contrast = 1.0f;    // 1: unchanged; up to 2 (a full smoothstep), down to 0
    Vec3 tint{1.0f, 1.0f, 1.0f}; // multiplies the tonemapped colour
    bool neutral() const {
        return saturation == 1.0f && contrast == 1.0f && tint.x == 1.0f && tint.y == 1.0f && tint.z == 1.0f;
    }
};

// Cube map faces in the order +X, -X, +Y, -Y, +Z, -Z: right, up and forward axes, built like
// look_at so faces turned towards the light are CCW in face NDC. Face NDC of a light-relative
// point d: x = s.d / f.d, y = u.d / f.d (scaled by ShadowFrame::point_scale), depth near / f.d.
struct CubeFace {
    Vec3 s, u, f;
};
inline constexpr CubeFace make_cube_face(Vec3 f, Vec3 up) {
    const Vec3 s = cross(f, up);
    return {s, cross(s, f), f};
}
inline constexpr CubeFace kCubeFaces[6] = {
    make_cube_face({1, 0, 0}, {0, 1, 0}), make_cube_face({-1, 0, 0}, {0, 1, 0}),
    make_cube_face({0, 1, 0}, {0, 0, 1}), make_cube_face({0, -1, 0}, {0, 0, 1}),
    make_cube_face({0, 0, 1}, {0, 1, 0}), make_cube_face({0, 0, -1}, {0, 1, 0}),
};
// Index of the cube face a light-relative direction falls on.
inline u32 cube_face_of(Vec3 d) {
    const float ax = std::fabs(d.x), ay = std::fabs(d.y), az = std::fabs(d.z);
    if (ax >= ay && ax >= az) return d.x >= 0.0f ? 0u : 1u;
    if (ay >= az) return d.y >= 0.0f ? 2u : 3u;
    return d.z >= 0.0f ? 4u : 5u;
}

// Screen-space ambient occlusion from the depth plane, after rasterization and before shading.
// Computed at half resolution (one texel per 2x2 pixels), filtered with a depth-aware blur and
// upsampled depth-aware while shading. It scales the hemispheric ambient and the fill light (the
// light that stands in for indirect bounce); direct key and point lights are shadowed instead.
struct AoSettings {
    float radius = 0.0f;    // world-space reach of occluders; 0 disables AO
    float intensity = 1.5f; // darkening per unit of mean occlusion
    float bias = 0.1f;      // cosine above the tangent plane below which neighbours don't occlude
    // Cap on the sampling disc, as a fraction of the frame height. Near the camera the world
    // radius would cover much of the screen: thrashes the cache and reads off-screen.
    float max_screen_radius = 0.06f;
};

struct Lighting {
    Vec3 key_dir{0.4f, 0.8f, 0.35f}; // towards the light, normalized by the pipeline
    Vec3 key_color{1.6f, 1.45f, 1.25f};
    Vec3 fill_dir{-0.6f, 0.3f, -0.5f};
    Vec3 fill_color{0.25f, 0.35f, 0.6f};
    Vec3 sky_zenith{0.08f, 0.18f, 0.45f};
    Vec3 sky_horizon{0.55f, 0.52f, 0.56f};
    Vec3 ground_ambient{0.12f, 0.10f, 0.09f};
    float fog_density = 0.035f;
    // > 0: fog density falls off as exp(-falloff * (y - fog_base_height)) (analytic height fog).
    float fog_height_falloff = 0.0f;
    float fog_base_height = 0.0f;
    float fog_sun_scatter = 0.0f; // tints fog towards key_color when looking at the sun
    // The fog veils the sky too, by the fog a ray crosses on its way out (all of it at and below
    // the horizon; height fog thins upwards). Off: the sky shows unfogged behind fogged geometry,
    // which in dense fog makes distant things lighter than the background behind them.
    bool fog_sky = false;
    // > 0: procedural cumulus over this fraction of the sky, lit by the key light, drifting with
    // `time`, and seen in water reflections. 0 keeps the clear gradient sky.
    float cloud_cover = 0.0f;
    // Scales the hemispheric ambient (sky_zenith over ground_ambient) without changing the sky:
    // a saturated blue sky would otherwise flood every shadow with blue.
    float ambient_scale = 1.0f;
    // > 0: night sky instead of the day gradient: stars of this brightness (and a faint Milky
    // Way), and a moon disc in key_dir with a halo, of radiance key_color * moon_brightness.
    float stars = 0.0f;
    float moon_brightness = 10.0f;
    // > 0: light scattered towards the eye by the air around point lights (glowing halos in a
    // smoky hall), integrated in closed form along the view ray up to the visible surface, within
    // point_scatter_reach * radius of each light. A light's halo counts only where the point of
    // the ray closest to the light is unshadowed in its cube map, so halos do not shine through
    // walls; it fades out as the camera comes within the inner part of that reach.
    float point_scatter = 0.0f;
    float point_scatter_reach = 0.5f;
    float exposure = 1.0f;
    float time = 0.0f;            // seconds; animates procedural materials (water)
    // Raster: keep a lower bound on the depth stored in each 8x8 block and skip blocks a triangle
    // cannot be nearer than (raster_triangle_samples_in_tile_bounded). Same pixels; pays where
    // large triangles hide each other (castle: walls behind walls, raster about -40%), costs where
    // small ones dominate (tree, knot: +4-12%), so it is the scene's choice.
    bool depth_bounds = false;

    PointLight points[kMaxPointLights];
    u32 point_count = 0;

    ShadowSettings shadow;
    AoSettings ao;
    ShaftSettings shafts;
    BloomSettings bloom;
    ColorGrade grade;

    // Material table indexed by MeshInstance::material. Empty -> default_materials().
    // The scene owns the storage; it must outlive the render call.
    std::span<const MaterialDesc> materials;
    // Texture table indexed by MaterialDesc::texture. The scene owns the storage.
    std::span<const Texture> textures;
    // A sea (render/sea.hpp), owned by the scene: displaces MeshInstance::sea_surface meshes,
    // shades kSea, and filters the light of every opaque surface under its water. nullptr: none.
    const SeaModel* sea = nullptr;
};

// One rendered shadow cascade, as the shading pass reads it. Light space is the orthonormal basis
// in ShadowFrame; map NDC = (light_xy - centre) * inv_half_extent, depth = (d_far - d) * inv_range
// (reverse: 1 = towards the light), as written by the rasterizer with depth test GREATER.
struct ShadowCascade {
    float cx = 0, cy = 0;      // light-space centre
    float inv_half_extent = 1; // light-space units -> map NDC
    float d_far = 0, inv_range = 1;
    float offset = 0;             // normal offset, world units
    float bias = 0;               // depth bias away from the light, depth units
    float transmit_bias = 0;      // receivers this far behind a transparent caster get its tint
    const float* depth = nullptr; // resolution^2 texels, tiled block-linear like Framebuffer depth
};

struct ShadowFrame {
    u32 cascades = 0; // 0: no shadows, the key light is unoccluded
    u32 resolution = 0;
    Vec3 right, up, fwd; // light basis; fwd is the direction the light travels
    ShadowCascade cascade[kMaxShadowCascades];

    // Coloured shadows (ShadowSettings::transmit). Cascade tiles that transparent casters touch
    // get a slot of kTilePixels texels in four planes: the depth of the caster nearest the light
    // (0: none), then the product of all their transmittances, r, g, b. nullptr: none this frame.
    const u32* transmit_slot = nullptr; // [cascade][tile of the cascade] -> slot, or kNoTransmit
    const float* transmit = nullptr;    // [slot][4][kTilePixels], block-linear like depth

    // Point-light cube maps. Faces cover slightly more than 90 degrees: face NDC is scaled by
    // point_scale < 1, which leaves a border of texels for the filter at the cube edges.
    u32 point_resolution = 0;
    float point_scale = 1.0f;
    float point_near = 0.05f;
    float point_offset = 0.0f, point_bias = 0.0f;   // texels per unit of distance from the light
    const float* point_depth[kMaxPointLights] = {}; // 6 faces * res^2, tiled; nullptr: unshadowed
};

inline constexpr u32 kNoTransmit = 0xFFFFFFFFu;

// Transmittance of the key light at texel (x, y) of cascade c for a receiver at map depth z
// (reverse: larger is nearer the light): 1 unless a transparent caster lies nearer the light.
inline Vec3 transmit_texel(const ShadowFrame& s, u32 c, u32 x, u32 y, float z) {
    const u32 tiles_x = s.resolution / kTileSize;
    const u32 slot = s.transmit_slot[(c * tiles_x + y / kTileSize) * tiles_x + x / kTileSize];
    if (slot == kNoTransmit) return {1.0f, 1.0f, 1.0f};
    const float* t = s.transmit + usize(slot) * 4 * kTilePixels;
    const u32 i = tile_local_index(x % kTileSize, y % kTileSize);
    if (!(z < t[i])) return {1.0f, 1.0f, 1.0f};
    return {t[kTilePixels + i], t[2 * kTilePixels + i], t[3 * kTilePixels + i]};
}

// Fraction of the key light, per channel, that a transparent caster of material m lets through at
// world position pos (geometric normal n, light direction key_dir). `footprint` is the world
// size of a shadow texel, so stained glass's lead cames widen before they alias. kAdditive: 1.
Vec3 shadow_transmittance(const MaterialDesc& m, Vec3 pos, Vec3 n, Vec3 key_dir, float footprint);

// Filtered ambient occlusion as the shading pass reads it: half resolution, linear rows of
// `stride` floats; texel (hx, hy) belongs to pixel (2 hx, 2 hy). view_depth is the distance along
// the view axis per texel (kAoSky for background), used to keep upsampling from bleeding across
// depth edges.
inline constexpr float kAoSky = 1e20f;
struct AoView {
    const float* ao = nullptr; // nullptr: AO off
    const float* view_depth = nullptr;
    u32 stride = 0, width = 0, height = 0;
};

// Filtered light shafts as the shading pass reads them: half resolution like AoView, linear
// radiance per channel (r, g, b planes), view_depth as for AO (kAoSky for background).
struct ShaftView {
    const float* rgb[3] = {}; // nullptr: shafts off
    const float* view_depth = nullptr;
    u32 stride = 0, width = 0, height = 0;
};

// The summed bloom levels at half resolution, three linear planes (r, g, b), texel (hx, hy)
// centred on full-resolution point (2 hx + 1, 2 hy + 1).
struct BloomView {
    const float* rgb[3] = {}; // nullptr: no bloom
    u32 stride = 0, width = 0, height = 0;
    float scale = 0.0f; // multiplies the stored sum (intensity / levels)
};

// Post pass for frames with full-precision colour: for rows [y0, y1) of the frame, adds bloom
// (if any) to the linear colour, tonemaps it and writes 8-bit sRGB into `color` (row `stride`).
// `grade` (nullptr: neutral) with its contrast already in `lut` (graded_srgb_lut; nullptr: the
// plain sRGB table).
void compose_rows(const float* const hdr[3], const BloomView& bloom, u32* color, u32 stride, u32 width,
                  u32 y0, u32 y1, const ColorGrade* grade = nullptr, const u8* lut = nullptr);

// Rec. 709 luminance of linear colour.
TW_FORCEINLINE float luminance(float r, float g, float b) {
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

// The sRGB table (kGradedLutSize entries over linear [0, 1]) with ColorGrade::contrast applied.
inline constexpr u32 kGradedLutSize = 4096;
void graded_srgb_lut(float contrast, u8* out);

// Texture coordinates of a setup whose material is textured, kept beside the TriSetup (same
// chunk, same local index) so untextured triangles carry nothing extra. u/w and v/w are planes over
// the screen like TriSetup::attr (u = plane(u_w) / plane(inv_w)); tu, tv are the unit world
// directions in which u and v grow on the triangle (its tangent frame).
struct CardSetup {
    float u_w[3], v_w[3];
    Vec3 tu, tv;
};

// Capture mode (Pipeline::capture): instead of a lit colour, every pixel gets the surface's
// albedo and world-space shading normal (averaged over the samples that see a surface) and its
// coverage (the fraction of samples that do). Linear float planes, row `stride`.
struct CapturePlanes {
    float* albedo[3] = {};
    float* normal[3] = {};
    float* coverage = nullptr;
    u32 stride = 0;
};

// Per-frame constants the deferred shading pass needs to reconstruct view rays and positions.
struct ShadeFrame {
    Lighting lighting;                // materials resolved (never empty)
    ShadowFrame shadow;               // cascades rendered this frame
    Vec3 camera_pos;
    Vec3 cam_forward, cam_right, cam_up; // camera basis, world space
    float tan_half_fovy = 0.5f;
    float aspect = 1.0f;
    float near_z = 0.05f; // depth plane value d is view depth near_z / d (reverse-Z, infinite far)
    u32 width = 0, height = 0;
    AoView ao;
    ShaftView shafts;
    // chunk_cards[chunk][local]: the CardSetup of a textured triangle (others: unspecified).
    const CardSetup* const* chunk_cards = nullptr;
    const CapturePlanes* capture = nullptr; // capture mode (see CapturePlanes); nullptr: shade
};

// Two-level triangle id stored in the visibility buffer: (setup chunk, index within chunk).
inline constexpr u32 kTriIdLocalBits = 22;
inline constexpr u32 kTriIdMaxChunks = 1u << (32 - kTriIdLocalBits);
inline constexpr u32 make_tri_id(u32 chunk, u32 local) { return (chunk << kTriIdLocalBits) | local; }
// The setup a triangle id refers to; chunk_setups[chunk] points at that chunk's TriSetup array.
inline const TriSetup& tri_setup(const TriSetup* const* chunk_setups, u32 id) {
    return chunk_setups[id >> kTriIdLocalBits][id & ((1u << kTriIdLocalBits) - 1)];
}

// The CardSetup of a textured triangle id (see ShadeFrame::chunk_cards).
inline const CardSetup& card_setup_of(const CardSetup* const* chunk_cards, u32 id) {
    return chunk_cards[id >> kTriIdLocalBits][id & ((1u << kTriIdLocalBits) - 1)];
}

// Resolves the visibility buffer of one tile into final sRGB colour.
// `chunk_setups[chunk]` points at that chunk's TriSetup array. `tile_visibility[s]` and
// `tile_depth[s]` are the tile's block-linear visibility and depth of sample s < samples
// (Framebuffer::tile_sample_visibility / tile_sample_depth); `color` is the linear colour plane.
// Point lights are culled per tile first: a light whose sphere misses the tile's sub-frustum and
// depth range is skipped for all its pixels (bit-identical to testing it per pixel). A pixel whose samples
// all see one triangle is shaded once at its centre; otherwise once per distinct triangle (at the centroid of
// its samples), and the tonemapped results are averaged by coverage. Returns the number of shading
// evaluations. `fragments` (nullptr: none in this tile) holds the tile's transparent fragment lists. A pixel
// with fragments shades its opaque surfaces and each fragment once (at the centroid of the samples
// it covers), composites per sample back to front in linear HDR (colour = emitted + transmittance
// * behind), then tonemaps and averages the samples like an edge pixel. Fog and point-light halos
// are accounted for exactly: a fragment adds the fog and halo in front of it only where it hides
// the background. Pixels without fragments shade exactly as without transparency.
// `hdr` (nullptr: off) are the Framebuffer's full-precision planes: then the pixels' linear
// colour (times exposure; the inverse tonemap of the resolved colour for multi-surface pixels)
// goes there instead of sRGB into `color`, for compose_rows to finish.
u32 shade_tile(const ShadeFrame& frame, const TriSetup* const* chunk_setups,
               const u32* const* tile_visibility, const float* const* tile_depth, u32 samples,
               const FragmentTile* fragments, u32* color, float* const* hdr, u32 stride, i32 tile_x0,
               i32 tile_y0);

} // namespace tw
