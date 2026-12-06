#pragma once

#include "core/aligned_array.hpp"
#include "core/types.hpp"
#include "math/vec.hpp"
#include "render/mesh.hpp"

#include <cmath>
#include <span>

namespace tw {

// sin and cos of x: quadrant reduction (pi/2 in two parts, exact for |x| below ~1e5) and short
// minimax-like polynomials on [-pi/4, pi/4], error ~3e-7. Plain float arithmetic: deterministic,
// several times cheaper than std::sin + std::cos, for the many wave terms of the sea.
TW_FORCEINLINE void fast_sincos(float x, float& s, float& c) {
    const float q = std::floor(x * 0.636619772f + 0.5f);
    const float r = (x - q * 1.5703125f) - q * 4.8382679e-4f;
    const float r2 = r * r;
    const float sp = r * (1.0f + r2 * (-1.6666667e-1f + r2 * (8.3333310e-3f + r2 * -1.9840874e-4f)));
    const float cp = 1.0f + r2 * (-0.5f + r2 * (4.1666664e-2f + r2 * (-1.3888397e-3f + r2 * 2.4760495e-5f)));
    const i32 qi = i32(q) & 3;
    const float a = (qi & 1) ? cp : sp;
    const float b = (qi & 1) ? sp : cp;
    s = (qi & 2) ? -a : a;
    c = ((qi + 1) & 2) ? -b : b;
}

// One sinusoidal wave train of the sea surface: h = amp sin(k (dir . (x, z)) - omega t + phase).
struct SeaWave {
    float dx = 1.0f, dz = 0.0f; // unit direction of travel in x, z
    float k = 1.0f;             // wavenumber, 2 pi / wavelength
    float omega = 1.0f;         // angular frequency
    float amp = 0.0f;
    float phase = 0.0f;
    // Ripples only: the phase wanders by this many radians per unit of a slowly varying noise
    // field, so wavefronts bend and many ripples do not add up to a regular lattice.
    float warp = 0.0f;
};

// A deep-water wave travelling towards `angle` (radians from +x towards +z): omega^2 = g k.
SeaWave make_sea_wave(float angle, float wavelength, float amp, float phase);

// What the surf needs to know about the shore, on a grid over x, z (built by the scene at
// construction): per node the height of the ground (seabed, beach), the phase of the surf's wave
// train (radians, growing towards the shore; on land the phase the shoreline has there) and its
// wave vector in world x, z (the phase gradient: the direction the waves run in, times the local
// wavenumber; zero on land), and the phase the train has where it reaches the shoreline from here
// (it times the swash; on land the same as `phase`). The grid may be turned to follow a coast:
// node (i, j) lies at (x0, z0) + cell * (i * (ax, az) + j * (-az, ax)), row-major, nx per row.
struct SurfField {
    float x0 = 0.0f, z0 = 0.0f, cell = 1.0f;
    float ax = 1.0f, az = 0.0f; // unit direction of the grid's rows
    u32 nx = 0, nz = 0;
    AlignedArray<float> ground, phase, kx, kz, swash_phase;
    void resize(u32 width, u32 depth) {
        nx = width;
        nz = depth;
        for (AlignedArray<float>* a : {&ground, &phase, &kx, &kz, &swash_phase})
            a->resize(usize(width) * depth);
    }
};

inline constexpr u32 kMaxSeaChop = 8;
inline constexpr u32 kMaxSeaRipples = 16;

// Waves in structure-of-arrays form, padded with flat waves to N (sea_finish fills them from the
// SeaWave arrays), so the per-wave loops run a fixed trip count and vectorize.
template <u32 N>
struct SeaWaveLanes {
    float k[N] = {}, dx[N] = {}, dz[N] = {}, omega[N] = {}, amp[N] = {}, phase[N] = {}, warp[N] = {};
};

// A sea (Lighting::sea): a water surface that is a height field over x, z animated by time, with
// waves that shoal, break and run up a beach, and the optics of the water under it.
// - Chop (wind waves) displaces the surface geometry (MeshInstance::sea_surface) and its normals.
//   It dies out in water shallower than chop_depth, where the surf takes over.
// - Ripples are too small for geometry: they shape the shading normals, glints and caustics.
// - Surf: one wave train over the SurfField. Each wave has its own height (wave to wave
//   variation); heights grow as the water shallows (Green's law) until they reach
//   breaker_index times the depth, where the wave breaks: its front steepens, whitewater covers
//   the face and lingers behind the crest. Reaching the shore, each wave sends a thin sheet of
//   water up the beach (swash) that runs back down, leaving the sand wet and shining.
// - Optics: light under the surface is absorbed and scattered per channel (Beer-Lambert along the
//   refracted rays); sunlight on the seabed is focused into caustics by the surface's curvature.
struct SeaModel {
    float level = 0.0f; // still-water height
    SeaWave chop[kMaxSeaChop];
    u32 chop_count = 0;
    float chop_depth = 2.0f;
    SeaWave ripple[kMaxSeaRipples];
    u32 ripple_count = 0;
    // Ripple strength varies over patches this large (cat's paws) by up to `gusts` (0..1),
    // drifting along (wind_x, wind_z) per second.
    float gust_size = 30.0f, gusts = 0.5f;
    float wind_x = 1.0f, wind_z = 0.0f;

    // Shore fields, nested, finest first: a point takes the first that holds it. The surf fades
    // out towards the border of the last one. Off every field the water is open_depth deep.
    static constexpr u32 kMaxFields = 2;
    SurfField fields[kMaxFields];
    u32 field_count = 0;
    float open_depth = 1e9f;
    float surf_period = 6.0f;
    float surf_height = 0.0f;    // crest-to-trough height of the mean wave at surf_ref_depth; 0: none
    float surf_ref_depth = 4.0f; // shoaling starts here
    float surf_variation = 0.4f; // wave heights vary by up to this fraction from wave to wave
    float surf_patch = 120.0f;   // along the shore, heights vary over stretches this long
    float breaker_index = 0.78f; // waves break at this height per unit of depth
    float runup = 1.0f;          // swash: elevation reached per unit of breaking height
    float sheet = 0.7f;          // swash lens: depth gained per unit of elevation below its front
    float foam_decay = 2.2f;     // seconds for the whitewater left by a breaker to clear by 1/e
    // A second, smaller train on the same field, faster by `swell2_ratio` (shallow water is
    // nearly non-dispersive, so its phase is the main train's times that): shoaling ridges that
    // roll in between the breakers and die out at the waterline without breaking.
    float swell2_height = 0.0f;
    float swell2_ratio = 1.7f;
    float uprush = 0.4f;   // swash: the front climbs at most this fraction of the period
    float backwash = 1.4f; // ... and drains back this many times as long as it climbed
    // Broken water churns: eddies twist the foam (metres of travel per second of its age), and
    // it stirs sand into the water (extra scattering per metre at full turbulence).
    float eddies = 0.12f;
    float sediment = 0.0f;
    Vec3 sediment_albedo{0.80f, 0.70f, 0.52f};

    // Optics, per metre and channel; ior of water.
    Vec3 absorption{0.40f, 0.060f, 0.022f};
    Vec3 scattering{0.020f, 0.028f, 0.040f};
    float ior = 1.333f;
    float caustics = 1.0f; // 0: none
    // Caustics are those of the ripples scaled up by this much (and of a depth scaled down by it):
    // a coarser net than the ripples themselves would cast, as longer swell-borne ripples do.
    float caustic_scale = 1.0f;
    // Water deeper than this hides its bottom: the surface (kSea) turns opaque over it, showing the
    // light an endless column scatters (sea_deep_colour), fading in from 0.6 of it. Rays through
    // the water need not reach a seabed there (grazing ones far out never would).
    float see_depth = 40.0f;
    Vec3 foam_albedo{0.92f, 0.94f, 0.95f};
    // Vertex spacing of the surface meshes per unit of distance from the camera (a polar grid
    // around it): the geometry leaves out waves too short for it (sea_height's footprint).
    float mesh_spacing = 0.02f;

    // Set by sea_finish: the most the surface can rise above `level` (chop, surf crest, swash
    // above the shoreline), so points higher than that skip the sea at once.
    float max_rise = 0.0f;
    // Set by sea_finish: chop and ripple in lanes (see SeaWaveLanes).
    SeaWaveLanes<kMaxSeaChop> chop_lanes;
    SeaWaveLanes<kMaxSeaRipples> ripple_lanes;
    // Set by sea_finish: mean of the raw caustic intensity over a patch of seabed per depth
    // (every kCausticStep), which sea_caustics divides by so the light it moves around adds up.
    static constexpr u32 kCausticDepths = 49;
    static constexpr float kCausticStep = 0.25f;
    float caustic_mean[kCausticDepths] = {};
};

// Computes the derived fields (max_rise). Call after setting up the model.
void sea_finish(SeaModel& s);

// Surface height at (x, z), time t, for geometry: chop, surf and swash. Waves shorter than about
// four `footprint`s (world size of the mesh's spacing there) are left out, so a coarse far mesh
// does not alias them.
float sea_height(const SeaModel& s, float x, float z, float t, float footprint);

// Ground height of the field at (x, z) (bilinear), or `fallback` off the field.
float sea_ground(const SeaModel& s, float x, float z, float fallback);

struct SeaSurface {
    float height = 0.0f;
    float wave_height = 0.0f;   // the chop and ripples' share of `height` (see sea_underwater)
    float gx = 0.0f, gz = 0.0f; // slope (dh/dx, dh/dz), filtered
    float variance = 0.0f;      // slope variance (per axis) of the ripples filtered away
    float foam = 0.0f;          // whitewater coverage before its lace pattern, 0..1
    float crest = 0.0f;         // a thin raised crest, 0..1 (light shines through it)
    float fx = 0.0f, fz = 0.0f; // where the foam pattern is looked up (it moves with the water)
    float depth = 1e9f;         // still-water depth over the field's ground (huge off the field)
    float wet = 0.0f;           // beach (ground above the water): soaked sand, 0..1
    float shine = 0.0f;         // beach: a film of water left by the last swash, 0..1
    float turbulence = 0.0f;    // broken, churning water (surf zone, swash), 0..1
};

// The surface over (x, z) at time t, for shading: height, slope and foam. Ripples shorter than a
// few `footprint`s (world size of a pixel there) are filtered: their slope moves into `variance`.
// `ripples` false leaves them out (and costs less). `ground`: the height of the ground at the point
// (an opaque surface under the water), or NaN for the field's.
SeaSurface sea_surface(const SeaModel& s, float x, float z, float t, float footprint, bool ripples,
                       float ground);

// Plunging breakers. The sea is a height field and cannot overturn, so the lip a breaking wave
// throws forward and curls over is a mesh of its own (shade it with kSea, param[0] > 0, two-sided,
// transparent). Rays cross the surf zone, consecutive rays neighbours along the crests; each frame
// every ray finds the crest of the wave breaking on it and gets a lip profile there: it rises off
// the crest and curls forward and down as the wave breaks (its breaking ratio passing 1), then
// shortens and turns to whitewater as the wave collapses into a bore. Where no wave breaks the
// profile shrinks to a point (degenerate triangles, culled), so lips taper along the crest.
struct SeaRay {
    float ax, az; // seaward end
    float bx, bz; // shoreward end
};
inline constexpr u32 kLipRows = 14; // vertices along each profile, from the crest to the lip's edge
// The lip mesh's topology for `rays` rays (rays * kLipRows vertices). Call once.
void sea_lip_mesh(Mesh& m, u32 rays);
// Places every ray's lip at time t: positions and normals. A normal's length above 1 is the
// whitewater cover there (kSea's lip shading reads it).
void sea_breaker_lips(const SeaModel& s, float t, std::span<const SeaRay> rays, Mesh& m);

// Foam lace in [0, 1] at (x, z): high on the filaments of a bubble network, low in its holes.
float sea_foam_lace(float x, float z);

// Light transport for an opaque point under the sea (seabed, rocks): what the water does to the
// light reaching it and to the view of it. `v` points to the eye, `key_dir` to the sun.
struct Underwater {
    float depth = 0.0f;             // water above the point; <= 0: not under water (beach)
    Vec3 key{1, 1, 1};              // transmittance of the key light, caustics and surface fresnel included
    Vec3 diffuse{1, 1, 1};          // transmittance of the diffuse daylight (ambient, fill)
    Vec3 view{1, 1, 1};             // transmittance of the view ray up to the surface
    Vec3 inscatter{};               // light the water scatters into that ray, added after `view`
    float ox = 0.0f, oz = 0.0f;     // the surface refracts the view: patterns on the point show from here
    float wet = 0.0f, shine = 0.0f; // beach (depth <= 0): see SeaSurface
};
// `surface`: the surface evaluation of the water fragment drawn over this pixel (see shade_sea),
// if the caller has it. The surface above a seabed point is within a pixel of that fragment's, so
// reusing it skips one full evaluation of the surf. Must be a water surface, not a breaker lip;
// null evaluates the surface here (pixels without a water fragment over them).
Underwater sea_underwater(const SeaModel& s, Vec3 pos, Vec3 v, Vec3 key_dir, Vec3 key_color, Vec3 sky,
                          float t, float footprint, const SeaSurface* surface = nullptr);

// Light an endless water column scatters up towards the eye (v), under sunlight key_color from
// key_dir and diffuse daylight `sky`: the colour of deep water, below the surface's fresnel.
Vec3 sea_deep_colour(const SeaModel& s, Vec3 v, Vec3 key_dir, Vec3 key_color, Vec3 sky);

// Caustics: the factor by which the waves' focusing scales sunlight on a seabed point at (x, z),
// `depth` under the surface (mean 1). Sunlight travels towards -key_dir.
float sea_caustics(const SeaModel& s, float x, float z, float depth, Vec3 key_dir, float t, float footprint);

} // namespace tw
