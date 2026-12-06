#include "demo/coast_scene.hpp"

#include "demo/geometry.hpp"
#include "demo/procedural.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace tw {

namespace {

using demo::fbm;

// The shore: a line through kShoreO running forward-right at 20 degrees from -z (the view
// direction). `along` grows along it, `seaward` towards the open sea (to the left).
constexpr float kAx = 0.34202014f, kAz = -0.93969262f;  // along the shore
constexpr float kNx = -0.93969262f, kNz = -0.34202014f; // seaward
constexpr float kShoreOx = -5.5f, kShoreOz = 0.0f;      // the camera stands on the sand above the swash
// The headland closing the bay, 2.4 km out at the end of the beach, reaching into the sea.
constexpr float kHeadX = 1127.0f, kHeadZ = -2119.0f;
constexpr float kHeadAx = -0.8f, kHeadAz = -0.6f; // its long axis, seawards

// Surf: one wave train of this period, arriving square to the shore. Any angle in deep water makes
// each crest reach the sand at one end first, so its break races along the beach at omega / k_along
// (48 m/s at 15 degrees), crawling past an eye that moves along the shore like a snake; a bay's
// refraction turns real swell nearly square to its beach anyway.
constexpr float kSurfPeriod = 8.0f; // a long, lazy swell
constexpr float kSurfAngle = 0.0f;  // degrees off the shore normal in deep water
constexpr float kSeeDepth = 40.0f;
constexpr float kBoreHeight = 0.15f; // typical height of a broken wave reaching the shore

float seaward_raw(float x, float z) {
    return (x - kShoreOx) * kNx + (z - kShoreOz) * kNz;
}
float along(float x, float z) {
    return (x - kShoreOx) * kAx + (z - kShoreOz) * kAz;
}

// Seaward distance from the shoreline itself: the line wanders a little over hundreds of metres,
// and beach cusps scallop the swash zone every ~16 m.
float seaward(float x, float z) {
    const float s = seaward_raw(x, z), u = along(x, z);
    const float near = 1.0f - smoothstep(4.0f, 30.0f, std::fabs(s));
    return s + 3.0f * fbm(u * 0.006f, 0.37f, 3, 5u) + 0.8f * near * std::sin(u * (kTwoPi / 16.5f));
}

// Water depth of the sea floor's profile at seaward distance s >= 0: a steep beach face, a long
// shallow shelf, then deepening.
float base_depth(float s) {
    return 0.5f * (1.0f - std::exp(-s / 5.5f)) + 0.022f * s * (1.0f - std::exp(-s / 12.0f)) +
           0.00004f * s * s;
}

// Smooth maximum, blending over a band of width k and exactly max(a, b) outside it (the ground
// must equal the beach profile the surf's phase was integrated for).
float smax(float a, float b, float k) {
    const float h = std::clamp(0.5f + 0.5f * (a - b) / k, 0.0f, 1.0f);
    return b + (a - b) * h + k * h * (1.0f - h) * 0.5f;
}

float terrain(float x, float z) {
    const float s = seaward(x, z);
    float y;
    if (s > 0.0f) {
        y = -base_depth(s);
        y += (0.18f * fbm(x * 0.03f, z * 0.03f, 4, 7u) + 0.05f * fbm(x * 0.25f, z * 0.25f, 2, 8u)) *
             smoothstep(3.0f, 25.0f, s);
    } else {
        const float l = -s;
        y = 1.05f * (1.0f - std::exp(-l / 11.0f));                                 // beach face, berm
        y += 0.05f * fbm(x * 0.5f, z * 0.5f, 2, 21u) * smoothstep(3.0f, 10.0f, l); // trodden dry sand
        y += smoothstep(30.0f, 75.0f, l) * (1.8f + 2.5f * fbm(x * 0.02f, z * 0.02f, 4, 9u));      // dunes
        y += smoothstep(80.0f, 600.0f, l) * 45.0f * (0.6f + fbm(x * 0.004f, z * 0.004f, 5, 13u)); // hills
    }
    const float hx = x - kHeadX, hz = z - kHeadZ;
    const float a = hx * kHeadAx + hz * kHeadAz, b = hz * kHeadAx - hx * kHeadAz;
    const float g = std::exp(-(a * a) * (1.0f / (900.0f * 900.0f)) - (b * b) * (1.0f / (380.0f * 380.0f)));
    const float rugged = 0.75f + 0.6f * fbm(x * 0.004f, z * 0.004f, 5, 31u);
    return smax(y, 250.0f * g * rugged - 45.0f, 8.0f);
}

// omega^2 = g k tanh(k h), by Newton's method (from below; it converges from above after one step).
float wavenumber(float omega, float h) {
    float k = std::max(omega / std::sqrt(9.81f * h), omega * omega / 9.81f);
    for (int i = 0; i < 30; ++i) {
        const float th = std::tanh(k * h);
        const float f = 9.81f * k * th - omega * omega;
        const float df = 9.81f * (th + k * h * (1.0f - th * th));
        k -= f / df;
    }
    return k;
}

// The surf's phase across the shore: integral of the cross-shore wavenumber from far out in, with
// the along-shore wavenumber kept (Snell's law: the crests turn towards the shore as they slow).
struct SurfPhase {
    static constexpr float kFar = 1000.0f, kStep = 0.25f;
    float omega = 0.0f, k_along = 0.0f;
    std::vector<float> phi, k_cross; // at s = i * kStep

    SurfPhase() {
        omega = kTwoPi / kSurfPeriod;
        const float k_deep = omega * omega / 9.81f;
        k_along = k_deep * std::sin(kSurfAngle * kPi / 180.0f);
        const u32 n = u32(kFar / kStep) + 1;
        phi.resize(n);
        k_cross.resize(n);
        for (u32 i = 0; i < n; ++i) {
            // A broken wave runs as a bore, at about sqrt(g (h + H)) with H its height: it does not
            // stall in the last centimetres of depth as linear waves would, but carries on into
            // the swash.
            const float k = wavenumber(omega, base_depth(float(i) * kStep) + kBoreHeight);
            k_cross[i] = std::sqrt(std::max(k * k - k_along * k_along, 0.0f));
        }
        phi[n - 1] = 0.0f;
        for (u32 i = n - 1; i-- > 0;) phi[i] = phi[i + 1] + 0.5f * (k_cross[i] + k_cross[i + 1]) * kStep;
    }
    float at_shore(float u) const { return phi[0] + k_along * u; }
    void at(float s, float u, float& phase, float& kx, float& kz) const {
        if (s <= 0.0f) {
            phase = phi[0] + k_along * u;
            kx = kz = 0.0f;
            return;
        }
        const float fi = std::min(s / kStep, float(phi.size() - 1));
        const u32 i = std::min(u32(fi), u32(phi.size() - 2));
        const float f = fi - float(i);
        float p = phi[i] + (phi[i + 1] - phi[i]) * f;
        const float kc = k_cross[i] + (k_cross[i + 1] - k_cross[i]) * f;
        if (s > kFar) p = -(s - kFar) * k_cross.back();
        phase = p + k_along * u;
        kx = -kc * kNx + k_along * kAx; // shoreward plus along the shore
        kz = -kc * kNz + k_along * kAz;
    }
};

// A field aligned with the shore: rows along it from `u0`, `u1` long, from `s1` seaward to `s0`.
void build_field(SurfField& f, const SurfPhase& sp, float u0, float u1, float s0, float s1, float cell) {
    f.cell = cell;
    f.ax = kAx;
    f.az = kAz;
    // Node (0, 0): along u0, seaward s1; rows step landward ((-az, ax) is the landward normal).
    f.x0 = kShoreOx + u0 * kAx + s1 * kNx;
    f.z0 = kShoreOz + u0 * kAz + s1 * kNz;
    f.resize(u32((u1 - u0) / cell) + 1, u32((s1 - s0) / cell) + 1);
    for (u32 j = 0; j < f.nz; ++j)
        for (u32 i = 0; i < f.nx; ++i) {
            const float x = f.x0 + cell * (float(i) * f.ax - float(j) * f.az);
            const float z = f.z0 + cell * (float(i) * f.az + float(j) * f.ax);
            const usize at = usize(j) * f.nx + i;
            f.ground[at] = terrain(x, z);
            sp.at(seaward(x, z), along(x, z), f.phase[at], f.kx[at], f.kz[at]);
            f.swash_phase[at] = sp.at_shore(along(x, z));
        }
}

// Ring radii of the polar grids: spacing ~2.2% of the distance near the eye, widening to ~8% far
// off, where the ground and sea are seen at grazing angles.
std::vector<float> ring_radii(float r0, float r1) {
    std::vector<float> r{r0};
    while (r.back() < r1) {
        const float x = r.back();
        // Fine enough out to the headland (2-3 km) that its slopes do not turn into facets.
        r.push_back(
            x * (1.022f + 0.012f * smoothstep(40.0f, 500.0f, x) + 0.05f * smoothstep(3500.0f, 4500.0f, x)));
    }
    return r;
}

constexpr float kBearing0 = -1.95f, kBearing1 = 1.95f; // radians from -z towards +x
constexpr u32 kSegments = 400;

// A polar grid around (cx, cz) over the bearings above; vertices at y = height(x, z) with normals
// by central differences; triangles kept where keep(a, b, c) on their vertex indices. Unused
// vertices are dropped.
template <class Height, class Keep>
Mesh polar_grid(float cx, float cz, const std::vector<float>& radii, const Height& height, const Keep& keep) {
    const u32 rings = u32(radii.size()), cols = kSegments + 1;
    const float db = (kBearing1 - kBearing0) / float(kSegments);
    Mesh full;
    full.resize_vertices(rings * cols);
    for (u32 i = 0; i < rings; ++i)
        for (u32 j = 0; j < cols; ++j) {
            const float b = kBearing0 + float(j) * db;
            const float x = cx + radii[i] * std::sin(b), z = cz - radii[i] * std::cos(b);
            const float e = std::max(0.03f, 0.5f * radii[i] * db);
            const float dx = (height(x + e, z) - height(x - e, z)) / (2.0f * e);
            const float dz = (height(x, z + e) - height(x, z - e)) / (2.0f * e);
            full.set_vertex(i * cols + j, {x, height(x, z), z}, normalize(Vec3{-dx, 1.0f, -dz}));
        }
    Mesh m;
    std::vector<u32> remap(full.vertex_count(), ~0u);
    auto use = [&](u32 v) {
        if (remap[v] == ~0u)
            remap[v] = demo::push_vertex(m, {full.px[v], full.py[v], full.pz[v]},
                                         {full.nx[v], full.ny[v], full.nz[v]});
        return remap[v];
    };
    for (u32 i = 0; i + 1 < rings; ++i)
        for (u32 j = 0; j < kSegments; ++j) {
            const u32 a = i * cols + j, b = a + 1, c = a + cols, d = c + 1; // b: next bearing, c: next ring
            if (keep(a, b, c)) demo::push_tri(m, use(a), use(b), use(c));
            if (keep(b, d, c)) demo::push_tri(m, use(b), use(d), use(c));
        }
    return m;
}

void build_props(Mesh& props) {
    // Lighthouse on the headland's seaward shoulder: white tower, gallery and lantern.
    const float lx = kHeadX + 330.0f * kHeadAx, lz = kHeadZ + 330.0f * kHeadAz;
    const float ly = terrain(lx, lz) - 1.0f;
    append_mesh(props, make_cylinder(2.4f, 1.9f, 13.0f, 16, true), translate({lx, ly, lz}));
    append_mesh(props, make_cylinder(2.6f, 2.6f, 0.6f, 16, true), translate({lx, ly + 13.0f, lz}));
    append_mesh(props, make_cylinder(1.3f, 0.2f, 3.2f, 12, true), translate({lx, ly + 13.6f, lz}));
    // A sail on the horizon near the headland's tip, and a small one closer in.
    auto boat = [&](float x, float z, float yaw, float size) {
        const Mat4 at = translate({x, 0.0f, z}) * rotate_y(yaw) * scale(size);
        demo::add_box(props, {0.0f, 0.25f, 0.0f}, {2.2f, 0.45f, 0.75f}, at);
        Mesh sail;
        demo::add_two_sided(sail, {-1.6f, 0.8f, 0.0f}, {1.3f, 0.8f, 0.0f}, {-0.2f, 9.0f, 0.0f});
        append_mesh(props, sail, at);
    };
    boat(330.0f, -3300.0f, 0.4f, 1.0f);
    boat(-900.0f, -1900.0f, -0.9f, 0.8f);
}

} // namespace

CoastScene::CoastScene() {
    // --- The sea.
    SeaModel& s = sea_;
    s.level = 0.0f;
    // Wind chop from the open sea, a light breeze: crests 1-7 m apart, a few centimetres high.
    const float wind = std::atan2(-kNz, -kNx); // shoreward
    const float chop[][3] = {{0.0f, 6.8f, 0.040f},  {0.5f, 4.4f, 0.028f},  {-0.55f, 3.3f, 0.020f},
                             {0.25f, 2.4f, 0.013f}, {-0.3f, 1.7f, 0.009f}, {0.8f, 1.25f, 0.006f}};
    s.chop_count = 6;
    for (u32 i = 0; i < s.chop_count; ++i)
        s.chop[i] = make_sea_wave(wind + chop[i][0], chop[i][1], chop[i][2], 1.7f * float(i) + 0.3f);
    s.chop_depth = 2.5f;
    // Ripples: wavelengths 1 m down to 10 cm (jittered), mostly downwind but some across and
    // against it, each about as steep as the next, at random phases: no two alike, so they do not
    // add up to a visible lattice.
    s.ripple_count = 16;
    demo::Rng rng{0x5eaull};
    for (u32 i = 0; i < s.ripple_count; ++i) {
        const float f = (float(i) + rng.range(-0.35f, 0.35f)) / float(s.ripple_count - 1);
        const float lambda = 1.0f * std::pow(0.1f, std::clamp(f, 0.0f, 1.0f));
        const float u = rng.range(-1.0f, 1.0f);
        const float angle = wind + 1.9f * u * std::fabs(u) + (rng.next() < 0.15f ? kPi : 0.0f);
        const float k = kTwoPi / lambda;
        s.ripple[i] = make_sea_wave(angle, lambda, rng.range(0.045f, 0.075f) / k, rng.range(0.0f, kTwoPi));
        s.ripple[i].warp = rng.range(-2.5f, 2.5f);
        // Ripples ride the slower water under them and are seen from close by: at their full
        // deep-water speed (short ones cross their own length several times a second) they
        // shimmer rather than roll. Halved.
        s.ripple[i].omega *= 0.5f;
    }
    s.gust_size = 22.0f;
    s.gusts = 0.55f;
    s.wind_x = -kNx * 0.5f;
    s.wind_z = -kNz * 0.5f;

    s.surf_period = kSurfPeriod;
    s.surf_height = 0.32f;
    s.surf_ref_depth = 3.0f;
    s.surf_variation = 0.45f;
    s.surf_patch = 70.0f;
    s.breaker_index = 0.78f;
    s.runup = 0.38f;
    s.sheet = 0.7f;
    s.foam_decay = 2.4f;
    s.uprush = 0.4f;
    s.backwash = 1.4f;
    s.eddies = 0.07f;
    s.sediment = 0.8f;
    s.swell2_height = 0.07f;
    s.swell2_ratio = 1.7f;
    s.absorption = {0.80f, 0.085f, 0.030f};
    s.scattering = {0.015f, 0.040f, 0.055f};
    s.caustics = 1.5f;
    s.caustic_scale = 2.2f;
    s.see_depth = kSeeDepth;
    s.mesh_spacing = 0.025f;
    {
        const SurfPhase sp;
        s.field_count = 2;
        build_field(s.fields[0], sp, -60.0f, 420.0f, -60.0f, 160.0f, 0.4f);
        build_field(s.fields[1], sp, -3000.0f, 3000.0f, -600.0f, 980.0f, 2.5f);
    }
    sea_finish(s);

    // --- Ground heights for the moving ground mesh: the shore fields' own grids (the same nodes,
    // so the ground under the swash is exactly the sea's), then a coarse grid of everything.
    for (u32 k = 0; k < 2; ++k) {
        const SurfField& f = s.fields[k];
        HeightGrid& g = ground_hf_.grids[k];
        g.x0 = f.x0;
        g.z0 = f.z0;
        g.cell = f.cell;
        g.ax = f.ax;
        g.az = f.az;
        g.resize(f.nx, f.nz);
        for (usize i = 0; i < f.ground.size(); ++i) g.h[i] = f.ground[i];
    }
    {
        HeightGrid& g = ground_hf_.grids[2];
        constexpr float kHalf = 9000.0f, kCell = 25.0f;
        g.x0 = g.z0 = -kHalf;
        g.cell = kCell;
        g.resize(u32(2.0f * kHalf / kCell) + 1, u32(2.0f * kHalf / kCell) + 1);
        for (u32 j = 0; j < g.nz; ++j)
            for (u32 i = 0; i < g.nx; ++i) g.h[usize(j) * g.nx + i] = terrain(g.node_x(i, j), g.node_z(i, j));
    }
    ground_hf_.count = 3;
    ground_hf_.fallback = -60.0f;

    // --- Ground and sea meshes: polar grids around the origin, flat; every frame they are moved
    // under the camera and turned with its heading (instance transforms), and the pipeline puts
    // their vertices at the ground's and the sea's height there.
    const std::vector<float> radii = ring_radii(0.6f, 6500.0f);
    auto flat = [](float, float) { return 0.0f; };
    auto all = [](u32, u32, u32) { return true; };
    ground_ = polar_grid(0.0f, 0.0f, radii, flat, all);
    sea_mesh_ = polar_grid(0.0f, 0.0f, radii, flat, all);
    build_props(props_);
    // Breaker lips: rays across the surf zone, placed each frame around the camera along the
    // shore: every 0.25 m near it, farther apart with distance, 220 m each way.
    for (float o = 0.0f; o < 220.0f; o += 0.25f + 0.012f * o) {
        ray_offsets_.push_back(o);
        if (o > 0.0f) ray_offsets_.push_back(-o);
    }
    std::sort(ray_offsets_.begin(), ray_offsets_.end());
    rays_.resize(ray_offsets_.size());
    sea_lip_mesh(lips_, u32(rays_.size()));

    // --- Materials.
    using SM = ShadingModel;
    MaterialDesc& g = materials_[kMatGround];
    g.model = SM::kCoast;
    g.base = {0.66f, 0.50f, 0.32f};
    g.specular = 0.12f;
    g.rim_color = {0.075f, 0.11f, 0.045f};
    g.param[0] = 1.0f;                 // seagrass from this depth
    g.param[1] = 0.42f;                // its share of the seabed there
    g.param[2] = 5.0f;                 // scrub above this height
    g.param[3] = std::atan2(kAz, kAx); // ripple crests along the shore
    MaterialDesc& w = materials_[kMatSea];
    w.model = SM::kSea;
    w.specular = 1.0f;
    w.blend = Blend::kAlpha;
    // Fine polar grids of smooth surfaces: shade the triangles meeting in an edge pixel once.
    g.merge_edges = true;
    w.merge_edges = true;
    MaterialDesc& lip = materials_[kMatLip];
    lip.model = SM::kSea;
    lip.specular = 1.0f;
    lip.blend = Blend::kAlpha;
    lip.two_sided = true;
    lip.param[0] = 1.0f;  // a lip
    lip.param[1] = 0.08f; // water sheet thickness, metres
    materials_[kMatWhite] = {SM::kMatte, {0.82f, 0.82f, 0.80f}, 0.2f, {}, 0.0f, {}};

    instances_[kInstGround].mesh = &ground_;
    instances_[kInstGround].material = kMatGround;
    instances_[kInstGround].height_field = &ground_hf_;
    instances_[kInstGround].height_spacing = 0.03f;
    instances_[kInstSea].mesh = &sea_mesh_;
    instances_[kInstSea].material = kMatSea;
    instances_[kInstSea].sea_surface = true;
    instances_[kInstSea].casts_shadow = false;
    instances_[kInstLips].mesh = &lips_;
    instances_[kInstLips].material = kMatLip;
    instances_[kInstLips].casts_shadow = false;
    instances_[kInstProps].mesh = &props_;
    instances_[kInstProps].material = kMatWhite;

    // --- Light: high summer sun from behind the left shoulder, deep blue sky.
    lighting_.key_dir = normalize(Vec3{-0.55f, 0.80f, 0.32f});
    lighting_.key_color = {1.6f, 1.53f, 1.42f};
    lighting_.fill_dir = {0.5f, 0.2f, -0.6f};
    lighting_.fill_color = {0.05f, 0.06f, 0.08f};
    lighting_.sky_zenith = {0.0f, 0.03f, 0.34f};
    lighting_.sky_horizon = {0.20f, 0.38f, 0.74f};
    lighting_.ground_ambient = {0.22f, 0.19f, 0.15f};
    lighting_.ambient_scale = 0.9f;
    lighting_.fog_density = 0.00007f;
    lighting_.fog_height_falloff = 0.003f; // haze thins upwards: deep blue overhead
    lighting_.fog_base_height = 0.0f;
    lighting_.fog_sky = true;
    lighting_.exposure = 0.95f;
    lighting_.materials = materials_;
    lighting_.sea = &sea_;
    lighting_.bloom.intensity = 0.35f;
    lighting_.bloom.threshold = 1.4f;
    lighting_.bloom.knee = 0.8f;

    camera_.fovy_radians = 1.1f;
    camera_.near_z = 0.05f;
    update(0.0);
}

void CoastScene::update(double t) {
    const float tf = static_cast<float>(t);
    lighting_.time = tf;

    // Flight along the beach and back, 4 minutes: the camera eases out along ~280 m of shore and
    // returns, weaving between the sand and the shallows 2.5-5 m up. It looks ahead and a little
    // out to sea; at each end, where it slows down, it turns round through a view straight out.
    constexpr float kPeriod = 240.0f;
    const float phase = kTwoPi * tf / kPeriod + 0.5f;
    const float u = 25.0f + 140.0f * (1.0f - std::cos(phase));
    const float s_off = 1.0f + 3.0f * std::sin(kTwoPi * tf / 47.0f);
    const float height = 3.6f + 1.2f * std::sin(kTwoPi * tf / 61.0f + 0.7f);
    const float turn = smoothstep(0.35f, -0.35f, std::sin(phase)); // 0 out, 1 back
    const float psi = 0.38f + (kPi - 0.76f) * turn;                // from ahead, through the sea side
    const float fx = std::cos(psi) * kAx + std::sin(psi) * kNx,
                fz = std::cos(psi) * kAz + std::sin(psi) * kNz;
    const float px = kShoreOx + u * kAx + s_off * kNx, pz = kShoreOz + u * kAz + s_off * kNz;
    camera_.position = {px, sea_.level + height, pz};
    const float pitch = -0.24f + 0.03f * std::sin(kTwoPi * tf / 37.0f);
    camera_.target =
        camera_.position + Vec3{fx * std::cos(pitch), std::sin(pitch), fz * std::cos(pitch)} * 10.0f;

    // The ground and sea grids follow, turned to the heading.
    const Mat4 follow = translate({px, 0.0f, pz}) * rotate_y(std::atan2(-fx, -fz));
    instances_[kInstGround].model = follow;
    instances_[kInstSea].model = follow;

    // Lip rays around the camera, across the surf zone.
    const float u_cam = along(px, pz);
    for (usize k = 0; k < rays_.size(); ++k) {
        const float uk = u_cam + ray_offsets_[k];
        const float bx = kShoreOx + uk * kAx, bz = kShoreOz + uk * kAz;
        rays_[k] = {bx + 24.0f * kNx, bz + 24.0f * kNz, bx - 3.0f * kNx, bz - 3.0f * kNz};
    }
    sea_breaker_lips(sea_, tf, rays_, lips_);
}

} // namespace tw
