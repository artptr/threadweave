#include "demo/grass.hpp"

#include "demo/procedural.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace tw::demo {

namespace {

// A blade's spine is a quadratic Bezier p0 -> p2 bent through p1; it is `width` wide at the base
// across `side` (horizontal, unit) and tapers to a point. A stalk (head > 0) stays `width` wide
// up to its seed head, the top `head` of its length, `head_width` wide.
struct Blade {
    Vec3 p0, p1, p2, side;
    float width, head = 0.0f, head_width = 0.0f;
};

// Rows of two vertices up the blade (at these spine parameters) before the tip vertex: 5
// triangles, or 3 for the coarse blades of the layers seen furthest off.
constexpr u32 kRows = 3;
constexpr float kRowT[kRows] = {0.0f, 0.4f, 0.74f};
constexpr float kCoarseRowT[kRows] = {0.0f, 0.55f, 0.0f};

Vec3 spine(const Blade& b, float t) {
    const float u = 1.0f - t;
    return b.p0 * (u * u) + b.p1 * (2.0f * u * t) + b.p2 * (t * t);
}

Vec3 spine_tangent(const Blade& b, float t) {
    return (b.p1 - b.p0) * (2.0f * (1.0f - t)) + (b.p2 - b.p1) * (2.0f * t);
}

void add_blade(Mesh& m, const Blade& b, float width_scale, float normal_up, bool coarse) {
    const u32 rows = coarse && b.head <= 0.0f ? kRows - 1 : kRows; // stalks keep their heads
    // A stalk's rows: the foot, the base of the head and its widest point.
    const float stalk_t[kRows] = {0.0f, 1.0f - b.head, 1.0f - 0.5f * b.head};
    const u32 first = m.vertex_count();
    m.resize_vertices(first + 2 * rows + 1);
    // Face normal of the blade turned to the sky, then drawn towards +y: lit like the grass mass
    // it belongs to rather than like a mirror-flat strip.
    auto normal = [&](float t) {
        Vec3 f = normalize(cross(b.side, normalize(spine_tangent(b, t))));
        if (f.y < 0.0f) f = -f;
        return normalize(lerp(f, Vec3{0.0f, 1.0f, 0.0f}, normal_up));
    };
    for (u32 r = 0; r < rows; ++r) {
        const float t = b.head > 0.0f ? stalk_t[r] : (rows < kRows ? kCoarseRowT[r] : kRowT[r]);
        const Vec3 c = spine(b, t);
        const float w = b.head <= 0.0f              ? b.width * (1.0f - 0.8f * t)
                        : t < 1.0f - 0.99f * b.head ? b.width
                                                    : b.head_width;
        const float half = 0.5f * w * width_scale;
        const Vec3 n = normal(t);
        m.set_vertex(first + 2 * r, c - b.side * half, n);
        m.set_vertex(first + 2 * r + 1, c + b.side * half, n);
    }
    const u32 tip = first + 2 * rows;
    m.set_vertex(tip, b.p2, normal(1.0f));
    const usize f = m.indices.size();
    m.indices.resize(f + 6 * (rows - 1) + 3);
    u32* idx = m.indices.data() + f;
    for (u32 r = 0; r + 1 < rows; ++r) {
        const u32 a = first + 2 * r;
        const u32 q[6] = {a, a + 1, a + 3, a, a + 3, a + 2};
        for (u32 k = 0; k < 6; ++k) *idx++ = q[k];
    }
    const u32 a = first + 2 * (rows - 1);
    idx[0] = a;
    idx[1] = a + 1;
    idx[2] = tip;
}

} // namespace

GrassTile make_grass_tile(const GrassParams& p) {
    Rng rng{p.seed * 0x9E3779B97F4A7C15ull + 0x6a55ull};

    // Tuft roots on a jittered grid (even cover, no clumping into bald spots), then shuffled.
    const u32 g = std::max(1u, u32(std::lround(p.size * std::sqrt(p.density))));
    const float cell = p.size / float(g);
    std::vector<Vec3> roots(g * g);
    for (u32 j = 0; j < g; ++j)
        for (u32 i = 0; i < g; ++i) {
            const float x = -0.5f * p.size + cell * (float(i) + rng.range(0.1f, 0.9f));
            const float z = -0.5f * p.size + cell * (float(j) + rng.range(0.1f, 0.9f));
            roots[j * g + i] = {x, 0.0f, z};
        }
    for (u32 i = u32(roots.size()); i > 1; --i)
        std::swap(roots[i - 1], roots[u32(rng.next() * float(i)) % i]);

    // Blades and stalks per tuft, in tuft order: tuft k owns blades [start[k], start[k + 1]) and
    // stalks [stalk_start[k], stalk_start[k + 1]).
    std::vector<Blade> blades, stalks;
    std::vector<u32> start(roots.size() + 1, 0), stalk_start(roots.size() + 1, 0);
    const Vec3 up{0.0f, 1.0f, 0.0f};
    for (u32 k = 0; k < roots.size(); ++k) {
        start[k] = u32(blades.size());
        stalk_start[k] = u32(stalks.size());
        const float h = p.height * std::max(0.3f, 1.0f + p.height_var * rng.range(-1.0f, 1.0f));
        const u32 n = p.blades_min + u32(rng.next() * float(p.blades_max - p.blades_min + 1));
        const float spin = rng.range(0.0f, kTwoPi);
        for (u32 b = 0; b < n; ++b) {
            // Blades fan out around the tuft, each leaning away from its centre.
            const float phi = spin + kTwoPi * (float(b) + rng.range(-0.3f, 0.3f)) / float(n);
            const Vec3 out{std::cos(phi), 0.0f, std::sin(phi)};
            const Vec3 perp{-out.z, 0.0f, out.x};
            const float rr = p.spread * std::sqrt(rng.next());
            const Vec3 root = roots[k] + out * rr + Vec3{0.0f, -0.04f, 0.0f};
            const float theta = p.lean * rng.range(0.3f, 1.6f);
            const float hb = h * rng.range(0.6f, 1.08f);
            const Vec3 d0 = out * std::sin(theta) + up * std::cos(theta);
            const Vec3 d1 =
                normalize(out * (std::sin(theta) + p.droop * rng.range(0.4f, 1.5f)) + up * std::cos(theta));
            Blade bl;
            bl.p0 = root;
            bl.p1 = root + d0 * (0.55f * hb);
            bl.p2 = bl.p1 + d1 * (0.55f * hb);
            const float twist = rng.range(-0.6f, 0.6f);
            bl.side = perp * std::cos(twist) + out * std::sin(twist);
            bl.width = p.width * rng.range(0.7f, 1.3f);
            blades.push_back(bl);
        }
        if (rng.next() < p.stalks) {
            // A flowering stalk: nearly upright, its seed head nodding over.
            const float phi = rng.range(0.0f, kTwoPi);
            const Vec3 out{std::cos(phi), 0.0f, std::sin(phi)};
            const float theta = rng.range(0.03f, 0.22f);
            const float hs = h * p.stalk_height * rng.range(0.8f, 1.15f);
            const Vec3 d0 = out * std::sin(theta) + up * std::cos(theta);
            const Vec3 d1 =
                normalize(out * (std::sin(theta) + 0.3f * rng.range(0.3f, 1.2f)) + up * std::cos(theta));
            Blade st;
            st.p0 = roots[k] + Vec3{0.0f, -0.04f, 0.0f};
            st.p1 = st.p0 + d0 * (0.6f * hs);
            st.p2 = st.p1 + d1 * (0.42f * hs);
            st.side = Vec3{-out.z, 0.0f, out.x};
            st.width = p.stalk_width;
            st.head = p.head_length * rng.range(0.8f, 1.2f);
            st.head_width = p.head_width * rng.range(0.7f, 1.3f);
            stalks.push_back(st);
        }
    }
    start[roots.size()] = u32(blades.size());
    stalk_start[roots.size()] = u32(stalks.size());

    GrassTile tile;
    tile.tufts = u32(roots.size());
    tile.blade_count = u32(blades.size());
    tile.stalk_count = u32(stalks.size());
    for (u32 l = 0; l < kGrassLayers; ++l) {
        const u32 lo = grass_layer_first(tile.tufts, l), hi = grass_layer_first(tile.tufts, l + 1);
        const float ws = 1.0f + p.layer_width * float(kGrassLayers - 1 - l) / float(kGrassLayers - 1);
        const bool coarse = l < p.coarse_layers;
        for (u32 b = start[lo]; b < start[hi]; ++b)
            add_blade(tile.blades[l], blades[b], ws, p.normal_up, coarse);
        for (u32 b = stalk_start[lo]; b < stalk_start[hi]; ++b)
            add_blade(tile.stalks[l], stalks[b], ws, p.normal_up, coarse);
    }
    return tile;
}

} // namespace tw::demo
