#include "render/sea.hpp"
#include "test.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

using namespace tw;

namespace {

// A straight beach along x: sea towards +z, ground falling 1 in 20 from the shoreline at z = 0,
// one surf train running in towards -z (phase from shallow-water wavenumbers), light chop and
// ripples.
void make_beach(SeaModel& s) {
    s.level = 0.0f;
    s.chop_count = 2;
    s.chop[0] = make_sea_wave(-1.4f, 4.0f, 0.03f, 0.3f);
    s.chop[1] = make_sea_wave(-1.9f, 2.2f, 0.015f, 1.1f);
    s.ripple_count = 8;
    for (u32 i = 0; i < s.ripple_count; ++i) {
        const float lambda = 0.8f * std::pow(0.15f, float(i) / 7.0f);
        s.ripple[i] = make_sea_wave(-1.57f + 0.7f * std::sin(float(i) * 2.4f), lambda,
                                    0.06f / (kTwoPi / lambda), float(i));
        s.ripple[i].warp = float(i % 3) - 1.0f;
    }
    s.surf_period = 5.0f;
    s.surf_height = 0.12f;
    s.surf_ref_depth = 2.5f;
    const float omega = kTwoPi / s.surf_period;
    SurfField& f = s.fields[0];
    s.field_count = 1;
    f.x0 = -40.0f;
    f.z0 = -10.0f;
    f.cell = 0.25f;
    f.resize(321, 281); // x -40..40, z -10..60
    // Phase: integral of k from the far end in; k = omega / sqrt(g h) (shallow water).
    std::vector<float> phase_z(f.nz);
    std::vector<float> k_z(f.nz);
    for (u32 j = 0; j < f.nz; ++j) {
        const float z = f.z0 + float(j) * f.cell;
        // Bore celerity sqrt(g (h + H)): broken waves do not stall at the waterline.
        k_z[j] = z > 0.0f ? omega / std::sqrt(9.81f * (0.05f * z + 0.12f)) : 0.0f;
    }
    phase_z[f.nz - 1] = 0.0f;
    for (u32 j = f.nz - 1; j-- > 0;) phase_z[j] = phase_z[j + 1] + 0.5f * (k_z[j] + k_z[j + 1]) * f.cell;
    const float shore = phase_z[u32(10.0f / f.cell)];
    for (u32 j = 0; j < f.nz; ++j)
        for (u32 i = 0; i < f.nx; ++i) {
            const usize at = usize(j) * f.nx + i;
            const float z = f.z0 + float(j) * f.cell;
            f.ground[at] = -0.05f * z;
            f.phase[at] = z > 0.0f ? phase_z[j] : shore;
            f.kx[at] = 0.0f;
            f.kz[at] = -k_z[j];
            f.swash_phase[at] = shore;
        }
    sea_finish(s);
}

} // namespace

TW_TEST(sea_fast_sincos_matches_std) {
    float worst = 0.0f;
    for (int i = -200000; i <= 200000; ++i) {
        const float x = float(i) * 0.0103f;
        float s, c;
        fast_sincos(x, s, c);
        worst = std::max(worst, std::max(std::fabs(s - std::sin(x)), std::fabs(c - std::cos(x))));
    }
    TW_EXPECT(worst < 2e-6f);
}

TW_TEST(sea_surface_is_continuous_in_space_and_time) {
    // Surf profiles of different heights meet at a shared trough, and the swash sheet's thickness
    // runs on smoothly below the beach: no steps anywhere, at any time.
    SeaModel s;
    make_beach(s);
    float worst_space = 0.0f, worst_time = 0.0f;
    for (int k = 0; k < 24; ++k) {
        const float t = 0.37f * float(k);
        const float x = -10.0f + 0.83f * float(k);
        float prev = sea_height(s, x, 30.0f, t, 0.0f);
        for (float z = 30.0f; z > -3.0f; z -= 0.005f) {
            const float h = sea_height(s, x, z, t, 0.0f);
            worst_space = std::max(worst_space, std::fabs(h - prev));
            prev = h;
        }
    }
    for (const float z : {6.0f, 2.0f, 0.4f, -0.3f}) {
        float prev = sea_height(s, 1.3f, z, 0.0f, 0.0f);
        for (int f = 1; f < 6000; ++f) {
            const float h = sea_height(s, 1.3f, z, float(f) * (1.0f / 600.0f), 0.0f);
            worst_time = std::max(worst_time, std::fabs(h - prev));
            prev = h;
        }
    }
    TW_EXPECT(worst_space < 0.01f);
    TW_EXPECT(worst_time < 0.01f);
}

TW_TEST(sea_swash_runs_up_and_drains) {
    // A point of beach 3 cm above still water is covered by some swashes and dry in between; one
    // well above the largest run-up never gets wet.
    SeaModel s;
    make_beach(s);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    u32 covered = 0, dry = 0, wet_high = 0;
    for (int f = 0; f < 1200; ++f) {
        const float t = float(f) * 0.05f;
        const float ground = 0.03f, z = -ground / 0.05f;
        const SeaSurface w = sea_surface(s, 0.0f, z, t, 0.0f, false, ground);
        (w.height > ground ? covered : dry) += 1;
        const SeaSurface high = sea_surface(s, 0.0f, -20.0f * s.max_rise, t, 0.0f, false, nan);
        wet_high += high.height > 1.0f * s.max_rise ? 1u : 0u;
    }
    TW_EXPECT(covered > 50);
    TW_EXPECT(dry > 50);
    TW_EXPECT(wet_high == 0);
}

TW_TEST(sea_swash_follows_its_bore) {
    // Each wave makes one event: its crest passes 1.5 m out, then within a couple of seconds its
    // own swash covers the beach just above the waterline (not a swash of its own timing).
    SeaModel s;
    make_beach(s);
    const float ground = 0.02f, z_beach = -ground / 0.05f;
    float t_crest = -1.0f, best = -1.0f;
    for (int f = 0; f < 500; ++f) { // one period, 10 ms steps
        const float t = 20.0f + float(f) * 0.01f;
        const float h = sea_height(s, 0.0f, 1.5f, t, 0.0f);
        if (h > best) {
            best = h;
            t_crest = t;
        }
    }
    float t_swash = -1.0f;
    for (int f = 0; f < 500 && t_swash < 0.0f; ++f) {
        const float t = t_crest + float(f) * 0.01f;
        if (sea_surface(s, 0.0f, z_beach, t, 0.0f, false, ground).height > ground) t_swash = t;
    }
    TW_EXPECT(t_swash >= t_crest);
    TW_EXPECT(t_swash - t_crest < 2.5f);
}

TW_TEST(sea_swash_front_never_stalls) {
    // The bore runs on up the beach as one front: from 1 m out to the top of its run-up the
    // waterline keeps moving landward (no pause where the bore meets the shoreline).
    SeaModel s;
    make_beach(s);
    auto front = [&](float t) { // most landward wet z along x = 0 (sea at z > 0)
        float zf = 30.0f;
        for (float z = 3.0f; z > -12.0f; z -= 0.01f) {
            const float ground = -0.05f * z;
            if (sea_surface(s, 0.0f, z, t, 0.0f, false, ground).height > ground)
                zf = z;
            else if (z < 0.0f)
                break;
        }
        return zf;
    };
    // Over one period: the run-up's peak, and before it the moment the waterline lay farthest
    // out (the bore arriving at the end of the backwash); in between it must keep climbing.
    std::vector<float> zs; // two periods, 20 ms apart
    for (int f = 0; f < 500; ++f) zs.push_back(front(20.0f + 0.02f * float(f)));
    usize peak = 250; // the run-up's peak in the second period
    for (usize i = 250; i < 500; ++i)
        if (zs[i] < zs[peak]) peak = i;
    usize start = peak - 250; // the waterline farthest out in the period before it
    for (usize i = peak - 250; i < peak; ++i)
        if (zs[i] > zs[start]) start = i;
    TW_EXPECT(peak > start + 10);
    u32 longest_stall = 0, stall = 0;
    for (usize i = start + 1; i <= peak; ++i) {
        stall = zs[i] < zs[i - 1] - 1e-4f ? 0 : stall + 1;
        longest_stall = std::max(longest_stall, stall);
    }
    TW_EXPECT(longest_stall * 0.02f < 0.25f);
}

TW_TEST(sea_breaker_lips_curl_and_taper) {
    // Over a wave period some rays carry a lip (bigger waves break), at most a few wave heights
    // long and never off in the air; rays where no wave breaks collapse to a point.
    SeaModel s;
    make_beach(s);
    s.surf_height = 0.3f;
    sea_finish(s);
    std::vector<SeaRay> rays;
    for (int i = 0; i < 60; ++i) {
        const float x = -15.0f + 0.5f * float(i);
        rays.push_back({x, 30.0f, x, -2.0f});
    }
    Mesh m;
    sea_lip_mesh(m, u32(rays.size()));
    TW_EXPECT(m.triangle_count() == (rays.size() - 1) * (kLipRows - 1) * 2);
    u32 live = 0, frames_with_lips = 0;
    bool finite = true, bounded = true;
    for (int f = 0; f < 50; ++f) {
        sea_breaker_lips(s, 20.0f + 0.1f * float(f), rays, m);
        u32 here = 0;
        for (u32 i = 0; i < rays.size(); ++i) {
            const u32 a = i * kLipRows, b = a + kLipRows - 1;
            const float dx = m.px[b] - m.px[a], dy = m.py[b] - m.py[a], dz = m.pz[b] - m.pz[a];
            const float span = std::sqrt(dx * dx + dy * dy + dz * dz);
            here += span > 0.05f ? 1u : 0u;
            bounded = bounded && span < 3.0f && m.py[a] < s.level + s.max_rise + 0.5f;
            for (u32 r = 0; r < kLipRows; ++r)
                finite = finite && std::isfinite(m.px[a + r] + m.py[a + r] + m.pz[a + r]);
        }
        live += here;
        frames_with_lips += here > 0 ? 1u : 0u;
    }
    TW_EXPECT(finite);
    TW_EXPECT(bounded);
    TW_EXPECT(frames_with_lips > 5);
    TW_EXPECT(live < 50u * u32(rays.size())); // not every ray at every instant
}

TW_TEST(sea_caustics_keep_the_light) {
    // Caustics move sunlight around without adding or losing it: the mean over a patch of
    // seabed stays near 1 at any depth they show at.
    SeaModel s;
    make_beach(s);
    const Vec3 key = normalize(Vec3{-0.4f, 0.85f, 0.3f});
    for (const float depth : {0.4f, 1.0f, 2.0f, 4.0f}) {
        double sum = 0.0;
        float lo = 1e9f, hi = 0.0f;
        constexpr int kN = 120;
        for (int j = 0; j < kN; ++j)
            for (int i = 0; i < kN; ++i) {
                const float c = sea_caustics(s, 3.0f + float(i) * 0.05f, 20.0f + float(j) * 0.05f, depth, key,
                                             1.7f, 0.0f);
                sum += double(c);
                lo = std::min(lo, c);
                hi = std::max(hi, c);
            }
        const double mean = sum / double(kN * kN);
        TW_EXPECT(mean > 0.85 && mean < 1.15);
        TW_EXPECT(hi > 1.8f * lo); // and there is a pattern
    }
}

TW_TEST(sea_caustics_flare_under_broken_water) {
    // A 10 cm swash: calm, its ripples barely focus the sun; churned by a bore, the light gathers
    // into a net, still without adding or losing any of it.
    SeaModel s;
    make_beach(s);
    const Vec3 key = normalize(Vec3{-0.4f, 0.85f, 0.3f});
    auto spread = [&](float rough, double& mean) {
        double sum = 0.0, sq = 0.0;
        constexpr int kN = 120;
        for (int j = 0; j < kN; ++j)
            for (int i = 0; i < kN; ++i) {
                const float c = sea_caustics(s, 3.0f + float(i) * 0.02f, 20.0f + float(j) * 0.02f, 0.1f, key,
                                             1.7f, 0.0f, rough);
                sum += double(c);
                sq += double(c) * double(c);
            }
        mean = sum / double(kN * kN);
        return std::sqrt(std::max(sq / double(kN * kN) - mean * mean, 0.0));
    };
    double calm_mean = 0.0, rough_mean = 0.0;
    const double calm = spread(0.0f, calm_mean), rough = spread(1.0f, rough_mean);
    TW_EXPECT(rough > 2.5 * calm);
    TW_EXPECT(rough_mean > 0.85 && rough_mean < 1.15);
    // A film too thin for any focusing stays evenly lit, churned or not.
    TW_EXPECT(sea_caustics(s, 3.0f, 20.0f, 0.0f, key, 1.7f, 0.0f, 1.0f) == 1.0f);
}

TW_TEST(sea_deep_water_is_blue) {
    SeaModel s;
    const Vec3 c = sea_deep_colour(s, normalize(Vec3{0.0f, 0.4f, 1.0f}), normalize(Vec3{0.3f, 0.8f, 0.2f}),
                                   {1.6f, 1.5f, 1.4f}, {0.1f, 0.2f, 0.5f});
    TW_EXPECT(c.z > c.y && c.y > c.x && c.x > 0.0f);
}
