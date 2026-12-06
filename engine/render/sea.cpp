#include "render/sea.hpp"

#include "core/assert.hpp"
#include "math/hash.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace tw {

namespace {

constexpr float kGravity = 9.81f;
constexpr float kInvTwoPi = 1.0f / kTwoPi;
// Mean of the surf profile q over a wave period (q = p^2 of raised-cosine halves): 3/8.
constexpr float kProfileMean = 0.375f;
// Seconds for the film of water left by a swash to drain from the sand by 1/e.
constexpr float kDrain = 2.2f;

float raw_caustic(const SeaModel& s, float x, float z, float depth, Vec3 key_dir, float t, float footprint,
                  float focus = 1.0f);
// How much more broken water (turbulence 1) focuses the sun than calm ripples (see sea_caustics).
constexpr float kRoughFocus = 3.0f;

TW_FORCEINLINE Vec3 vexp(Vec3 a) {
    return {std::exp(a.x), std::exp(a.y), std::exp(a.z)};
}

// Smooth value noise in [0, 1] with its gradient (gx, gy).
TW_FORCEINLINE float noise2_grad(float x, float y, i32 seed, float& gx, float& gy) {
    const float fx = std::floor(x), fy = std::floor(y);
    const i32 ix = i32(fx), iy = i32(fy);
    const float tx = x - fx, ty = y - fy;
    const float ux = tx * tx * (3.0f - 2.0f * tx), uy = ty * ty * (3.0f - 2.0f * ty);
    const float a = hash_unit(hash3i(ix, iy, seed)), b = hash_unit(hash3i(ix + 1, iy, seed));
    const float c = hash_unit(hash3i(ix, iy + 1, seed)), d = hash_unit(hash3i(ix + 1, iy + 1, seed));
    const float k = a - b - c + d;
    gx = 6.0f * tx * (1.0f - tx) * ((b - a) + k * uy);
    gy = 6.0f * ty * (1.0f - ty) * ((c - a) + k * ux);
    return a + (b - a) * ux + (c - a) * uy + k * ux * uy;
}

// Smooth value noise in [0, 1].
TW_FORCEINLINE float noise2(float x, float y, i32 seed) {
    const float fx = std::floor(x), fy = std::floor(y);
    const i32 ix = i32(fx), iy = i32(fy);
    float tx = x - fx, ty = y - fy;
    tx = tx * tx * (3.0f - 2.0f * tx);
    ty = ty * ty * (3.0f - 2.0f * ty);
    const float a = hash_unit(hash3i(ix, iy, seed)), b = hash_unit(hash3i(ix + 1, iy, seed));
    const float c = hash_unit(hash3i(ix, iy + 1, seed)), d = hash_unit(hash3i(ix + 1, iy + 1, seed));
    const float ab = a + (b - a) * tx, cd = c + (d - c) * tx;
    return ab + (cd - ab) * ty;
}

// The SurfField at a point, bilinear; `edge` fades the surf out over the last nodes of the grid.
struct FieldSample {
    float ground = 0.0f, phase = 0.0f, kx = 0.0f, kz = 0.0f, swash_phase = 0.0f;
    float gx = 0.0f, gz = 0.0f; // ground slope
    float edge = 0.0f;
};
TW_FORCEINLINE bool sample_one(const SurfField& f, float x, float z, FieldSample& out) {
    if (f.nx < 2 || f.nz < 2) return false;
    const float inv = 1.0f / f.cell;
    const float rx = x - f.x0, rz = z - f.z0;
    const float u = (rx * f.ax + rz * f.az) * inv, w = (rz * f.ax - rx * f.az) * inv;
    if (!(u >= 0.0f && w >= 0.0f && u < float(f.nx - 1) && w < float(f.nz - 1))) return false;
    const float fu = std::floor(u), fw = std::floor(w);
    const usize a = usize(fw) * f.nx + usize(fu), b = a + 1, c = a + f.nx, d = c + 1;
    const float tu = u - fu, tw = w - fw;
    auto bil = [&](const AlignedArray<float>& p) {
        const float ab = p[a] + (p[b] - p[a]) * tu, cd = p[c] + (p[d] - p[c]) * tu;
        return ab + (cd - ab) * tw;
    };
    out.ground = bil(f.ground);
    out.phase = bil(f.phase);
    out.kx = bil(f.kx);
    out.kz = bil(f.kz);
    out.swash_phase = bil(f.swash_phase);
    const AlignedArray<float>& g = f.ground;
    const float gu = ((g[b] - g[a]) * (1.0f - tw) + (g[d] - g[c]) * tw) * inv;
    const float gw = ((g[c] - g[a]) * (1.0f - tu) + (g[d] - g[b]) * tu) * inv;
    out.gx = gu * f.ax - gw * f.az;
    out.gz = gu * f.az + gw * f.ax;
    const float border = std::min(std::min(u, w), std::min(float(f.nx - 1) - u, float(f.nz - 1) - w));
    out.edge = smoothstep(0.0f, 12.0f, border);
    return true;
}

// The first field holding (x, z); only the last one's border fades the surf.
TW_FORCEINLINE bool sample_field(const SeaModel& s, float x, float z, FieldSample& out) {
    for (u32 i = 0; i < s.field_count; ++i)
        if (sample_one(s.fields[i], x, z, out)) {
            if (i + 1 < s.field_count) out.edge = 1.0f;
            return true;
        }
    return false;
}

// The noise field that bends ripple wavefronts (SeaWave::warp), about -1.5..1.5 over metres.
TW_FORCEINLINE float ripple_warp(float x, float z) {
    return 2.0f * noise2(x * 0.23f, z * 0.23f, 71) + noise2(x * 0.61f, z * 0.61f, 72) - 1.5f;
}

// Fraction of a wave of wavenumber k kept at footprint fp: waves shorter than ~3 footprints fade.
TW_FORCEINLINE float wave_keep(float k, float fp) {
    return 1.0f - smoothstep(0.18f, 0.45f, k * fp * kInvTwoPi);
}

// Sum of N lane values in a fixed order (halving), so it vectorizes and rounds the same anywhere.
template <u32 N>
TW_FORCEINLINE float lane_sum(const float* TW_RESTRICT v) {
    float a[N / 2];
    for (u32 i = 0; i < N / 2; ++i) a[i] = v[i] + v[i + N / 2];
    if constexpr (N / 2 > 1)
        return lane_sum<N / 2>(a);
    else
        return a[0];
}

// Adds the N waves of `w`, scaled by `scale`, to height h and slope (gx, gz); the slope variance of
// the part filtered away by footprint fp goes into var. `warp`: the ripple_warp noise here.
// Each wave's terms go to lanes in a fixed-trip loop (it vectorizes, fast_sincos included), then
// are summed in a fixed order.
template <u32 N>
TW_FORCEINLINE void add_waves(const SeaWaveLanes<N>& w, float x, float z, float t, float scale, float fp,
                              float warp, float& h, float& gx, float& gz, float& var) {
    float th[N], tx[N], tz[N], tv[N];
    for (u32 i = 0; i < N; ++i) {
        const float keep = wave_keep(w.k[i], fp);
        const float a = w.amp[i] * scale;
        const float ak = a * w.k[i];
        float s, c;
        fast_sincos(w.k[i] * (w.dx[i] * x + w.dz[i] * z) - w.omega[i] * t + w.phase[i] + w.warp[i] * warp, s,
                    c);
        th[i] = a * keep * s;
        const float sl = ak * keep * c;
        tx[i] = sl * w.dx[i];
        tz[i] = sl * w.dz[i];
        tv[i] = (1.0f - keep * keep) * 0.5f * ak * ak;
    }
    h += lane_sum<N>(th);
    gx += lane_sum<N>(tx);
    gz += lane_sum<N>(tz);
    var += lane_sum<N>(tv);
}

// Height multiplier of surf wave number n (wave-to-wave variation), deterministic.
TW_FORCEINLINE float wave_size(const SeaModel& s, i32 n) {
    return 1.0f + s.surf_variation * (2.0f * hash_unit(hash3i(n, 0x51, 7)) - 1.0f);
}

// Height a surf wave of offshore height h0 (crest to trough, at surf_ref_depth) has reached at
// depth `depth`, before breaking: Green's law, H ~ depth^(-1/4).
TW_FORCEINLINE float shoaled(const SeaModel& s, float h0, float depth) {
    const float d = std::max(depth, 0.01f);
    return d < s.surf_ref_depth ? h0 * std::sqrt(std::sqrt(s.surf_ref_depth / d)) : h0;
}

// Depth where a wave of offshore height h0 breaks: shoaled(h0, d) = breaker_index * d, so
// d = (h0 ref^(1/4) / index)^(4/5). Its height there is breaker_index times that.
TW_FORCEINLINE float breaking_depth(const SeaModel& s, float h0) {
    if (h0 <= 0.0f) return 0.0f;
    return std::pow(h0 * std::sqrt(std::sqrt(s.surf_ref_depth)) / s.breaker_index, 0.8f);
}
TW_FORCEINLINE float breaking_height(const SeaModel& s, float h0) {
    return s.breaker_index * std::min(breaking_depth(s, h0), s.surf_ref_depth);
}
// x^0.8 for wave sizes (x within 0.5..1.5): a cubic about 1, error below 2e-3 there.
TW_FORCEINLINE float pow08(float x) {
    const float d = x - 1.0f;
    return 1.0f + d * (0.8f + d * (-0.08f + d * 0.032f));
}

// Swash tip elevation (above still water) `age` seconds after a wave of run-up r reached the
// shore: up like a thrown ball for `up` seconds, then back down over `down` (the backwash is
// slower); negative once the sheet has drained.
TW_FORCEINLINE float swash_tip(float r, float age, float up, float down) {
    const float u = age < up ? 1.0f - age / up : (age - up) / down;
    return r * (1.0f - u * u);
}

// Churning water: a point traced back `dist` metres through a divergence-free flow (the curl of
// two noise layers that drift slowly), in three steps, so the patterns it carries (foam) wind
// into eddies the longer they have been churned.
TW_FORCEINLINE void swirl(float& x, float& z, float t, float dist) {
    const float step = dist * (1.0f / 3.0f);
    for (int i = 0; i < 3; ++i) {
        float ax, az, bx, bz;
        noise2_grad(x * 0.7f + t * 0.021f, z * 0.7f, 81, ax, az);
        noise2_grad(x * 1.9f, z * 1.9f - t * 0.033f, 82, bx, bz);
        const float vx = 0.7f * az + 0.5f * 1.9f * bz, vz = -(0.7f * ax + 0.5f * 1.9f * bx);
        x -= vx * step;
        z -= vz * step;
    }
}

// One surf wave at a point: its height, steepness and breaking.
struct SurfWave {
    float height; // crest to trough, after breaking
    float beta;   // shoaled height / breaking height: >= 1 breaking or broken
    float crest;  // phase of the crest within the cycle (0.5 symmetric, -> 1 steep front)
};
// The depth-only part of surf_wave: one point looks up two or three wave sizes at the same depth
// (its own wave, the mean one, the last crest), each paying for the same shoaling and breaking
// height. Hoist them (a couple of square roots and a divide per wave).
struct SurfShoal {
    float gain;   // shoaled(h0, depth) / h0
    float max_hb; // breaker height, floored (the denominator of beta)
};
TW_FORCEINLINE SurfShoal surf_shoal(const SeaModel& s, float depth) {
    const float d = std::max(depth, 0.01f);
    return {d < s.surf_ref_depth ? std::sqrt(std::sqrt(s.surf_ref_depth / d)) : 1.0f,
            std::max(s.breaker_index * std::max(depth, 0.0f), 1e-4f)};
}
// `h0`: the beach's offshore height (without its along-shore `patch`), which decides where and
// when the wave breaks; `patch` scales only the height it then has. Were the patch to move the
// break, a crest would curl first where the surf is largest (further out, so sooner) and the curl
// would run off along the shore both ways from there, tens of metres a second.
TW_FORCEINLINE SurfWave surf_wave(float h0, float size, const SurfShoal& sh, float patch) {
    const float hs = h0 * size * sh.gain;
    const float beta = hs / sh.max_hb;
    const float b2 = beta * beta;
    SurfWave w;
    w.height = patch * hs / std::sqrt(std::sqrt(1.0f + b2 * b2)); // smooth min(hs, hb)
    w.beta = beta;
    w.crest = 0.5f + 0.47f * smoothstep(0.5f, 1.05f, beta);
    return w;
}
TW_FORCEINLINE SurfWave surf_wave(const SeaModel& s, float h0, float depth, float size, float patch) {
    return surf_wave(h0, size, surf_shoal(s, depth), patch);
}

// Along-shore variation of the surf's height, 0.65..1.35.
TW_FORCEINLINE float surf_patch(const SeaModel& s, float x, float z) {
    const float inv_patch = 1.0f / s.surf_patch;
    return 0.65f + 0.7f * noise2(x * inv_patch, z * inv_patch, 57);
}

template <bool kShading>
TW_FORCEINLINE SeaSurface evaluate(const SeaModel& s, float x, float z, float t, float fp, bool ripples,
                                   float ground, bool chop = true, bool foam_at = true) {
    SeaSurface o;
    FieldSample f;
    const bool on_field = sample_field(s, x, z, f);
    const float depth = on_field ? s.level - f.ground : s.open_depth;
    o.depth = depth;

    float h = 0.0f, gx = 0.0f, gz = 0.0f, var = 0.0f;
    float rh = 0.0f, rgx = 0.0f, rgz = 0.0f; // the ripples' share (they ride on the swash too)
    // Chop weakens in shallow water but rides in to the waterline.
    const float chop_damp =
        chop ? smoothstep(0.0f, 0.2f, depth) * (0.45f + 0.55f * smoothstep(0.2f, s.chop_depth, depth)) : 0.0f;
    if (chop_damp > 0.0f) add_waves(s.chop_lanes, x, z, t, chop_damp, fp, 0.0f, h, gx, gz, var);
    if (ripples && s.ripple_count > 0) {
        const float inv = 1.0f / s.gust_size;
        const float g = noise2((x - s.wind_x * t) * inv, (z - s.wind_z * t) * inv, 91);
        const float scale =
            (1.0f + s.gusts * (2.0f * g - 1.0f)) * (0.35f + 0.65f * smoothstep(0.0f, 0.6f, depth));
        add_waves(s.ripple_lanes, x, z, t, scale, fp, ripple_warp(x, z), rh, rgx, rgz, var);
        h += rh;
        gx += rgx;
        gz += rgz;
    }
    o.fx = x;
    o.fz = z;
    float churn = 0.0f; // metres the foam here has been carried round by eddies (see swirl)

    if (on_field && s.surf_height > 0.0f) {
        const float T = s.surf_period;
        const float m = surf_patch(s, x, z);
        const float hb0 = s.surf_height * f.edge; // breaks the waves (see surf_wave)
        const float h0 = hb0 * m;
        const float cyc = f.phase * kInvTwoPi - t / T;
        const float nf = std::floor(cyc);
        const i32 n = i32(nf);
        const float tau = cyc - nf;
        const SurfShoal sh = surf_shoal(s, depth);
        const SurfWave w = surf_wave(hb0, wave_size(s, n), sh, m);
        const SurfWave mean = surf_wave(hb0, 1.0f, sh, m);

        // Profile: raised-cosine halves, the back over [0, crest), the front over [crest, 1),
        // squared (sharper crests, flatter troughs); the mean wave's mean height is taken off,
        // so every wave starts and ends at the same trough and the surface stays continuous.
        float p, dp;
        float sn, cs;
        if (tau < w.crest) {
            const float inv_c = 1.0f / w.crest;
            fast_sincos(kPi * tau * inv_c, sn, cs);
            p = 0.5f - 0.5f * cs;
            dp = 0.5f * kPi * sn * inv_c;
        } else {
            const float inv_f = 1.0f / (1.0f - w.crest);
            fast_sincos(kPi * (tau - w.crest) * inv_f, sn, cs);
            p = 0.5f + 0.5f * cs;
            dp = -0.5f * kPi * sn * inv_f;
        }
        const float q = p * p, dq = 2.0f * p * dp;
        h += w.height * q - mean.height * kProfileMean;
        const float slope = w.height * dq * kInvTwoPi;
        gx += slope * f.kx;
        gz += slope * f.kz;
        if (s.swell2_height > 0.0f && depth > 0.0f) {
            const float hs2 = s.swell2_height * m * f.edge * sh.gain;
            const float a2 = 0.5f * hs2 * smoothstep(0.03f, 0.4f, depth);
            float s2, c2;
            fast_sincos(s.swell2_ratio * (f.phase - kTwoPi * t / T) + 1.3f, s2, c2);
            h += a2 * s2;
            gx += a2 * c2 * s.swell2_ratio * f.kx;
            gz += a2 * c2 * s.swell2_ratio * f.kz;
        }

        // The crest that passed this point last (this cycle's, or the next one's, which runs ahead
        // of it) and how long ago, in cycles.
        float age;
        i32 last;
        SurfWave lw = w;
        if (tau <= w.crest) {
            age = w.crest - tau;
            last = n;
        } else {
            last = n + 1;
            lw = surf_wave(hb0, wave_size(s, last), sh, m);
            age = 1.0f + lw.crest - tau;
        }

        if constexpr (kShading) {
            // Whitewater: on the upper front face of a breaking wave, and left behind its crest,
            // clearing with time. This is the only place foam is made: the swash carries it.
            float face = 0.0f;
            if (tau > w.crest && depth > 0.0f)
                face = smoothstep(0.75f, 1.05f, w.beta) *
                       (1.0f - smoothstep(0.0f, 0.45f, (tau - w.crest) / (1.0f - w.crest)));
            const float broken = depth > 0.0f ? smoothstep(0.7f, 1.0f, lw.beta) : 0.0f;
            const float left = 0.7f * broken * std::exp(-age * T / s.foam_decay);
            o.foam = std::max(face, left);
            o.turbulence = std::max(face, broken * std::exp(-age * T / (1.6f * s.foam_decay)));
            // Eddies wind up only the foam left behind, lazily, after it has settled: never the
            // fresh whitewater on the face.
            churn = face < left ? s.eddies * max0(age * T - 0.8f) * (1.0f - face) : 0.0f;
            o.crest = q * smoothstep(0.35f, 0.9f, w.beta) * std::min(w.height * 4.0f, 1.0f);
            // The foam pattern rides the orbital motion: back and forth along the wave's travel.
            const float kk = std::sqrt(f.kx * f.kx + f.kz * f.kz);
            if (kk > 1e-4f) {
                const float excursion = std::min(w.height / (2.0f * kk * std::max(depth, 0.1f)), 1.2f);
                const float shift = excursion * (p - 0.5f) / kk;
                o.fx = x - f.kx * shift;
                o.fz = z - f.kz * shift;
            }
        }

        // Swash: the bore runs on up the beach. Its front leaves the shoreline the moment it
        // reaches it (the start of the wave's cycle there: its face comes first), at the bore's
        // own speed sqrt(g H), and climbs like a thrown ball to the run-up, then drains back,
        // slower; the same timing for every point it runs over.
        if (depth < 0.5f) {
            const float g_here = ground == ground ? ground : f.ground;
            const float e = g_here - s.level; // elevation of the ground above still water
            const float cyc_s = f.swash_phase * kInvTwoPi - t / T;
            const float ns = std::floor(cyc_s);
            const float tau_s = cyc_s - ns;
            last = i32(ns);
            const float age_s = (1.0f - tau_s) * T;
            // Run-up of wave n: runup * breaking height of its offshore height (one pow for all).
            const float d1 = breaking_depth(s, h0);
            auto runup = [&](float size) {
                return s.runup * s.breaker_index * std::min(d1 * pow08(size), s.surf_ref_depth);
            };
            // Climbing at the bore's speed up the local slope, a front reaches run-up r after
            // 2 r / v0 (v0 its vertical speed at launch); at most `uprush` of the period, and the
            // backwash takes `backwash` times as long, all of it within the period.
            const float beach = std::max(std::sqrt(f.gx * f.gx + f.gz * f.gz), 0.01f); // slope
            auto timing = [&](float r, float& up, float& down) {
                const float v0 = std::sqrt(9.81f * std::max(r / s.runup, 0.01f)) * beach;
                up = std::clamp(2.0f * r / v0, 0.5f, s.uprush * T);
                down = std::min(s.backwash * up, 0.95f * T - up);
            };
            const float r_last = runup(wave_size(s, last));
            float uprush, backwash;
            timing(r_last, uprush, backwash);
            const float tip = swash_tip(r_last, age_s, uprush, backwash);
            // The water behind the front is a lens, nearly level: its surface comes down from the
            // front's height by only (1 - sheet) of the ground's fall, so it is deep at the shore
            // (the bore's own water) and thin at the edge; seaward of the shoreline it dips under
            // the sea's surface. Beyond the front it runs on below the ground (hidden there), at a
            // steep angle to it, so the mesh puts the waterline cleanly where it crosses the sand,
            // and nothing rises out of the sand as the front comes. It never rises above the sea's
            // highest reach (a mesh crossing onto a steep hill stays below it), and it joins the
            // sea's surface over a centimetre, ripples riding on both.
            {
                const float k = s.sheet;
                const float lens = e >= 0.0f ? e + k * (tip - e) : k * tip + 1.5f * e;
                const float thick = lens - e;
                const float sheet = std::min(g_here + thick, s.level + s.max_rise);
                constexpr float kJoin = 0.01f;
                const float over = sheet - (s.level + h);
                if (over > -kJoin) {
                    const float wgt = smoothstep(-kJoin, kJoin, over);
                    // Slope of the sheet: the ground's, less the thickening towards the shore;
                    // the ground's itself where the thickness is clamped; level where capped.
                    const float follow = sheet < g_here + thick ? 0.0f : e >= 0.0f ? 1.0f - k : 1.5f;
                    const float sgx = f.gx * follow + rgx, sgz = f.gz * follow + rgz;
                    h += (sheet - s.level + rh - h) * wgt;
                    gx += (sgx - gx) * wgt;
                    gz += (sgz - gz) * wgt;
                    if constexpr (kShading) {
                        // The bore's own foam rides up the sheet and back down with it, still
                        // clearing as it goes: a line along the tip and lace behind it. Its pattern
                        // moves with the water (up the slope as far as the tip has come).
                        const float clear = std::exp(-age_s / s.foam_decay);
                        const float front = std::exp(-std::fabs(tip - e) * (1.0f / 0.015f));
                        const float sheet_foam =
                            clear * std::max(front * (age_s < uprush ? 0.95f : 0.6f), 0.55f);
                        o.foam = std::max(o.foam, wgt * sheet_foam);
                        o.turbulence =
                            std::max(o.turbulence, wgt * 0.8f * std::exp(-age_s / (1.6f * s.foam_decay)));
                        if (wgt > 0.5f) {
                            const float g2 = f.gx * f.gx + f.gz * f.gz;
                            if (g2 > 1e-6f) {
                                const float run = 0.85f * std::max(tip, 0.0f) / g2; // along (gx, gz) / |g|
                                o.fx = x - f.gx * run;
                                o.fz = z - f.gz * run;
                            }
                            churn = s.eddies * max0(age_s - 0.8f) * (1.0f - front);
                        }
                    }
                }
            }
            if constexpr (kShading) {
                // Sand the last two swashes covered shines until it drains; below the mean run-up
                // it stays soaked.
                if (e > -0.05f) {
                    float shine = 0.0f;
                    for (int k = 0; k < 2; ++k) {
                        const float r = k == 0 ? r_last : runup(wave_size(s, last + 1));
                        const float a = k == 0 ? age_s : age_s + T;
                        if (!(e < r)) continue;
                        float up, down;
                        timing(r, up, down);
                        const float root = std::sqrt(1.0f - e / r);
                        const float a1 = up * (1.0f - root), a2 = up + down * root;
                        if (a >= a1 && a <= a2)
                            shine = 1.0f;
                        else if (a > a2)
                            shine = std::max(shine, std::exp(-(a - a2) * (1.0f / kDrain)));
                    }
                    const float r_mean = runup(1.0f);
                    o.shine = shine;
                    o.wet = std::max(shine, 1.0f - smoothstep(0.4f * r_mean, 1.5f * r_mean, e));
                }
            }
        }
    }

    if constexpr (kShading) {
        if (o.turbulence > 0.01f) {
            // Churned water: the surface boils, and foam winds into eddies (where the foam's
            // pattern is wanted at all).
            if (ripples) {
                float bx, bz;
                noise2_grad(x * 1.7f + 0.3f * std::sin(0.37f * t), z * 1.7f + t * 0.4f, 83, bx, bz);
                const float boil = 0.012f * 1.7f * o.turbulence * (1.0f - smoothstep(0.03f, 0.12f, fp));
                gx += boil * bx;
                gz += boil * bz;
            }
            if (foam_at && o.foam > 0.003f && churn > 0.0f) swirl(o.fx, o.fz, t, std::min(churn, 1.2f));
        }
    }
    o.height = s.level + h;
    o.gx = gx;
    o.gz = gz;
    o.variance = var;
    return o;
}

} // namespace

SeaWave make_sea_wave(float angle, float wavelength, float amp, float phase) {
    SeaWave w;
    w.dx = std::cos(angle);
    w.dz = std::sin(angle);
    w.k = kTwoPi / wavelength;
    w.omega = std::sqrt(kGravity * w.k);
    w.amp = amp;
    w.phase = phase;
    return w;
}

namespace {
template <u32 N>
void fill_lanes(SeaWaveLanes<N>& l, const SeaWave* w, u32 count) {
    TW_CHECK(count <= N);
    l = {};
    for (u32 i = 0; i < N; ++i) {
        const SeaWave src = i < count ? w[i] : SeaWave{}; // padding: amplitude 0
        l.k[i] = src.k;
        l.dx[i] = src.dx;
        l.dz[i] = src.dz;
        l.omega[i] = src.omega;
        l.amp[i] = src.amp;
        l.phase[i] = src.phase;
        l.warp[i] = src.warp;
    }
}
} // namespace

void sea_finish(SeaModel& s) {
    fill_lanes(s.chop_lanes, s.chop, s.chop_count);
    fill_lanes(s.ripple_lanes, s.ripple, s.ripple_count);
    float rise = 0.0f;
    for (u32 i = 0; i < s.chop_count; ++i) rise += std::fabs(s.chop[i].amp);
    for (u32 i = 0; i < s.ripple_count; ++i) rise += std::fabs(s.ripple[i].amp) * (1.0f + s.gusts);
    if (s.surf_height > 0.0f) {
        const float h0 = s.surf_height * 1.35f * (1.0f + s.surf_variation); // largest wave, largest patch
        rise += std::max(breaking_height(s, h0), s.runup * breaking_height(s, h0)) + 0.05f;
        rise += 0.5f * shoaled(s, s.swell2_height * 1.35f, 0.03f);
    }
    s.max_rise = rise + 0.05f;
    // The raw intensity's mean depends on depth (beyond the focus one entry point stands for
    // several): measure it on a 6 m patch at a few instants, under a high sun.
    for (u32 d = 0; d < SeaModel::kCausticDepths; ++d) {
        const float depth = std::max(float(d) * SeaModel::kCausticStep, 0.02f);
        double sum = 0.0;
        constexpr u32 kN = 48;
        for (u32 k = 0; k < 3; ++k)
            for (u32 j = 0; j < kN; ++j)
                for (u32 i = 0; i < kN; ++i)
                    sum += double(raw_caustic(s, (float(i) + 0.5f) * (6.0f / kN) + 37.0f * float(k),
                                              (float(j) + 0.5f) * (6.0f / kN), depth, Vec3{0.0f, 1.0f, 0.0f},
                                              2.3f * float(k), 0.0f));
        s.caustic_mean[d] = float(sum / double(3 * kN * kN));
    }
}

float sea_height(const SeaModel& s, float x, float z, float t, float footprint) {
    return evaluate<false>(s, x, z, t, footprint, false, std::numeric_limits<float>::quiet_NaN()).height;
}

float sea_ground(const SeaModel& s, float x, float z, float fallback) {
    FieldSample f;
    return sample_field(s, x, z, f) ? f.ground : fallback;
}

SeaSurface sea_surface(const SeaModel& s, float x, float z, float t, float footprint, bool ripples,
                       float ground) {
    return evaluate<true>(s, x, z, t, footprint, ripples, ground);
}

void sea_lip_mesh(Mesh& m, u32 rays) {
    m.resize_vertices(rays * kLipRows);
    m.indices.resize(usize(rays > 0 ? rays - 1 : 0) * (kLipRows - 1) * 6);
    usize k = 0;
    for (u32 i = 0; i + 1 < rays; ++i)
        for (u32 r = 0; r + 1 < kLipRows; ++r) {
            const u32 a = i * kLipRows + r, b = a + 1, c = a + kLipRows, d = c + 1;
            const u32 idx[6] = {a, c, b, b, c, d};
            for (u32 j = 0; j < 6; ++j) m.indices[k++] = idx[j];
        }
    for (u32 v = 0; v < m.vertex_count(); ++v) m.set_vertex(v, {}, {0.0f, 1.0f, 0.0f});
}

void sea_breaker_lips(const SeaModel& s, float t, std::span<const SeaRay> rays, Mesh& m) {
    TW_CHECK(m.vertex_count() == rays.size() * kLipRows);
    const u32 n_rays = u32(rays.size());
    if (n_rays == 0) return;
    const float T = s.surf_period;
    constexpr u32 kSamples = 48;
    // Per ray: where the lip starts (the crest top), the direction the wave runs, and the lip's
    // state: grown (0..1, curling over) and collapsed (0..1, into whitewater), its wave's height.
    // Each ray is done on its own (the mesh's normals stash the foam until they are computed).
    struct Lip {
        float x = 0, y = 0, z = 0, dx = 1, dz = 0;
        float grow = 0, collapse = 0, height = 0, front = 0; // front: width of the wave's face
        bool found = false;
    };
    for (u32 i = 0; i < n_rays; ++i) {
        const SeaRay& ray = rays[i];
        Lip best;
        float best_w = 0.0f;
        float prev_f = 0.0f, prev_d = 0.0f, prev_x = 0.0f, prev_z = 0.0f;
        bool prev_ok = false;
        for (u32 j = 0; j < kSamples; ++j) {
            const float u = float(j) / float(kSamples - 1);
            const float x = ray.ax + (ray.bx - ray.ax) * u, z = ray.az + (ray.bz - ray.az) * u;
            FieldSample f;
            if (!sample_field(s, x, z, f)) {
                prev_ok = false;
                continue;
            }
            const float depth = s.level - f.ground;
            const float h0 = s.surf_height * f.edge;
            const float cyc = f.phase * kInvTwoPi - t / T;
            const float n = std::floor(cyc);
            const float crest = surf_wave(s, h0, depth, wave_size(s, i32(n)), 1.0f).crest;
            const float fc = cyc - crest; // crosses an integer where a crest is
            if (prev_ok && std::floor(fc) != std::floor(prev_f) && depth > 0.02f) {
                const float k = std::floor(fc);
                const float l = (k - prev_f) / (fc - prev_f);
                const float cx = prev_x + (x - prev_x) * l, cz = prev_z + (z - prev_z) * l;
                const float cd = prev_d + (depth - prev_d) * l;
                const SurfWave w = surf_wave(s, h0, cd, wave_size(s, i32(k)), surf_patch(s, cx, cz));
                const float grow = smoothstep(0.9f, 1.15f, w.beta);
                const float collapse = smoothstep(1.3f, 2.1f, w.beta);
                const float weight = grow * (1.0f - collapse);
                if (weight > best_w) {
                    best_w = weight;
                    best.x = cx;
                    best.z = cz;
                    best.y = sea_height(s, cx, cz, t, 0.0f);
                    const float kk = std::sqrt(f.kx * f.kx + f.kz * f.kz);
                    best.dx = kk > 1e-6f ? f.kx / kk : (ray.bx - ray.ax);
                    best.dz = kk > 1e-6f ? f.kz / kk : (ray.bz - ray.az);
                    best.grow = grow;
                    best.collapse = collapse;
                    best.height = w.height;
                    best.front =
                        (1.0f - w.crest) * kTwoPi / std::max(std::sqrt(f.kx * f.kx + f.kz * f.kz), 1e-3f);
                    best.found = true;
                }
            }
            prev_f = fc;
            prev_d = depth;
            prev_x = x;
            prev_z = z;
            prev_ok = true;
        }
        if (!best.found) { // a point on the ray, where neighbouring lips taper to
            best.x = ray.ax + (ray.bx - ray.ax) * 0.5f;
            best.z = ray.az + (ray.bz - ray.az) * 0.5f;
            best.y = s.level - 1.0f;
        }
        // Profile: thrown forward off the crest, a little upwards, past the wave's face, then
        // curling down over a radius of half the wave's height until it lands, hooked back, at
        // the trough in front of the face (the barrel). A collapsing lip shortens and turns white.
        const float shrink = best.found ? best.grow * (1.0f - best.collapse) : 0.0f;
        const float radius = std::max(0.5f * best.height, 0.02f);
        const float throw_len = (0.25f * best.height + 0.9f * best.front) * shrink;
        const float curl_len = 3.3f * radius * shrink;
        const float len = throw_len + curl_len;
        const float lift = 0.35f * best.grow;
        float px = best.x, py = best.y, pz = best.z;
        const float step = len / float(kLipRows - 1);
        for (u32 r = 0; r < kLipRows; ++r) {
            const float sr = float(r) / float(kLipRows - 1);
            const float along = sr * len;
            const u32 v = i * kLipRows + r;
            m.px[v] = px;
            m.py[v] = py;
            m.pz[v] = pz;
            // Whitewater: the lip's fraying edge, and all of it as it collapses (normal length).
            const float foam =
                best.found ? std::min(1.0f, best.collapse + best.grow * 0.8f * smoothstep(0.55f, 1.0f, sr))
                           : 0.0f;
            m.nx[v] = foam; // stash; normals are computed below
            const float a = along < throw_len ? -lift * (1.0f - along / std::max(throw_len, 1e-6f))
                                              : (along - throw_len) / radius;
            float sa, ca;
            fast_sincos(a, sa, ca);
            px += step * best.dx * ca;
            pz += step * best.dz * ca;
            py -= step * sa;
        }
    }
    // Normals from the grid of profiles: across the profile and along the crest, oriented up at
    // each lip's root; length 1 + foam.
    for (u32 i = 0; i < n_rays; ++i) {
        const u32 i0 = i > 0 ? i - 1 : i, i1 = i + 1 < n_rays ? i + 1 : i;
        float sign = 0.0f;
        for (u32 r = 0; r < kLipRows; ++r) {
            const u32 v = i * kLipRows + r;
            const u32 r0 = r > 0 ? r - 1 : r, r1 = r + 1 < kLipRows ? r + 1 : r;
            const u32 a = i * kLipRows + r0, b = i * kLipRows + r1, c = i0 * kLipRows + r,
                      d = i1 * kLipRows + r;
            const Vec3 ts{m.px[b] - m.px[a], m.py[b] - m.py[a], m.pz[b] - m.pz[a]};
            const Vec3 tu{m.px[d] - m.px[c], m.py[d] - m.py[c], m.pz[d] - m.pz[c]};
            Vec3 n = cross(ts, tu);
            const float l2 = dot(n, n);
            n = l2 > 1e-14f ? n * (1.0f / std::sqrt(l2)) : Vec3{0.0f, 1.0f, 0.0f};
            if (sign == 0.0f) sign = n.y >= 0.0f ? 1.0f : -1.0f;
            const float foam = m.nx[v];
            n = n * (sign * (1.0f + foam));
            m.nx[v] = n.x;
            m.ny[v] = n.y;
            m.nz[v] = n.z;
        }
    }
}

float sea_foam_lace(float x, float z) {
    // Distance to the nearest cell border of a jittered cellular grid (F2 - F1): bubbles gather on
    // the borders of foam cells, holes open in their middles. Cells of three sizes, their lattice
    // warped by noise so no grid shows, and patches where the foam is thicker or thinner.
    auto edge = [](float px, float pz, i32 seed) {
        const float fx = std::floor(px), fz = std::floor(pz);
        const i32 ix = i32(fx), iz = i32(fz);
        const float lx = px - fx, lz = pz - fz;
        float d1 = 9.0f, d2 = 9.0f;
        for (i32 dz = -1; dz <= 1; ++dz)
            for (i32 dx = -1; dx <= 1; ++dx) {
                const u32 h = hash3i(ix + dx, iz + dz, seed);
                const float cx = float(dx) + hash_unit(h) - lx;
                const float cz = float(dz) + hash_unit(h * 0x9E3779B1u >> 8) - lz;
                const float d = cx * cx + cz * cz;
                d2 = d < d1 ? d1 : std::min(d2, d);
                d1 = std::min(d1, d);
            }
        return std::sqrt(d2) - std::sqrt(d1);
    };
    const float wx = x + 0.45f * (noise2(x * 0.9f, z * 0.9f, 11) - 0.5f);
    const float wz = z + 0.45f * (noise2(x * 0.9f + 5.3f, z * 0.9f, 12) - 0.5f);
    const float e1 = edge(wx * 2.1f, wz * 2.1f, 3);
    const float e2 = edge(wx * 5.5f + 0.37f, wz * 5.5f, 4);
    const float e3 = edge(wx * 15.0f, wz * 15.0f + 0.61f, 5);
    const float patch = noise2(x * 0.35f, z * 0.35f, 13);
    const float v = 1.0f - 0.4f * smoothstep(0.0f, 0.6f, e1) - 0.42f * smoothstep(0.0f, 0.5f, e2) -
                    0.3f * smoothstep(0.0f, 0.45f, e3);
    return clamp01(v + 0.5f * (patch - 0.5f));
}

namespace {
// Raw caustic intensity, 1 / |det(I + kappa H)| softened (see sea_caustics). `focus` multiplies the
// ripples' focusing (kappa), as if they were that much steeper.
float raw_caustic(const SeaModel& s, float x, float z, float depth, Vec3 key_dir, float t, float footprint,
                  float focus) {
    const float inv_ior = 1.0f / s.ior;
    const float ky = std::max(key_dir.y, 0.05f);
    const float cos_l = std::sqrt(1.0f - (1.0f - ky * ky) * inv_ior * inv_ior);
    // Where the light reaching (x, z) entered a flat surface, then where it entered the waves:
    // a slope g bends it by (1 - 1/ior) g per unit of depth (small slopes).
    const float travel = depth * inv_ior / cos_l;
    float qx = x + key_dir.x * travel, qz = z + key_dir.z * travel;
    const float kappa = (1.0f - inv_ior) * depth * focus;
    const float inv_gust = 1.0f / s.gust_size;
    const float g = noise2((qx - s.wind_x * t) * inv_gust, (qz - s.wind_z * t) * inv_gust, 91);
    const float rscale = (1.0f + s.gusts * (2.0f * g - 1.0f)) * 0.8f;

    // Light spreads over the seabed by the Jacobian of that bending: intensity 1 / |det(I + kappa H)|
    // with H the Hessian of the surface. One fixed-point step finds the entry point. Only the
    // ripples count: the chop's curvature (a k^2) is two orders of magnitude below theirs.
    constexpr u32 N = kMaxSeaRipples;
    const SeaWaveLanes<N>& w = s.ripple_lanes;
    float l0[N], l1[N], l2[N], ak[N];
    // The footprint-filtered amplitude of each lane, shared by the height and curvature sums.
    for (u32 i = 0; i < N; ++i)
        ak[i] = w.amp[i] * rscale * wave_keep(w.k[i], footprint) * w.k[i];
    float warp = ripple_warp(qx, qz);
    for (u32 i = 0; i < N; ++i) {
        float sn, cs;
        fast_sincos(w.k[i] * (w.dx[i] * qx + w.dz[i] * qz) - w.omega[i] * t + w.phase[i] + w.warp[i] * warp,
                    sn, cs);
        const float sl = ak[i] * cs;
        l0[i] = sl * w.dx[i];
        l1[i] = sl * w.dz[i];
    }
    qx -= kappa * lane_sum<N>(l0);
    qz -= kappa * lane_sum<N>(l1);
    warp = ripple_warp(qx, qz);
    for (u32 i = 0; i < N; ++i) {
        float sn, cs;
        fast_sincos(w.k[i] * (w.dx[i] * qx + w.dz[i] * qz) - w.omega[i] * t + w.phase[i] + w.warp[i] * warp,
                    sn, cs);
        const float c = -ak[i] * w.k[i] * sn;
        l0[i] = c * w.dx[i] * w.dx[i];
        l1[i] = c * w.dz[i] * w.dz[i];
        l2[i] = c * w.dx[i] * w.dz[i];
    }
    const float hxx = lane_sum<N>(l0), hzz = lane_sum<N>(l1), hxz = lane_sum<N>(l2);
    const float a = 1.0f + kappa * hxx, b = 1.0f + kappa * hzz, c = kappa * hxz;
    const float det = a * b - c * c;
    const float eps = 0.1f + 0.03f * depth;
    return 1.0f / std::sqrt(det * det + eps * eps);
}
} // namespace

float sea_caustics(const SeaModel& s, float x, float z, float depth, Vec3 key_dir, float t, float footprint,
                   float rough) {
    if (s.caustics <= 0.0f || depth <= 0.0f) return 1.0f;
    // Deep water blurs caustics out (the sun's disc, scattering); so does a coarse footprint.
    const float strength = s.caustics * (1.0f - smoothstep(4.0f, 11.0f, depth)) *
                           (1.0f - smoothstep(0.03f, 0.15f, footprint / s.caustic_scale)) *
                           smoothstep(0.0f, 0.04f, depth);
    if (strength <= 0.0f) return 1.0f;
    // Broken water's churned surface is far steeper than the ripples on calm water: it focuses the
    // sun within the swash's few centimetres, where the ripples alone (their net scaled up by
    // caustic_scale, which weakens their focus as much) leave the sand evenly lit. It flares under
    // the bore and fades as the swash calms and thins.
    const float focus = 1.0f + kRoughFocus * clamp01(rough);
    // A surface scaled up by S casts at depth S d the caustics of the original at depth d, scaled.
    const float inv_scale = 1.0f / s.caustic_scale;
    const float d = depth * inv_scale;
    // The mean depends on depth times focus (kappa); look it up there.
    const float fi = std::min(d * focus * (1.0f / SeaModel::kCausticStep), float(SeaModel::kCausticDepths - 1));
    const u32 i = std::min(u32(fi), SeaModel::kCausticDepths - 2);
    const float mean = s.caustic_mean[i] + (s.caustic_mean[i + 1] - s.caustic_mean[i]) * (fi - float(i));
    const float intensity =
        raw_caustic(s, x * inv_scale, z * inv_scale, d, key_dir, t, footprint * inv_scale, focus);
    return std::max(1.0f + strength * (intensity / mean - 1.0f), 0.0f); // strength > 1 deepens the shade
}

namespace {
constexpr float kPhase = 0.25f;      // isotropic scattering, in the engine's light units
constexpr float kDiffuseCos = 0.75f; // mean cosine of diffuse light under the surface

struct Refracted {
    float cos_w, sin_w;     // the view ray under water
    float cos_l, fresnel_l; // sunlight under water, and the share the surface reflects
};
TW_FORCEINLINE Refracted refract_rays(const SeaModel& s, Vec3 v, Vec3 key_dir) {
    Refracted r;
    const float inv_ior = 1.0f / s.ior;
    const float hv = std::sqrt(v.x * v.x + v.z * v.z);
    r.sin_w = std::min(hv, 1.0f) * inv_ior;
    r.cos_w = std::sqrt(1.0f - r.sin_w * r.sin_w);
    const float ky = std::max(key_dir.y, 0.02f);
    r.cos_l = std::sqrt(1.0f - (1.0f - ky * ky) * inv_ior * inv_ior);
    const float k5 = 1.0f - ky;
    r.fresnel_l = 0.02f + 0.98f * (k5 * k5) * (k5 * k5) * k5;
    return r;
}
} // namespace

Vec3 sea_deep_colour(const SeaModel& s, Vec3 v, Vec3 key_dir, Vec3 key_color, Vec3 sky) {
    const Refracted rr = refract_rays(s, v, key_dir);
    const Vec3 ext = s.absorption + s.scattering;
    const Vec3 albedo{s.scattering.x / ext.x, s.scattering.y / ext.y, s.scattering.z / ext.z};
    return albedo *
           (key_color * ((1.0f - rr.fresnel_l) / (1.0f + rr.cos_w / rr.cos_l)) +
            sky * (1.0f / (1.0f + rr.cos_w / kDiffuseCos))) *
           kPhase;
}

Underwater sea_underwater(const SeaModel& s, Vec3 pos, Vec3 v, Vec3 key_dir, Vec3 key_color, Vec3 sky,
                          float t, float footprint) {
    Underwater u;
    if (!(pos.y < s.level + s.max_rise)) return u;
    // The surface above, without its chop (a few centimetres): enough to find where the view
    // leaves the water, and the swash over the beach (chop dies out in the shallows anyway).
    const SeaSurface above = evaluate<true>(s, pos.x, pos.z, t, footprint, false, pos.y, false, false);
    const float d0 = above.height - pos.y;
    if (d0 <= 0.0f) {
        u.depth = d0;
        u.wet = above.wet;
        u.shine = above.shine;
        return u;
    }
    const float inv_ior = 1.0f / s.ior;
    // The view ray under water, refracted: steeper than in the air.
    const Refracted rr = refract_rays(s, v, key_dir);
    const float hv = std::sqrt(v.x * v.x + v.z * v.z);
    const float sin_w = rr.sin_w, cos_w = rr.cos_w;
    float ex = pos.x, ez = pos.z;
    if (hv > 1e-6f) {
        const float run = d0 * sin_w / (cos_w * hv);
        ex += v.x * run;
        ez += v.z * run;
    }
    // Where it leaves the water: the surface there, its waves included, sets the depth and bends
    // the view (patterns on the seabed swim with the ripples).
    const SeaSurface exit =
        evaluate<true>(s, ex, ez, t, footprint, true, std::numeric_limits<float>::quiet_NaN(), true, false);
    const float depth = exit.height > pos.y ? exit.height - pos.y : d0;
    u.depth = depth;
    const float kappa = (1.0f - inv_ior) * depth;
    u.ox = kappa * exit.gx;
    u.oz = kappa * exit.gz;

    // Sand the broken water stirs up scatters (pale) and absorbs (its own colour).
    const float sed = s.sediment * exit.turbulence;
    const Vec3 scat = s.scattering + s.sediment_albedo * sed;
    const Vec3 ext = s.absorption + s.scattering + Vec3{sed, sed, sed};
    const float cos_l = rr.cos_l, fresnel_l = rr.fresnel_l;
    const float caustic =
        sea_caustics(s, pos.x + u.ox, pos.z + u.oz, depth, key_dir, t, footprint, exit.turbulence);
    // Transmittance down to the point (sunlight, diffuse daylight) and up along the view.
    const Vec3 down_l = vexp(ext * (-depth / cos_l));
    const Vec3 down_d = vexp(ext * (-depth / kDiffuseCos));
    const float path = depth / cos_w;
    u.view = vexp(ext * -path);
    u.key = down_l * ((1.0f - fresnel_l) * caustic);
    u.diffuse = down_d * 0.94f;
    // Single scattering along the view path of light coming down from the sun and the sky, each
    // decaying with depth like exp(-ext z / cos_in): integrated in closed form, (1 - T) / (1 + r)
    // with r = cos_w / cos_in and T = exp(-ext (1 + r) path) = view * down.
    const Vec3 albedo{scat.x / ext.x, scat.y / ext.y, scat.z / ext.z};
    const Vec3 one{1.0f, 1.0f, 1.0f};
    const Vec3 col_l = (one - u.view * down_l) * (1.0f / (1.0f + cos_w / cos_l));
    const Vec3 col_d = (one - u.view * down_d) * (1.0f / (1.0f + cos_w / kDiffuseCos));
    u.inscatter = albedo * (key_color * (1.0f - fresnel_l) * col_l + sky * col_d) * kPhase;
    return u;
}

} // namespace tw
