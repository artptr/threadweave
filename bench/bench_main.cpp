// Fixed-scene benchmark: renders the demo on a fixed timeline for each requested thread count
// and reports per-stage averages plus scaling vs. the first entry.
//
//   tw_bench [--threads 1,2,4,8] [--frames 200] [--warmup 20] [--size 1280x720] [--scene knot]
//            [--shadows 1] [--ao 1] [--bloom 1] [--msaa 4]
//
// The default scene stays "knot" so numbers remain comparable with docs/PERFORMANCE.md history.

#include "core/timer.hpp"
#include "demo/scene.hpp"
#include "jobs/job_system.hpp"
#include "render/pipeline.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace tw;

namespace {

std::vector<unsigned> parse_list(const char* s) {
    std::vector<unsigned> out;
    std::string str(s);
    usize pos = 0;
    while (pos < str.size()) {
        const usize comma = str.find(',', pos);
        out.push_back(unsigned(std::strtoul(str.substr(pos, comma - pos).c_str(), nullptr, 10)));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    std::vector<unsigned> threads;
    for (unsigned t = 1; t < hw; t *= 2) threads.push_back(t);
    threads.push_back(hw);
    u32 frames = 200, warmup = 20, width = 1280, height = 720;
    std::string scene_name = "knot";
    bool shadows = true;
    bool ao = true;
    bool bloom = true;
    u32 msaa = 4;

    for (int i = 1; i < argc; i += 2) {
        const char* a = argv[i];
        const char* v = i + 1 < argc ? argv[i + 1] : nullptr;
        if (!v) { std::fprintf(stderr, "missing value for %s\n", a); return 2; }
        if (!std::strcmp(a, "--threads")) threads = parse_list(v);
        else if (!std::strcmp(a, "--frames")) frames = u32(std::strtoul(v, nullptr, 10));
        else if (!std::strcmp(a, "--scene")) scene_name = v;
        else if (!std::strcmp(a, "--shadows")) shadows = std::strtoul(v, nullptr, 10) != 0;
        else if (!std::strcmp(a, "--ao")) ao = std::strtoul(v, nullptr, 10) != 0;
        else if (!std::strcmp(a, "--bloom"))
            bloom = std::strtoul(v, nullptr, 10) != 0;
        else if (!std::strcmp(a, "--msaa")) msaa = u32(std::strtoul(v, nullptr, 10));
        else if (!std::strcmp(a, "--warmup")) warmup = u32(std::strtoul(v, nullptr, 10));
        else if (!std::strcmp(a, "--size")) {
            if (std::sscanf(v, "%ux%u", &width, &height) != 2) return 2;
        } else { std::fprintf(stderr, "unknown option %s\n", a); return 2; }
    }
    if (frames == 0 || threads.empty() || (msaa != 1 && msaa != kMaxSamples)) return 2;

    const std::unique_ptr<Scene> scene_ptr = make_scene(scene_name);
    if (!scene_ptr) {
        std::fprintf(stderr, "unknown scene %s (have: %.*s)\n", scene_name.c_str(), int(kSceneNames.size()),
                     kSceneNames.data());
        return 2;
    }
    Scene& scene = *scene_ptr;
    Framebuffer fb(width, height, msaa);
    std::printf(
        "threadweave bench: scene %s, %ux%u, %u frames (+%u warmup), hw threads %u, shadows %s, ao %s, "
        "bloom %s, msaa %ux\n",
        scene_name.c_str(), width, height, frames, warmup, hw, shadows ? "on" : "off", ao ? "on" : "off",
        bloom ? "on" : "off", msaa);
    // "raster+shade" is the whole tile stage; "ao" and "shafts" are the SSAO and light shaft parts of
    // it (wall clock); "post" is bloom and the tonemap of the full-precision colour (wall clock).
    // "shade/px": shading evaluations per pixel (1.00 without MSAA; edge pixels shade each triangle).
    std::printf("%8s %9s %8s %8s %8s %13s %7s %7s %7s %9s %8s %10s %9s %8s %8s %8s\n", "threads", "frame ms",
                "xform", "shadow", "setup", "raster+shade", "ao", "shafts", "post", "rast cpu", "ao cpu",
                "shafts cpu", "shade cpu", "shade/px", "fps", "speedup");

    double baseline = 0.0;
    for (unsigned t : threads) {
        JobSystem jobs(t);
        Pipeline pipeline(jobs);
        double total = 0, xf = 0, sh = 0, su = 0, ra = 0, rc = 0, sc = 0, ao_w = 0, ao_c = 0, pts = 0;
        double sf_w = 0, sf_c = 0, post = 0;
        for (u32 f = 0; f < warmup + frames; ++f) {
            scene.update(f / 60.0);
            Lighting lighting = scene.lighting();
            if (!shadows) lighting.shadow.cascades = lighting.shadow.point_resolution = 0;
            if (!ao) lighting.ao.radius = 0.0f;
            if (!bloom) lighting.bloom.intensity = 0.0f;
            Stopwatch sw;
            pipeline.render(scene.instances(), scene.camera(), lighting, fb, scene.static_casters());
            const double ms = sw.elapsed_ms();
            if (f < warmup) continue;
            const FrameStats& s = pipeline.stats();
            total += ms;
            xf += s.transform_ms;
            sh += s.shadow_ms;
            su += s.setup_ms;
            ra += s.raster_ms;
            rc += s.raster_cpu_ms;
            sc += s.shade_cpu_ms;
            ao_w += s.ao_ms;
            ao_c += s.ao_cpu_ms;
            sf_w += s.shafts_ms;
            sf_c += s.shafts_cpu_ms;
            post += s.post_ms;
            pts += s.shaded_points;
        }
        const double avg = total / frames;
        if (baseline == 0.0) baseline = avg;
        std::printf(
            "%8u %9.2f %8.2f %8.2f %8.2f %13.2f %7.2f %7.2f %7.2f %9.2f %8.2f %10.2f %9.2f %8.3f %8.1f "
            "%7.2fx\n",
            jobs.thread_count(), avg, xf / frames, sh / frames, su / frames, ra / frames, ao_w / frames,
            sf_w / frames, post / frames, rc / frames, ao_c / frames, sf_c / frames, sc / frames,
            pts / frames / (double(width) * height), 1000.0 / avg, baseline / avg);
    }
    return 0;
}
