#include "core/timer.hpp"
#include "demo/scene.hpp"
#include "jobs/job_system.hpp"
#include "presenter.hpp"
#include "render/image_io.hpp"
#include "render/pipeline.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

struct Options {
    bool headless = false;
    bool shadows = true;
    bool ao = true;
    bool bloom = true;
    tw::u32 msaa = 4;
    unsigned threads = 0;
    tw::u32 width = 1280, height = 720;
    tw::u32 frames = 0; // 0 = run until closed (interactive); headless default below
    tw::u32 save_every = 0;
    double start = 0.0; // headless: scene time of the first frame, seconds
    std::string out_dir = "out";
    std::string scene = "sanctuary";
};

void usage() {
    std::printf("usage: threadweave [options]\n"
                "  --headless          render without a window, write PPM frames\n"
                "  --frames N          number of frames (headless default 120)\n"
                "  --threads N         worker threads incl. main (default: all cores)\n"
                "  --size WxH          render resolution (default 1280x720)\n"
                "  --out DIR           headless output directory (default out)\n"
                "  --save-every K      headless: also save every K-th frame\n"
                "  --start SECONDS     headless: scene time of the first frame (default 0)\n"
                "  --scene NAME        %.*s (default sanctuary)\n"
                "  --no-shadows        disable shadow maps (sun and point lights)\n"
                "  --no-ao             disable screen-space ambient occlusion\n"
                "  --no-bloom          disable bloom (and the full-precision colour pass)\n"
                "  --msaa N            anti-aliasing samples per pixel, 1 or 4 (default 4)\n",
                int(tw::kSceneNames.size()), tw::kSceneNames.data());
}

bool parse(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        const char* v = nullptr;
        if (!std::strcmp(a, "--headless")) o.headless = true;
        else if (!std::strcmp(a, "--no-shadows")) o.shadows = false;
        else if (!std::strcmp(a, "--no-ao")) o.ao = false;
        else if (!std::strcmp(a, "--no-bloom"))
            o.bloom = false;
        else if (!std::strcmp(a, "--frames") && (v = next())) o.frames = tw::u32(std::strtoul(v, nullptr, 10));
        else if (!std::strcmp(a, "--threads") && (v = next())) o.threads = unsigned(std::strtoul(v, nullptr, 10));
        else if (!std::strcmp(a, "--save-every") && (v = next())) o.save_every = tw::u32(std::strtoul(v, nullptr, 10));
        else if (!std::strcmp(a, "--msaa") && (v = next())) {
            o.msaa = tw::u32(std::strtoul(v, nullptr, 10));
            if (o.msaa != 1 && o.msaa != tw::kMaxSamples) return false;
        }
        else if (!std::strcmp(a, "--start") && (v = next())) o.start = std::strtod(v, nullptr);
        else if (!std::strcmp(a, "--out") && (v = next())) o.out_dir = v;
        else if (!std::strcmp(a, "--scene") && (v = next())) o.scene = v;
        else if (!std::strcmp(a, "--size") && (v = next())) {
            unsigned w = 0, h = 0;
            if (std::sscanf(v, "%ux%u", &w, &h) != 2 || w == 0 || h == 0 || w > 8192 || h > 8192) return false;
            o.width = w;
            o.height = h;
        } else return false;
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    Options opt;
    if (!parse(argc, argv, opt)) {
        usage();
        return 2;
    }

#ifndef TW_HAS_SDL3
    if (!opt.headless) {
        std::printf("built without SDL3 (TW_WITH_SDL3=OFF): running headless\n");
        opt.headless = true;
    }
#endif
    if (opt.headless && opt.frames == 0) opt.frames = 120;

    tw::JobSystem jobs(opt.threads);
    tw::Pipeline pipeline(jobs);
    tw::Framebuffer fb(opt.width, opt.height, opt.msaa);
    std::unique_ptr<tw::Scene> scene_ptr = tw::make_scene(opt.scene);
    if (!scene_ptr) {
        std::printf("unknown scene '%s'\n", opt.scene.c_str());
        usage();
        return 2;
    }
    tw::Scene& scene = *scene_ptr;

    std::unique_ptr<tw::Presenter> presenter;
#ifdef TW_HAS_SDL3
    if (!opt.headless) presenter = tw::make_sdl3_presenter(opt.width, opt.height, jobs.thread_count());
#endif
    if (!presenter) {
        opt.headless = true;
        if (opt.frames == 0) opt.frames = 120;
        presenter = tw::make_headless_presenter(opt.out_dir, opt.save_every, opt.frames);
    }

    std::printf("threadweave %ux%u, %u threads, %s, scene %s, msaa %ux\n", opt.width, opt.height,
                jobs.thread_count(), opt.headless ? "headless" : "window", opt.scene.c_str(), opt.msaa);

    const double start = tw::now_seconds();
    double sum_ms = 0, sum_xform = 0, sum_shadow = 0, sum_setup = 0, sum_raster = 0, sum_ao = 0,
           sum_shafts = 0, sum_post = 0;
    tw::u32 frame = 0;
    for (; opt.frames == 0 || frame < opt.frames; ++frame) {
        if (!presenter->pump_events()) break;
        // Headless uses a fixed 60 Hz timeline so output is reproducible.
        const double t = opt.headless ? opt.start + frame / 60.0 : tw::now_seconds() - start;
        scene.update(t);
        tw::Lighting lighting = scene.lighting();
        if (!opt.shadows) lighting.shadow.cascades = lighting.shadow.point_resolution = 0;
        if (!opt.ao) lighting.ao.radius = 0.0f;
        if (!opt.bloom) lighting.bloom.intensity = 0.0f;
        pipeline.render(scene.instances(), scene.camera(), lighting, fb, scene.static_casters());
        const tw::FrameStats& s = pipeline.stats();
        sum_ms += s.total_ms;
        sum_xform += s.transform_ms;
        sum_shadow += s.shadow_ms;
        sum_setup += s.setup_ms;
        sum_raster += s.raster_ms;
        sum_ao += s.ao_ms;
        sum_shafts += s.shafts_ms;
        sum_post += s.post_ms;
        presenter->present(fb, s, frame);
    }

    if (frame > 0) {
        const tw::FrameStats& s = pipeline.stats();
        std::printf("%u frames | avg %.2f ms (%.1f fps) | xform %.2f  shadow %.2f  setup %.2f  raster+shade "
                    "%.2f ms (ao %.2f, shafts %.2f) | post %.2f\n",
                    frame, sum_ms / frame, 1000.0 * frame / sum_ms, sum_xform / frame, sum_shadow / frame,
                    sum_setup / frame, sum_raster / frame, sum_ao / frame, sum_shafts / frame,
                    sum_post / frame);
        std::printf("triangles: %u submitted, %u rasterized, %u setup chunks, %u shadow setups\n",
                    s.triangles_in, s.triangles_setup, s.setup_chunks, s.shadow_triangles);
        if (s.transmit_tiles > 0)
            std::printf("coloured shadows: %u sun shadow tiles with transmittance\n", s.transmit_tiles);
        if (s.transparent_tiles > 0)
            std::printf("transparency: %u tiles with fragment lists, %u fragments\n", s.transparent_tiles,
                        s.fragments);
        if (opt.headless) std::printf("last frame hash: %016llx\n", static_cast<unsigned long long>(tw::hash_color(fb)));
    }
    return 0;
}
