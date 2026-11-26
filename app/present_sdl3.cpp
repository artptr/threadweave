// The only translation unit that includes SDL. SDL is used purely as a blitter + event pump:
// the CPU framebuffer is uploaded into a streaming texture once per frame.
#include "presenter.hpp"

#define SDL_MAIN_HANDLED
#define SDL_MAIN_NOIMPL
#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>

#include <cstdio>

namespace tw {

namespace {

class Sdl3Presenter final : public Presenter {
public:
    Sdl3Presenter(SDL_Window* window, SDL_Renderer* renderer, SDL_Texture* texture, unsigned threads)
        : window_(window), renderer_(renderer), texture_(texture), threads_(threads) {}

    ~Sdl3Presenter() override {
        SDL_DestroyTexture(texture_);
        SDL_DestroyRenderer(renderer_);
        SDL_DestroyWindow(window_);
        SDL_Quit();
    }

    bool pump_events() override {
        SDL_Event e;
        while (SDL_PollEvent(&e)) {
            if (e.type == SDL_EVENT_QUIT) return false;
            if (e.type == SDL_EVENT_KEY_DOWN && (e.key.key == SDLK_ESCAPE || e.key.key == SDLK_Q)) return false;
        }
        return true;
    }

    void present(const Framebuffer& fb, const FrameStats& stats, u32) override {
        SDL_UpdateTexture(texture_, nullptr, fb.color(), int(fb.stride() * sizeof(u32)));
        SDL_RenderTexture(renderer_, texture_, nullptr, nullptr);
        SDL_RenderPresent(renderer_);
        update_title(fb, stats);
    }

private:
    void update_title(const Framebuffer& fb, const FrameStats& stats) {
        ++frames_;
        acc_xform_ += stats.transform_ms;
        acc_setup_ += stats.setup_ms;
        acc_raster_ += stats.raster_ms;
        const Uint64 now = SDL_GetTicksNS();
        if (last_ns_ == 0) last_ns_ = now;
        const double dt = double(now - last_ns_) * 1e-9;
        if (dt < 0.5) return;
        char title[256];
        std::snprintf(title, sizeof(title),
                      "threadweave | %ux%u | %u threads | %.1f fps | xform %.2f  setup %.2f  raster+shade %.2f ms "
                      "| %u tris",
                      fb.width(), fb.height(), threads_, double(frames_) / dt, acc_xform_ / frames_,
                      acc_setup_ / frames_, acc_raster_ / frames_, stats.triangles_setup);
        SDL_SetWindowTitle(window_, title);
        frames_ = 0;
        acc_xform_ = acc_setup_ = acc_raster_ = 0.0;
        last_ns_ = now;
    }

    SDL_Window* window_;
    SDL_Renderer* renderer_;
    SDL_Texture* texture_;
    unsigned threads_;
    u32 frames_ = 0;
    double acc_xform_ = 0, acc_setup_ = 0, acc_raster_ = 0;
    Uint64 last_ns_ = 0;
};

} // namespace

std::unique_ptr<Presenter> make_sdl3_presenter(u32 width, u32 height, unsigned threads) {
    SDL_SetMainReady();
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        std::fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
        return nullptr;
    }
    SDL_Window* window = SDL_CreateWindow("threadweave", int(width), int(height), SDL_WINDOW_RESIZABLE);
    SDL_Renderer* renderer = window ? SDL_CreateRenderer(window, nullptr) : nullptr;
    SDL_Texture* texture = renderer ? SDL_CreateTexture(renderer, SDL_PIXELFORMAT_XRGB8888,
                                                        SDL_TEXTUREACCESS_STREAMING, int(width), int(height))
                                    : nullptr;
    if (!texture) {
        std::fprintf(stderr, "SDL window setup failed: %s\n", SDL_GetError());
        if (renderer) SDL_DestroyRenderer(renderer);
        if (window) SDL_DestroyWindow(window);
        SDL_Quit();
        return nullptr;
    }
    SDL_SetRenderVSync(renderer, 0); // measure the renderer, not the display
    SDL_SetRenderLogicalPresentation(renderer, int(width), int(height), SDL_LOGICAL_PRESENTATION_LETTERBOX);
    return std::make_unique<Sdl3Presenter>(window, renderer, texture, threads);
}

} // namespace tw
