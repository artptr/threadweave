#pragma once

#include "render/framebuffer.hpp"
#include "render/pipeline.hpp"

#include <memory>
#include <string>

namespace tw {

// Where finished frames go. The engine never knows about windows or files.
class Presenter {
public:
    virtual ~Presenter() = default;
    // Processes OS/input events. Returns false when the user asked to quit.
    virtual bool pump_events() = 0;
    virtual void present(const Framebuffer& fb, const FrameStats& stats, u32 frame_index) = 0;
};

// Writes PPM files to `out_dir`: every `save_every`-th frame, plus always the last frame.
std::unique_ptr<Presenter> make_headless_presenter(std::string out_dir, u32 save_every, u32 total_frames);

#ifdef TW_HAS_SDL3
// Window presenter (the only code that touches SDL). Returns nullptr if SDL fails to start.
std::unique_ptr<Presenter> make_sdl3_presenter(u32 width, u32 height, unsigned threads);
#endif

} // namespace tw
