#include "presenter.hpp"
#include "render/image_io.hpp"

#include <cstdio>
#include <filesystem>
#include <system_error>

namespace tw {

namespace {

class HeadlessPresenter final : public Presenter {
public:
    HeadlessPresenter(std::string out_dir, u32 save_every, u32 total_frames)
        : out_dir_(std::move(out_dir)), save_every_(save_every), total_frames_(total_frames) {
        std::error_code ec;
        std::filesystem::create_directories(out_dir_, ec);
        if (ec) std::fprintf(stderr, "warning: cannot create %s: %s\n", out_dir_.c_str(), ec.message().c_str());
    }

    bool pump_events() override { return true; }

    void present(const Framebuffer& fb, const FrameStats&, u32 frame) override {
        const bool last = frame + 1 == total_frames_;
        const bool periodic = save_every_ != 0 && frame % save_every_ == 0;
        if (!last && !periodic) return;
        char name[64];
        std::snprintf(name, sizeof(name), "frame_%05u.ppm", frame);
        const std::string path = (std::filesystem::path(out_dir_) / name).string();
        if (!write_ppm(path.c_str(), fb)) std::fprintf(stderr, "warning: failed to write %s\n", path.c_str());
        else if (last) std::printf("wrote %s\n", path.c_str());
    }

private:
    std::string out_dir_;
    u32 save_every_;
    u32 total_frames_;
};

} // namespace

std::unique_ptr<Presenter> make_headless_presenter(std::string out_dir, u32 save_every, u32 total_frames) {
    return std::make_unique<HeadlessPresenter>(std::move(out_dir), save_every, total_frames);
}

} // namespace tw
