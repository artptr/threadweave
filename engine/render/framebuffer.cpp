#include "render/framebuffer.hpp"

#include "core/assert.hpp"

namespace tw {

void Framebuffer::resize(u32 width, u32 height, u32 samples) {
    TW_CHECK(width > 0 && height > 0 && width <= 8192 && height <= 8192);
    TW_CHECK(samples == 1 || samples == kMaxSamples);
    samples_ = samples;
    width_ = width;
    height_ = height;
    stride_ = (width + kTileSize - 1) / kTileSize * kTileSize;
    padded_h_ = (height + kTileSize - 1) / kTileSize * kTileSize;
    const usize n = usize(stride_) * padded_h_;
    color_.resize(n);
    depth_.resize(n);
    visibility_.resize(n);
    color_.fill(0);
    depth_.fill(0.0f);
    visibility_.fill(kNoTriangle);
    sample_depth_.resize(n * (samples - 1));
    sample_visibility_.resize(n * (samples - 1));
    sample_depth_.fill(0.0f);
    sample_visibility_.fill(kNoTriangle);
    if (hdr_enabled_) {
        hdr_enabled_ = false;
        enable_hdr();
    }
}

void Framebuffer::enable_hdr() {
    if (hdr_enabled_) return;
    hdr_enabled_ = true;
    for (AlignedArray<float>& p : hdr_) {
        p.resize(usize(stride_) * padded_h_);
        p.fill(0.0f);
    }
}

} // namespace tw
