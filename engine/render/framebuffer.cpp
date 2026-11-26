#include "render/framebuffer.hpp"

#include "core/assert.hpp"

namespace tw {

void Framebuffer::resize(u32 width, u32 height) {
    TW_CHECK(width > 0 && height > 0 && width <= 8192 && height <= 8192);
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
}

} // namespace tw
