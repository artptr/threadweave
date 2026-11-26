#pragma once

#include "core/types.hpp"
#include "render/framebuffer.hpp"

namespace tw {

// Writes the visible area of the colour plane as binary PPM (P6). Returns false on I/O error.
bool write_ppm(const char* path, const Framebuffer& fb);

// FNV-1a over the visible colour pixels. Used to check determinism and catch regressions.
u64 hash_color(const Framebuffer& fb);

} // namespace tw
