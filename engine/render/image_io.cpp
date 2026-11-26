#include "render/image_io.hpp"

#include <cstdio>
#include <vector>

namespace tw {

bool write_ppm(const char* path, const Framebuffer& fb) {
    std::FILE* f = std::fopen(path, "wb");
    if (!f) return false;
    std::fprintf(f, "P6\n%u %u\n255\n", fb.width(), fb.height());
    std::vector<u8> row(usize(fb.width()) * 3);
    bool ok = true;
    for (u32 y = 0; y < fb.height() && ok; ++y) {
        const u32* src = fb.color() + usize(y) * fb.stride();
        for (u32 x = 0; x < fb.width(); ++x) {
            row[x * 3 + 0] = u8(src[x] >> 16);
            row[x * 3 + 1] = u8(src[x] >> 8);
            row[x * 3 + 2] = u8(src[x]);
        }
        ok = std::fwrite(row.data(), 1, row.size(), f) == row.size();
    }
    return std::fclose(f) == 0 && ok;
}

u64 hash_color(const Framebuffer& fb) {
    u64 h = 0xcbf29ce484222325ull;
    for (u32 y = 0; y < fb.height(); ++y) {
        const u32* src = fb.color() + usize(y) * fb.stride();
        for (u32 x = 0; x < fb.width(); ++x) {
            for (int s = 0; s < 24; s += 8) {
                h ^= (src[x] >> s) & 0xFFu;
                h *= 0x100000001b3ull;
            }
        }
    }
    return h;
}

} // namespace tw
