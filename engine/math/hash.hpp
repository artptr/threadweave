#pragma once

#include "core/types.hpp"

namespace tw {

// Integer lattice hash for procedural noise (portable: integer ops only, identical everywhere).
TW_FORCEINLINE constexpr u32 hash3i(i32 x, i32 y, i32 z) {
    u32 h = u32(x) * 0x8DA6B343u ^ u32(y) * 0xD8163841u ^ u32(z) * 0xCB1AB31Fu;
    h ^= h >> 13;
    h *= 0x5BD1E995u;
    h ^= h >> 15;
    return h;
}
// [0, 1] from the low 24 bits.
TW_FORCEINLINE constexpr float hash_unit(u32 h) {
    return float(h & 0xFFFFFFu) * (1.0f / 16777215.0f);
}

} // namespace tw
