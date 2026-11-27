#pragma once

#include <cstddef>
#include <cstdint>

namespace tw {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i32 = std::int32_t;
using i64 = std::int64_t;
using f32 = float;
using f64 = double;
using usize = std::size_t;

// Alignment used for all hot buffers: one cache line, also wide enough for any SIMD width
// the compiler may auto-vectorize to (AVX-512 / SVE-512).
inline constexpr usize kCacheLine = 64;

} // namespace tw

// Portable aliasing hint. Supported by GCC, Clang and MSVC; not standard C++.
#if defined(_MSC_VER) || defined(__GNUC__) || defined(__clang__)
#define TW_RESTRICT __restrict
#else
#define TW_RESTRICT
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define TW_FORCEINLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define TW_FORCEINLINE inline __attribute__((always_inline))
#else
#define TW_FORCEINLINE inline
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define TW_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define TW_NOINLINE __attribute__((noinline))
#else
#define TW_NOINLINE
#endif
