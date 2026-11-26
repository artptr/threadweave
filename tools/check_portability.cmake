# Fails if first-party code uses CPU intrinsics, intrinsic headers or inline assembly.
# Run: cmake -DROOT=<repo> -P tools/check_portability.cmake   (also registered as a ctest)

if(NOT ROOT)
    set(ROOT ${CMAKE_CURRENT_LIST_DIR}/..)
endif()

file(GLOB_RECURSE sources
    ${ROOT}/engine/*.hpp ${ROOT}/engine/*.cpp
    ${ROOT}/app/*.hpp ${ROOT}/app/*.cpp
    ${ROOT}/bench/*.hpp ${ROOT}/bench/*.cpp
    ${ROOT}/tests/*.hpp ${ROOT}/tests/*.cpp)

set(forbidden
    "[a-z]*intrin\\.h"     # immintrin.h, xmmintrin.h, intrin.h, ...
    "arm_neon\\.h" "arm_sve\\.h" "altivec\\.h" "wasm_simd128\\.h"
    "__asm" "[^_a-z]asm[ ]*\\(" "asm volatile"
    "_mm[0-9]*_[a-z]"     # x86 intrinsic calls
    "__m128" "__m256" "__m512"
    "v[a-z]+q_[fsu][0-9]+" # NEON intrinsic calls (vaddq_f32, ...)
    "__builtin_ia32" "__builtin_neon")

set(violations "")
foreach(f IN LISTS sources)
    file(STRINGS ${f} lines)
    set(n 0)
    foreach(line IN LISTS lines)
        math(EXPR n "${n} + 1")
        foreach(pat IN LISTS forbidden)
            if(line MATCHES "${pat}")
                file(RELATIVE_PATH rel ${ROOT} ${f})
                string(APPEND violations "  ${rel}:${n}: matches '${pat}'\n")
            endif()
        endforeach()
    endforeach()
endforeach()

if(violations)
    message(FATAL_ERROR "Non-portable code found (no intrinsics / asm allowed):\n${violations}")
endif()
list(LENGTH sources count)
message(STATUS "portability check: ${count} files clean")
