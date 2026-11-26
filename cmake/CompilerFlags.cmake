# Shared compiler configuration, exposed as INTERFACE targets.
#
#   tw::warnings  - strict warning set (applied to all first-party code)
#   tw::optimize  - portable optimization flags (no intrinsics, no -march by default)

include(CheckCXXCompilerFlag)
include(CheckIPOSupported)

add_library(tw_warnings INTERFACE)
add_library(tw::warnings ALIAS tw_warnings)

add_library(tw_optimize INTERFACE)
add_library(tw::optimize ALIAS tw_optimize)

if(MSVC)
    target_compile_options(tw_warnings INTERFACE /W4 /permissive- /Zc:__cplusplus /utf-8)
    # /fp:contract allows FMA contraction like -ffp-contract=fast, keeps IEEE semantics otherwise.
    target_compile_options(tw_optimize INTERFACE $<$<NOT:$<CONFIG:Debug>>:/O2 /Oi /fp:contract>)
    if(TW_VEC_REPORT)
        target_compile_options(tw_optimize INTERFACE /Qvec-report:2)
    endif()
else()
    target_compile_options(tw_warnings INTERFACE
        -Wall -Wextra -Wpedantic -Wshadow -Wnon-virtual-dtor -Wcast-align
        -Woverloaded-virtual -Wnull-dereference -Wdouble-promotion)
    # No -ffast-math: output must stay deterministic and IEEE-sane.
    # -fno-math-errno lets sqrt/floor inline; -ffp-contract=fast allows FMA where the target has it.
    target_compile_options(tw_optimize INTERFACE
        -fno-math-errno -ffp-contract=fast
        $<$<NOT:$<CONFIG:Debug>>:-O3>)

    if(TW_NATIVE_ARCH)
        check_cxx_compiler_flag(-march=native TW_HAS_MARCH_NATIVE)
        check_cxx_compiler_flag(-mcpu=native TW_HAS_MCPU_NATIVE)
        if(TW_HAS_MARCH_NATIVE)
            target_compile_options(tw_optimize INTERFACE -march=native)
        elseif(TW_HAS_MCPU_NATIVE)
            target_compile_options(tw_optimize INTERFACE -mcpu=native)
        endif()
    endif()

    if(TW_VEC_REPORT)
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            target_compile_options(tw_optimize INTERFACE
                -Rpass=loop-vectorize -Rpass-missed=loop-vectorize -Rpass-analysis=loop-vectorize)
        else()
            target_compile_options(tw_optimize INTERFACE -fopt-info-vec-optimized -fopt-info-vec-missed)
        endif()
    endif()

    if(TW_SANITIZE)
        target_compile_options(tw_optimize INTERFACE -fsanitize=${TW_SANITIZE} -fno-omit-frame-pointer -g)
        target_link_options(tw_optimize INTERFACE -fsanitize=${TW_SANITIZE})
    endif()
endif()

if(TW_LTO AND NOT TW_SANITIZE)
    check_ipo_supported(RESULT TW_IPO_OK OUTPUT TW_IPO_MSG LANGUAGES CXX)
    if(TW_IPO_OK)
        set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
        set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO ON)
    endif()
endif()

find_package(Threads REQUIRED)
