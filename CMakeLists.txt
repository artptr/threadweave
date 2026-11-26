cmake_minimum_required(VERSION 3.24)

project(threadweave
    VERSION 0.1.0
    DESCRIPTION "Experimental multithreaded software-rendered 3D engine"
    LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(TW_WITH_SDL3     "Build the SDL3 window presenter (otherwise headless only)" ON)
option(TW_BUILD_TESTS   "Build unit tests" ON)
option(TW_BUILD_BENCH   "Build the benchmark executable" ON)
option(TW_NATIVE_ARCH   "Tune codegen for the host CPU (local benchmarking only, never in CI)" OFF)
option(TW_VEC_REPORT    "Emit compiler auto-vectorization remarks" OFF)
option(TW_LTO           "Enable link-time optimization in optimized builds" ON)
set(TW_SANITIZE "" CACHE STRING "Sanitizer to enable: '', 'address', 'thread', 'undefined'")

include(cmake/CompilerFlags.cmake)
include(cmake/Dependencies.cmake)

add_subdirectory(engine)
add_subdirectory(app)

if(TW_BUILD_BENCH)
    add_subdirectory(bench)
endif()

if(TW_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
