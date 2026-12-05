# The engine core. Zero third-party dependencies: only the C++20 standard library and threads.
add_library(threadweave STATIC
    jobs/job_system.cpp
    render/framebuffer.cpp
    render/mesh.cpp
    render/raster.cpp
    render/shading.cpp
    render/shadow_cache.cpp
    render/texture.cpp
    render/ssao.cpp
    render/sea.cpp
    render/heightfield.cpp
    render/shafts.cpp
    render/bloom.cpp
    render/pipeline.cpp
    render/image_io.cpp
    demo/castle_scene.cpp
    demo/coast_scene.cpp
    demo/demo_scene.cpp
    demo/grass.cpp
    demo/jungle_scene.cpp
    demo/sanctuary_scene.cpp
    demo/scene.cpp
    demo/tree_gen.cpp
    demo/tree_scene.cpp
    demo/fir_gen.cpp
    demo/forest_scene.cpp
    demo/impostor_bake.cpp
    demo/undergrowth.cpp
)
add_library(tw::engine ALIAS threadweave)

target_include_directories(threadweave PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(threadweave
    PUBLIC  Threads::Threads tw::optimize
    PRIVATE tw::warnings)
