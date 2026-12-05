add_executable(tw_tests
    test_main.cpp
    test_math.cpp
    test_jobs.cpp
    test_raster.cpp
    test_determinism.cpp
    test_mesh.cpp
    test_shadows.cpp
    test_ssao.cpp
    test_transparency.cpp
    test_light_shafts.cpp
    test_bloom.cpp
    test_texture.cpp
    test_sea.cpp
)
target_link_libraries(tw_tests PRIVATE tw::engine tw::warnings)

add_test(NAME unit COMMAND tw_tests)

# Hard project rule: no intrinsics / inline assembly anywhere in first-party code.
add_test(NAME portability
    COMMAND ${CMAKE_COMMAND} -DROOT=${PROJECT_SOURCE_DIR} -P ${PROJECT_SOURCE_DIR}/tools/check_portability.cmake)
