add_executable(tw_bench bench_main.cpp)
target_link_libraries(tw_bench PRIVATE tw::engine tw::warnings)
set_target_properties(tw_bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
