add_executable(threadweave_app
    main.cpp
    present_headless.cpp
)
set_target_properties(threadweave_app PROPERTIES OUTPUT_NAME threadweave)
target_link_libraries(threadweave_app PRIVATE tw::engine tw::warnings)

if(TW_WITH_SDL3)
    target_sources(threadweave_app PRIVATE present_sdl3.cpp)
    target_compile_definitions(threadweave_app PRIVATE TW_HAS_SDL3=1)
    target_link_libraries(threadweave_app PRIVATE SDL3::SDL3)
endif()

# Put the executable at the top of the build dir: build/<preset>/threadweave
set_target_properties(threadweave_app PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
