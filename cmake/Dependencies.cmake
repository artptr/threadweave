# Third-party dependencies. The engine library itself has none; only the app's
# window presenter uses SDL3 (prefers a system install, else fetches a pinned tag).

if(TW_WITH_SDL3)
    find_package(SDL3 CONFIG QUIET)
    if(NOT SDL3_FOUND)
        include(FetchContent)
        set(SDL_SHARED OFF CACHE BOOL "" FORCE)
        set(SDL_STATIC ON CACHE BOOL "" FORCE)
        set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
        set(SDL_TESTS OFF CACHE BOOL "" FORCE)
        set(SDL_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(SDL_INSTALL OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(SDL3
            GIT_REPOSITORY https://github.com/libsdl-org/SDL.git
            GIT_TAG        release-3.4.18
            GIT_SHALLOW    TRUE
            SYSTEM)
        message(STATUS "threadweave: SDL3 not found on system, fetching release-3.4.18")
        FetchContent_MakeAvailable(SDL3)
    endif()
endif()
