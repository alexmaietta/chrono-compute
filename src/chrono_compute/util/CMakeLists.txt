# SPDX-License-Identifier: BSD-3-Clause
set(chrono_compute_build_info "${CMAKE_CURRENT_BINARY_DIR}/build_info.h")
add_custom_target(
    chrono_compute_build_info
    ALL
    COMMAND
        "${CMAKE_COMMAND}" "-DSOURCE=${PROJECT_SOURCE_DIR}" "-DOUTPUT=${chrono_compute_build_info}"
        "-DVERSION=${PROJECT_VERSION}" "-DPRERELEASE=${CHRONO_COMPUTE_PRERELEASE}" -P
        "${PROJECT_SOURCE_DIR}/cmake/ChronoComputeBuildInfo.cmake"
    BYPRODUCTS
        "${chrono_compute_build_info}"
    VERBATIM
)

chrono_compute_library(
    util
    SOURCES
        capi.cpp
        disk_cache.cpp
        disk_cache.h
        environment.cpp
        error.cpp
        handle.cpp
        library.cpp
        log.cpp
        message.cpp
        retirement.cpp
        text.cpp
        thread_pool.cpp
        thread_pool.h
        version.cpp
    PUBLIC_HEADERS
        capi.h
        capi_call.h
        environment.h
        error.h
        handle.h
        library.h
        log.h
        message.h
        retirement.h
        span.h
        text.h
        version.h
    PRIVATE_DEPENDS
        fmt
)
add_dependencies(chrono_compute_util chrono_compute_build_info)
target_include_directories(chrono_compute_util PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(chrono_compute_util PRIVATE ${CMAKE_DL_LIBS})
