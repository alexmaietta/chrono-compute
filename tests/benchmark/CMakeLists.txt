# SPDX-License-Identifier: BSD-3-Clause
include(third_party/google_benchmark)

add_library(chrono_compute_benchmark_support INTERFACE)
target_sources(
    chrono_compute_benchmark_support
    INTERFACE
        "${CMAKE_CURRENT_SOURCE_DIR}/support/BenchmarkMain.cpp"
)
target_include_directories(chrono_compute_benchmark_support INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(chrono_compute_benchmark_support INTERFACE benchmark::benchmark)

function(chrono_compute_add_benchmark name)
    cmake_parse_arguments(PARSE_ARGV 1 ARG "" "" "LIBRARIES;SOURCES")
    add_executable(${name} ${ARG_SOURCES})
    target_link_libraries(
        ${name}
        PRIVATE
            ${ARG_LIBRARIES}
            chrono_compute_warnings
            chrono_compute_benchmark_support
    )
endfunction()

add_subdirectory(autodiff)
add_subdirectory(autodiff/optim)
add_subdirectory(spatial/bvh)
add_subdirectory(spatial/mesh)
add_subdirectory(spatial/heightfield)
add_subdirectory(runtime/graphics)
add_subdirectory(runtime/texture)
add_subdirectory(runtime/utils)
add_subdirectory(image)
