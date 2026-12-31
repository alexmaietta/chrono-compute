# SPDX-License-Identifier: BSD-3-Clause
include(third_party/google_test)

function(chrono_compute_add_test name)
    cmake_parse_arguments(PARSE_ARGV 1 ARG "RUNS_ON_CPU" "" "LIBRARIES;SOURCES")
    add_executable(${name} ${ARG_SOURCES})
    target_include_directories(
        ${name}
        PRIVATE
            "${PROJECT_SOURCE_DIR}/tests"
    )
    target_link_libraries(
        ${name}
        PRIVATE
            ${ARG_LIBRARIES}
            chrono_compute_warnings
            GTest::gtest_main
    )
    target_compile_options(
        ${name}
        PRIVATE
            "$<$<AND:$<CONFIG:Release>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O1>"
    )
    set(environment
        "VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation"
        "CHRONO_COMPUTE_CACHE_PATH=${PROJECT_BINARY_DIR}/cache"
    )
    add_test(
        NAME ${name}
        COMMAND ${name}
    )
    set_tests_properties(
        ${name}
        PROPERTIES
            ENVIRONMENT "${environment}"
            FAIL_REGULAR_EXPRESSION "VUID-"
    )
    if(ARG_RUNS_ON_CPU)
        add_test(
            NAME ${name}_cpu
            COMMAND ${name}
        )
        set_tests_properties(
            ${name}_cpu
            PROPERTIES
                ENVIRONMENT "${environment};CHRONO_COMPUTE_TEST_DEVICE=cpu"
        )
    endif()
endfunction()

add_subdirectory(unit/runtime/core)
add_subdirectory(unit/runtime/types)
add_subdirectory(unit/runtime/profiler)
add_subdirectory(unit/math)
add_subdirectory(unit/runtime/atomics)
add_subdirectory(unit/runtime/array)
add_subdirectory(unit/autodiff)
add_subdirectory(unit/runtime/device)
add_subdirectory(unit/runtime/backends)
add_subdirectory(unit/runtime/module)
add_subdirectory(unit/autodiff/optim)
add_subdirectory(unit/runtime/compiler)
add_subdirectory(unit/runtime/utils)
add_subdirectory(unit/math/random)
add_subdirectory(unit/math/noise)
add_subdirectory(unit/spatial/bvh)
add_subdirectory(unit/spatial/hash_grid)
add_subdirectory(unit/collections)
add_subdirectory(unit/image)
add_subdirectory(unit/spatial/geometry)
add_subdirectory(unit/spatial/mesh)
add_subdirectory(unit/spatial/heightfield)
add_subdirectory(unit/runtime/graphics)
add_subdirectory(unit/runtime/texture)
add_subdirectory(unit/spatial/volume)
add_subdirectory(unit/runtime/display)
add_subdirectory(unit/runtime/interop)
