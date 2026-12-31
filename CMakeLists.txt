# SPDX-License-Identifier: BSD-3-Clause
cmake_minimum_required(VERSION 3.28)

include("${CMAKE_CURRENT_LIST_DIR}/cmake/ChronoComputeVersion.cmake")

project(
    chrono_compute
    VERSION ${chrono_compute_release_version}
    DESCRIPTION "Cross-platform, cross-vendor GPU compute for physics and rendering"
    HOMEPAGE_URL "https://github.com/alexmaietta/chrono-compute"
    LANGUAGES
        C
        CXX
)

option(CHRONO_COMPUTE_BUILD_TESTS "Build the tests" OFF)
option(CHRONO_COMPUTE_BUILD_PYTHON "Build the Python package" OFF)
option(CHRONO_COMPUTE_BUILD_BENCHMARKS "Build the benchmarks" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(chrono_compute_rpath_origin "$<IF:$<PLATFORM_ID:Darwin>,@loader_path,$ORIGIN>")
list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")

include(FetchContent)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(chrono_compute_license_dir "${CMAKE_INSTALL_DATADIR}/licenses/chrono_compute")
include(third_party/slang)
include(third_party/vulkan_headers)
include(third_party/volk)
include(third_party/vma)
include(third_party/nlohmann_json)
include(third_party/pnanovdb)
include(third_party/miniz)
include(ChronoComputeBuildInfo)
include(ChronoComputeRuntimeLibraries)
include(chrono_compute_embed)
include(chrono_compute_kernels)

add_library(chrono_compute_warnings INTERFACE)
target_compile_options(
    chrono_compute_warnings
    INTERFACE
        "$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall;-Wextra;-Wpedantic>"
        "$<$<CXX_COMPILER_ID:MSVC>:/W4;/wd4714;/utf-8>"
)
target_compile_definitions(
    chrono_compute_warnings
    INTERFACE
        "$<$<PLATFORM_ID:Windows>:NOMINMAX;_CRT_SECURE_NO_WARNINGS>"
)

add_subdirectory(tools/kernel_compiler)
add_subdirectory(src/chrono_compute)
include(ChronoComputeInstall)

if(CHRONO_COMPUTE_BUILD_PYTHON)
    include(third_party/nanobind)
    add_subdirectory(python)
endif()

if(CHRONO_COMPUTE_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
    add_subdirectory(tools/driver_check)
    if(CHRONO_COMPUTE_BUILD_PYTHON)
        add_subdirectory(tests/python)
    endif()
endif()

if(CHRONO_COMPUTE_BUILD_BENCHMARKS)
    add_subdirectory(tests/benchmark)
endif()
