# SPDX-License-Identifier: BSD-3-Clause
cmake_minimum_required(VERSION 3.22...4.2)

file(READ "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" chrono_compute_version_file)
string(STRIP "${chrono_compute_version_file}" chrono_compute_version_file)
if(NOT chrono_compute_version_file MATCHES "^([0-9]+\\.[0-9]+\\.[0-9]+)((a|b|rc)[0-9]+)?$")
    message(
        FATAL_ERROR
        "VERSION holds \"${chrono_compute_version_file}\", which is not X.Y.Z, optionally followed by aN, bN or rcN"
    )
endif()
set(chrono_compute_release_version "${CMAKE_MATCH_1}")
set(CHRONO_COMPUTE_PRERELEASE "${CMAKE_MATCH_2}")

project(
    chrono_compute
    VERSION ${chrono_compute_release_version}
    DESCRIPTION
        "A cross-platform, vendor-agnostic GPU compute and render hardware interface for simulation and rendering"
    HOMEPAGE_URL "https://github.com/alexmaietta/chrono-compute"
    LANGUAGES
        C
        CXX
)
set(CHRONO_COMPUTE_VERSION "${PROJECT_VERSION}${CHRONO_COMPUTE_PRERELEASE}")
set_property(
    DIRECTORY
    APPEND
    PROPERTY
        CMAKE_CONFIGURE_DEPENDS
            "${PROJECT_SOURCE_DIR}/VERSION"
)

option(CHRONO_COMPUTE_BUILD_TESTS "Build tests" OFF)
option(CHRONO_COMPUTE_BUILD_PYTHON "Build the Python bindings" OFF)
option(CHRONO_COMPUTE_INSTALL "Install libraries and headers" ${PROJECT_IS_TOP_LEVEL})
option(CHRONO_COMPUTE_COVERAGE "Instrument code coverage" OFF)
option(
    CHRONO_COMPUTE_WARNINGS_AS_ERRORS
    "Fail on compiler and linker warnings in chrono_compute's own targets"
    OFF
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(WIN32)
    add_compile_definitions(
        NOMINMAX
        WIN32_LEAN_AND_MEAN
        _CRT_SECURE_NO_WARNINGS
    )
endif()
add_compile_options("$<$<CXX_COMPILER_ID:MSVC>:/utf-8>")

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib")
set(CHRONO_COMPUTE_SOURCE_INCLUDE_DIR "${PROJECT_SOURCE_DIR}/src")
set(CHRONO_COMPUTE_GENERATED_INCLUDE_DIR "${PROJECT_BINARY_DIR}/include")

include(FetchContent)
include(GNUInstallDirs)
include(cmake/ChronoComputeLibraries.cmake)
include(cmake/third_party/dlpack.cmake)
include(cmake/third_party/fmt.cmake)
include(cmake/third_party/json.cmake)
include(cmake/third_party/slang.cmake)
include(cmake/third_party/vulkan.cmake)
include(cmake/chrono_computeKernels.cmake)
include(cmake/chrono_computePython.cmake)

add_subdirectory(src/chrono_compute)

if(CHRONO_COMPUTE_INSTALL)
    include(cmake/ChronoComputeInstall.cmake)
endif()

if(CHRONO_COMPUTE_BUILD_TESTS)
    enable_testing()
    set(CHRONO_COMPUTE_TEST_TIMEOUT_SECONDS 60)
    set(CHRONO_COMPUTE_TEST_ENVIRONMENT "CHRONO_COMPUTE_GPU_STALL_SECONDS=5")
    include(cmake/third_party/google_test.cmake)
    add_subdirectory(tests)
endif()

if(CHRONO_COMPUTE_BUILD_PYTHON)
    include(cmake/third_party/nanobind.cmake)
    add_subdirectory(src/chrono_compute/python)
endif()
