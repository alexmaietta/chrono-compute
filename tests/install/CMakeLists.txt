# SPDX-License-Identifier: BSD-3-Clause
cmake_minimum_required(VERSION 3.25)
project(chrono_compute_install_check LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)

find_package(
    chrono_compute
    ${CHRONO_COMPUTE_VERSION}
    EXACT
    REQUIRED
    COMPONENTS
        util
        profiler
)
add_executable(consumer main.cpp)
target_link_libraries(
    consumer
    PRIVATE
        chrono_compute::util
        chrono_compute::profiler
        chrono_compute::fmt
)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_package(PkgConfig REQUIRED)
else()
    find_package(PkgConfig)
endif()
if(PKG_CONFIG_FOUND)
    pkg_check_modules(chrono_compute_pc REQUIRED IMPORTED_TARGET chrono_compute)
    add_executable(pkg_config_consumer main.cpp)
    target_link_libraries(
        pkg_config_consumer
        PRIVATE
            PkgConfig::chrono_compute_pc
            chrono_compute::fmt
    )
endif()
