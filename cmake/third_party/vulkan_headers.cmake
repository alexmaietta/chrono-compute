# SPDX-License-Identifier: BSD-3-Clause
include_guard(GLOBAL)
FetchContent_Declare(
    vulkan_headers
    URL
        https://github.com/KhronosGroup/Vulkan-Headers/archive/refs/tags/vulkan-sdk-1.4.363.0.tar.gz
    URL_HASH SHA256=4a078be12bef21cfebc09d878b77a63cff9d68f899254a0b00d0e37ef73e7f7e
    SOURCE_SUBDIR none
)
FetchContent_MakeAvailable(vulkan_headers)

set(chrono_compute_vulkan_include_dir
    "${CMAKE_INSTALL_DATADIR}/chrono_compute/vulkan_headers/include"
)
add_library(chrono_compute_vulkan_headers INTERFACE)
add_library(
    chrono_compute::vulkan_headers
    ALIAS
    chrono_compute_vulkan_headers
)
target_include_directories(
    chrono_compute_vulkan_headers
    SYSTEM
    INTERFACE
        "$<BUILD_INTERFACE:${vulkan_headers_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${chrono_compute_vulkan_include_dir}>"
)
set_target_properties(
    chrono_compute_vulkan_headers
    PROPERTIES
        EXPORT_NAME vulkan_headers
)

install(
    DIRECTORY
        "${vulkan_headers_SOURCE_DIR}/LICENSES/"
    DESTINATION "${chrono_compute_license_dir}/vulkan_headers"
)
