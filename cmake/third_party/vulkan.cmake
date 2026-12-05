# SPDX-License-Identifier: BSD-3-Clause
FetchContent_Declare(
    vulkan_headers
    URL
        https://github.com/KhronosGroup/Vulkan-Headers/archive/refs/tags/vulkan-sdk-1.4.363.0.tar.gz
    URL_HASH SHA256=4a078be12bef21cfebc09d878b77a63cff9d68f899254a0b00d0e37ef73e7f7e
    SOURCE_SUBDIR none
)
FetchContent_MakeAvailable(vulkan_headers)

FetchContent_Declare(
    spirv_headers
    URL
        https://github.com/KhronosGroup/SPIRV-Headers/archive/refs/tags/vulkan-sdk-1.4.363.0.tar.gz
    URL_HASH SHA256=5b3a0d099f5c7649e29c0938476c462e71d66ad89a0bde42fa1ba3eb476956c9
    SOURCE_SUBDIR none
)
FetchContent_MakeAvailable(spirv_headers)

set(VULKAN_HEADERS_INSTALL_DIR "${vulkan_headers_SOURCE_DIR}" CACHE PATH "" FORCE)
set(VOLK_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    volk
    URL
        https://github.com/zeux/volk/archive/refs/tags/vulkan-sdk-1.4.363.0.tar.gz
    URL_HASH SHA256=1547d8d74395d4048fb3f4a6313da56db626e89b55db238d0d7e8944c8a645f3
)
FetchContent_MakeAvailable(volk)

FetchContent_Declare(
    vma
    URL
        https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator/archive/refs/tags/v3.4.0.tar.gz
    URL_HASH SHA256=822aa850c6ce77346ae96a8a1d351d52e77e85929f35363849a0a4e638e0a2a1
    SOURCE_SUBDIR none
)
FetchContent_MakeAvailable(vma)

file(
    CONFIGURE
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/chrono_compute_vma.cpp"
    CONTENT "#define VMA_IMPLEMENTATION\n#include <volk.h>\n#include <vk_mem_alloc.h>\n"
)
add_library(chrono_compute_vulkan STATIC "${CMAKE_CURRENT_BINARY_DIR}/chrono_compute_vma.cpp")
target_include_directories(
    chrono_compute_vulkan
    SYSTEM
    PUBLIC
        "${vma_SOURCE_DIR}/include"
        "${spirv_headers_SOURCE_DIR}/include"
)
target_link_libraries(chrono_compute_vulkan PUBLIC volk::volk)
target_compile_definitions(
    chrono_compute_vulkan
    PUBLIC
        VMA_STATIC_VULKAN_FUNCTIONS=0
        VMA_DYNAMIC_VULKAN_FUNCTIONS=1
)
target_compile_options(chrono_compute_vulkan PRIVATE "$<IF:$<CXX_COMPILER_ID:MSVC>,/w,-w>")
set_target_properties(
    chrono_compute_vulkan
    volk
    PROPERTIES
        POSITION_INDEPENDENT_CODE
            ON
)
add_library(chrono_compute::vulkan ALIAS chrono_compute_vulkan)
