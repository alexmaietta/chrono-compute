# SPDX-License-Identifier: BSD-3-Clause
include_guard(GLOBAL)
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
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/vma.cpp"
    CONTENT
        "#define VMA_IMPLEMENTATION\n#include <volk.h>\n#include <vk_mem_alloc.h>\n"
)
add_library(
    chrono_compute_vma
    STATIC
    "${CMAKE_CURRENT_BINARY_DIR}/vma.cpp"
)
target_include_directories(
    chrono_compute_vma
    SYSTEM
    PUBLIC
        "${vma_SOURCE_DIR}/include"
)
target_link_libraries(
    chrono_compute_vma
    PUBLIC
        chrono_compute_volk
)
target_compile_definitions(
    chrono_compute_vma
    PUBLIC
        VMA_STATIC_VULKAN_FUNCTIONS=0
        VMA_DYNAMIC_VULKAN_FUNCTIONS=1
)
set_target_properties(
    chrono_compute_vma
    PROPERTIES
        POSITION_INDEPENDENT_CODE ON
)
target_compile_options(
    chrono_compute_vma
    PRIVATE
        "$<IF:$<CXX_COMPILER_ID:MSVC>,/w,-w>"
)

install(
    FILES
        "${vma_SOURCE_DIR}/LICENSE.txt"
    DESTINATION "${chrono_compute_license_dir}"
    RENAME vma.txt
)
