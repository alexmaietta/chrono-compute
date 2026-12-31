# SPDX-License-Identifier: BSD-3-Clause
include_guard(GLOBAL)
FetchContent_Declare(
    volk
    URL https://github.com/zeux/volk/archive/refs/tags/vulkan-sdk-1.4.363.0.tar.gz
    URL_HASH SHA256=1547d8d74395d4048fb3f4a6313da56db626e89b55db238d0d7e8944c8a645f3
    SOURCE_SUBDIR none
)
FetchContent_MakeAvailable(volk)

add_library(
    chrono_compute_volk
    STATIC
    "${volk_SOURCE_DIR}/volk.c"
)
target_include_directories(
    chrono_compute_volk
    SYSTEM
    PUBLIC
        "${volk_SOURCE_DIR}"
)
target_compile_definitions(
    chrono_compute_volk
    PUBLIC
        VK_NO_PROTOTYPES
)
target_link_libraries(
    chrono_compute_volk
    PUBLIC
        chrono_compute::vulkan_headers
        ${CMAKE_DL_LIBS}
)
set_target_properties(
    chrono_compute_volk
    PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        C_VISIBILITY_PRESET hidden
)
target_compile_options(
    chrono_compute_volk
    PRIVATE
        "$<IF:$<C_COMPILER_ID:MSVC>,/w,-w>"
)

install(
    FILES
        "${volk_SOURCE_DIR}/LICENSE.md"
    DESTINATION "${chrono_compute_license_dir}"
    RENAME volk.md
)
