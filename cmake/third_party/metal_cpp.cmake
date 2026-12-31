# SPDX-License-Identifier: BSD-3-Clause
include_guard(GLOBAL)
FetchContent_Declare(
    metal_cpp
    URL https://developer.apple.com/metal/cpp/files/metal-cpp_26.4.zip
    URL_HASH SHA256=4e7587c0f351d782f1f3e7c67c649b40d0ba780c051b2f6729f00ddc61ada28c
)
FetchContent_MakeAvailable(metal_cpp)

file(
    CONFIGURE
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/metal_cpp.cpp"
    CONTENT
        "#define NS_PRIVATE_IMPLEMENTATION\n#define CA_PRIVATE_IMPLEMENTATION\n#define MTL_PRIVATE_IMPLEMENTATION\n#include <Metal/Metal.hpp>\n#include <QuartzCore/QuartzCore.hpp>\n"
)
add_library(
    chrono_compute_metal_cpp
    STATIC
    "${CMAKE_CURRENT_BINARY_DIR}/metal_cpp.cpp"
)
target_include_directories(
    chrono_compute_metal_cpp
    SYSTEM
    PUBLIC
        "${metal_cpp_SOURCE_DIR}"
)
target_compile_features(
    chrono_compute_metal_cpp
    PUBLIC
        cxx_std_17
)
target_link_libraries(
    chrono_compute_metal_cpp
    PUBLIC
        "-framework Foundation"
        "-framework Metal"
        "-framework QuartzCore"
)
set_target_properties(
    chrono_compute_metal_cpp
    PROPERTIES
        POSITION_INDEPENDENT_CODE ON
)

install(
    FILES
        "${metal_cpp_SOURCE_DIR}/LICENSE.txt"
    DESTINATION "${chrono_compute_license_dir}"
    RENAME metal_cpp.txt
)
