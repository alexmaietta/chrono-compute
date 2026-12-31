# SPDX-License-Identifier: BSD-3-Clause
add_library(chrono_compute SHARED)
add_library(
    chrono_compute::chrono_compute
    ALIAS
    chrono_compute
)
target_sources(
    chrono_compute
    PUBLIC
        FILE_SET HEADERS
        BASE_DIRS
            "${PROJECT_SOURCE_DIR}/src"
)
target_compile_features(
    chrono_compute
    PUBLIC
        cxx_std_17
)
set_target_properties(
    chrono_compute
    PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        WINDOWS_EXPORT_ALL_SYMBOLS ON
        INSTALL_RPATH "$ORIGIN"
)
target_link_libraries(
    chrono_compute
    PRIVATE
        chrono_compute_warnings
        $<BUILD_INTERFACE:nlohmann_json::nlohmann_json>
        ${CMAKE_DL_LIBS}
)

add_subdirectory(runtime)
add_subdirectory(math)
add_subdirectory(autodiff)
add_subdirectory(spatial)
add_subdirectory(collections)
add_subdirectory(image)
