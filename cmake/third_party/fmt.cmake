# SPDX-License-Identifier: BSD-3-Clause
FetchContent_Declare(
    fmt
    URL
        https://github.com/fmtlib/fmt/archive/refs/tags/12.1.0.tar.gz
    URL_HASH SHA256=ea7de4299689e12b6dddd392f9896f08fb0777ac7168897a244a6d6085043fea
    SOURCE_SUBDIR none
)
FetchContent_MakeAvailable(fmt)

set(CHRONO_COMPUTE_FMT_INCLUDEDIR "${CMAKE_INSTALL_INCLUDEDIR}/chrono_compute/third_party")

add_library(chrono_compute_fmt INTERFACE)
target_include_directories(
    chrono_compute_fmt
    SYSTEM
    INTERFACE
        "$<BUILD_INTERFACE:${fmt_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CHRONO_COMPUTE_FMT_INCLUDEDIR}>"
)
target_compile_definitions(chrono_compute_fmt INTERFACE FMT_HEADER_ONLY)
target_compile_options(chrono_compute_fmt INTERFACE "$<$<CXX_COMPILER_ID:MSVC>:/utf-8>")
set_target_properties(
    chrono_compute_fmt
    PROPERTIES
        EXPORT_NAME
            fmt
)
add_library(chrono_compute::fmt ALIAS chrono_compute_fmt)

if(CHRONO_COMPUTE_INSTALL)
    install(TARGETS chrono_compute_fmt EXPORT chrono_compute_targets)
    install(
        DIRECTORY
            "${fmt_SOURCE_DIR}/include/fmt"
        DESTINATION "${CHRONO_COMPUTE_FMT_INCLUDEDIR}"
    )
endif()
