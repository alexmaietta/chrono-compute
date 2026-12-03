# SPDX-License-Identifier: BSD-3-Clause
FetchContent_Declare(
    fmt
    URL
        https://github.com/fmtlib/fmt/archive/refs/tags/12.1.0.tar.gz
    URL_HASH SHA256=ea7de4299689e12b6dddd392f9896f08fb0777ac7168897a244a6d6085043fea
    SOURCE_SUBDIR none
)
FetchContent_MakeAvailable(fmt)

add_library(chrono_compute_fmt INTERFACE)
target_include_directories(chrono_compute_fmt SYSTEM INTERFACE "${fmt_SOURCE_DIR}/include")
target_compile_definitions(chrono_compute_fmt INTERFACE FMT_HEADER_ONLY)
add_library(chrono_compute::fmt ALIAS chrono_compute_fmt)
