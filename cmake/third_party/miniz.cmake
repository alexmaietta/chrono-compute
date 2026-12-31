# SPDX-License-Identifier: BSD-3-Clause
include_guard(GLOBAL)
FetchContent_Declare(
    miniz
    URL https://github.com/richgel999/miniz/releases/download/3.0.2/miniz-3.0.2.zip
    URL_HASH SHA256=ada38db0b703a56d3dd6d57bf84a9c5d664921d870d8fea4db153979fb5332c5
    SOURCE_SUBDIR none
)
FetchContent_MakeAvailable(miniz)

add_library(
    chrono_compute_miniz
    STATIC
    "${miniz_SOURCE_DIR}/miniz.c"
)
target_include_directories(
    chrono_compute_miniz
    SYSTEM
    PUBLIC
        "${miniz_SOURCE_DIR}"
)
target_compile_definitions(
    chrono_compute_miniz
    PUBLIC
        MINIZ_NO_ARCHIVE_APIS
        MINIZ_NO_STDIO
        MINIZ_NO_TIME
        MINIZ_NO_ZLIB_COMPATIBLE_NAMES
)
set_target_properties(
    chrono_compute_miniz
    PROPERTIES
        POSITION_INDEPENDENT_CODE ON
)
target_compile_options(
    chrono_compute_miniz
    PRIVATE
        "$<IF:$<C_COMPILER_ID:MSVC>,/w,-w>"
)

install(
    FILES
        "${miniz_SOURCE_DIR}/LICENSE"
    DESTINATION "${chrono_compute_license_dir}"
    RENAME miniz.txt
)
