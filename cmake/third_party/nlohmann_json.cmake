# SPDX-License-Identifier: BSD-3-Clause
include_guard(GLOBAL)
FetchContent_Declare(
    nlohmann_json
    URL
        https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
    URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
    SYSTEM
    EXCLUDE_FROM_ALL
)
FetchContent_MakeAvailable(nlohmann_json)

install(
    FILES
        "${nlohmann_json_SOURCE_DIR}/LICENSE.MIT"
    DESTINATION "${chrono_compute_license_dir}"
    RENAME nlohmann_json.txt
)
