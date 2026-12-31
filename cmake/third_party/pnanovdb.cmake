# SPDX-License-Identifier: BSD-3-Clause
include_guard(GLOBAL)
FetchContent_Declare(
    pnanovdb
    URL
        https://raw.githubusercontent.com/AcademySoftwareFoundation/openvdb/v14.0.0/nanovdb/nanovdb/PNanoVDB.h
    URL_HASH SHA256=babd0a1df29d8cfd371c9d05387f219f28e5aa29f1e98f25fdcc4bc8cf862037
    DOWNLOAD_NO_EXTRACT TRUE
)
FetchContent_Declare(
    openvdb_license
    URL
        https://raw.githubusercontent.com/AcademySoftwareFoundation/openvdb/v14.0.0/LICENSE
    URL_HASH SHA256=a6cba85bc92e0cff7a450b1d873c0eaa2e9fc96bf472df0247a26bec77bf3ff9
    DOWNLOAD_NO_EXTRACT TRUE
)
FetchContent_MakeAvailable(
    pnanovdb
    openvdb_license
)

set(chrono_compute_pnanovdb_include_dir "${CMAKE_CURRENT_BINARY_DIR}/pnanovdb/include")
configure_file(
    "${pnanovdb_SOURCE_DIR}/PNanoVDB.h"
    "${chrono_compute_pnanovdb_include_dir}/nanovdb/PNanoVDB.h"
    COPYONLY
)

install(
    FILES
        "${openvdb_license_SOURCE_DIR}/LICENSE"
    DESTINATION "${chrono_compute_license_dir}"
    RENAME pnanovdb.txt
)
