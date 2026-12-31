# SPDX-License-Identifier: BSD-3-Clause
include_guard(GLOBAL)
set(chrono_compute_slang_version 2026.24.2)
set(chrono_compute_slang_Linux_x86_64
    linux-x86_64
    3f44ec49175057f46ec4391d632c0ee32088e44c84b621694f744684cf39bafc
)
set(chrono_compute_slang_Linux_aarch64
    linux-aarch64
    baed51d976d78514d89d1715cc5a6420ac1b4374d909c3f4326558cd5dd3d830
)
set(chrono_compute_slang_Darwin_x86_64
    macos-x86_64
    dab1be5481d2cba650f731d48a93b25d3aee818393504a2be705a413465f90e0
)
set(chrono_compute_slang_Darwin_aarch64
    macos-aarch64
    e32ec16326f23a1fe707d8006c185497f74e85075645ecf87c628d7d7b1f362f
)
set(chrono_compute_slang_Windows_x86_64
    windows-x86_64
    b02d0ed88d9268734266d41f42b9b813aa55df7aef0d7356bce8f27eaf14bf60
)
set(chrono_compute_slang_Windows_aarch64
    windows-aarch64
    e401dedf5f610581bd14c14dafc4f423e4d6212dead834a8afe2aad5ad1b4eb7
)

string(TOLOWER "${CMAKE_HOST_SYSTEM_PROCESSOR}" chrono_compute_slang_processor)
if(chrono_compute_slang_processor MATCHES "^(amd64|x64)$")
    set(chrono_compute_slang_processor x86_64)
elseif(chrono_compute_slang_processor STREQUAL "arm64")
    set(chrono_compute_slang_processor aarch64)
endif()

set(chrono_compute_slang_release
    "chrono_compute_slang_${CMAKE_HOST_SYSTEM_NAME}_${chrono_compute_slang_processor}"
)
if(NOT DEFINED ${chrono_compute_slang_release})
    message(
        FATAL_ERROR
        "Slang ${chrono_compute_slang_version} has no prebuilt release for ${CMAKE_HOST_SYSTEM_NAME} ${chrono_compute_slang_processor}"
    )
endif()
list(GET ${chrono_compute_slang_release} 0 chrono_compute_slang_platform)
list(GET ${chrono_compute_slang_release} 1 chrono_compute_slang_hash)

FetchContent_Declare(
    slang
    URL
        "https://github.com/shader-slang/slang/releases/download/v${chrono_compute_slang_version}/slang-${chrono_compute_slang_version}-${chrono_compute_slang_platform}.tar.gz"
    URL_HASH SHA256=${chrono_compute_slang_hash}
    SOURCE_SUBDIR none
)
FetchContent_MakeAvailable(slang)
find_package(
    slang
    CONFIG
    REQUIRED
    GLOBAL
    PATHS
        "${slang_SOURCE_DIR}/lib/cmake/slang"
        "${slang_SOURCE_DIR}/cmake"
    NO_DEFAULT_PATH
    NO_CMAKE_FIND_ROOT_PATH
)

install(
    DIRECTORY
        "${slang_SOURCE_DIR}/LICENSES"
        "${slang_SOURCE_DIR}/third-party-notices"
    DESTINATION "${chrono_compute_license_dir}/slang"
)
install(FILES "${slang_SOURCE_DIR}/LICENSE" DESTINATION "${chrono_compute_license_dir}/slang")
