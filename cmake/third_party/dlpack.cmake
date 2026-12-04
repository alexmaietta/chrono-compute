# SPDX-License-Identifier: BSD-3-Clause
FetchContent_Declare(
    dlpack
    URL
        https://github.com/dmlc/dlpack/archive/refs/tags/v1.3.tar.gz
    URL_HASH SHA256=f3d567f885f6c142183afc91a58873b31d0e0b36faa2e45c232b98c74596404f
    SOURCE_SUBDIR none
)
FetchContent_MakeAvailable(dlpack)

set(CHRONO_COMPUTE_DLPACK_INCLUDEDIR "${CMAKE_INSTALL_INCLUDEDIR}/chrono_compute/third_party")

add_library(chrono_compute_dlpack INTERFACE)
target_include_directories(
    chrono_compute_dlpack
    SYSTEM
    INTERFACE
        "$<BUILD_INTERFACE:${dlpack_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CHRONO_COMPUTE_DLPACK_INCLUDEDIR}>"
)
set_target_properties(
    chrono_compute_dlpack
    PROPERTIES
        EXPORT_NAME
            dlpack
)
add_library(chrono_compute::dlpack ALIAS chrono_compute_dlpack)

if(CHRONO_COMPUTE_INSTALL)
    install(TARGETS chrono_compute_dlpack EXPORT chrono_compute_targets)
    install(
        DIRECTORY
            "${dlpack_SOURCE_DIR}/include/dlpack"
        DESTINATION "${CHRONO_COMPUTE_DLPACK_INCLUDEDIR}"
    )
endif()
