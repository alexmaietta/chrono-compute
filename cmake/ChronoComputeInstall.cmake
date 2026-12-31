# SPDX-License-Identifier: BSD-3-Clause
set(chrono_compute_package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/chrono_compute")
set(chrono_compute_nanobind_dir "${CMAKE_INSTALL_DATADIR}/chrono_compute/nanobind")

install(
    TARGETS
        chrono_compute
        chrono_compute_kernel_compiler
        chrono_compute_vulkan_headers
    EXPORT chrono_compute_targets
    RUNTIME
        DESTINATION "${CMAKE_INSTALL_BINDIR}"
    LIBRARY
        DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    ARCHIVE
        DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    FILE_SET HEADERS
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)
install(
    IMPORTED_RUNTIME_ARTIFACTS
        slang::slang
    RUNTIME
        DESTINATION "${CMAKE_INSTALL_BINDIR}"
    LIBRARY
        DESTINATION "${CMAKE_INSTALL_LIBDIR}"
)
install(
    DIRECTORY
        "${vulkan_headers_SOURCE_DIR}/include/"
    DESTINATION "${chrono_compute_vulkan_include_dir}"
    FILES_MATCHING
    PATTERN "*.h"
)
install(
    EXPORT chrono_compute_targets
    NAMESPACE chrono_compute::
    DESTINATION "${chrono_compute_package_dir}"
)

configure_package_config_file(
    cmake/chrono_compute-config.cmake.in
    "${PROJECT_BINARY_DIR}/chrono_compute-config.cmake"
    INSTALL_DESTINATION "${chrono_compute_package_dir}"
    PATH_VARS
        chrono_compute_nanobind_dir
)
write_basic_package_version_file(
    "${PROJECT_BINARY_DIR}/chrono_compute-config-version.cmake"
    COMPATIBILITY ExactVersion
)
install(
    FILES
        "${PROJECT_BINARY_DIR}/chrono_compute-config.cmake"
        "${PROJECT_BINARY_DIR}/chrono_compute-config-version.cmake"
        cmake/chrono_compute_embed.cmake
        cmake/chrono_compute_kernels.cmake
    DESTINATION "${chrono_compute_package_dir}"
)

file(
    RELATIVE_PATH
    pkgconfig_to_prefix
    "/prefix/${CMAKE_INSTALL_LIBDIR}/pkgconfig"
    "/prefix"
)
configure_file(cmake/chrono_compute.pc.in "${PROJECT_BINARY_DIR}/chrono_compute.pc" @ONLY)
install(
    FILES
        "${PROJECT_BINARY_DIR}/chrono_compute.pc"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig"
)
