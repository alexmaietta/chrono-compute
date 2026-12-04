# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_library(
    device
    PUBLIC_HEADERS
        kernels/shared.h
        programs/entry_point.h
    PUBLIC_DEPENDS
        util
)

add_subdirectory(kernel_compiler)
