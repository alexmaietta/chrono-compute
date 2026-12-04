# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_library(
    nanobind
    PUBLIC_HEADERS
        axes.h
        casters.h
        dlpack.h
    PUBLIC_DEPENDS
        util
        device
        tensor
)
