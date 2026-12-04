# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_library(
    tensor
    SOURCES
        dtype.cpp
        geometry.cpp
        geometry.h
        operations.cpp
        tensor.cpp
    PUBLIC_HEADERS
        dtype.h
        kernels/elements.h
        kernels/view.h
        operations.h
        tensor.h
    PUBLIC_DEPENDS
        device
        fmt
        util
)
chrono_compute_target_kernels(
    chrono_compute_tensor
    NAMESPACE chrono_compute::tensor::kernels
    SOURCES
        kernels/strided.slang
)
