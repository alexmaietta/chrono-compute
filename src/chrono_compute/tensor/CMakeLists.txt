# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_library(
    tensor
    SOURCES
        creation.cpp
        dtype.cpp
        geometry.cpp
        geometry.h
        tensor.cpp
    PUBLIC_HEADERS
        axes.h
        creation.h
        dtype.h
        element.h
        format.h
        layout.h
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
        kernels/strided_copy.slang
)
