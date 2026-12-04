# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    _chrono_compute
    PRIVATE
        buffers.cpp
        dlpack.cpp
        dtype.cpp
        operations.cpp
        protocols.cpp
        tensor.cpp
)
target_link_libraries(_chrono_compute PRIVATE chrono_compute::tensor)
