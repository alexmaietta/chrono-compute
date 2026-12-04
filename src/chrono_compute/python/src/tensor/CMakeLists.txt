# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    _chrono_compute
    PRIVATE
        copy.cpp
        creation.cpp
        dtype.cpp
        tensor.cpp
)
target_link_libraries(_chrono_compute PRIVATE chrono_compute::tensor)
