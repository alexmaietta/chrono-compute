# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    chrono_compute
    PRIVATE
        Adam.cpp
        Parameters.cpp
        Parameters.h
        SGD.cpp
    PUBLIC
        FILE_SET HEADERS
            FILES
                Adam.h
                SGD.h
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/Optimizers.slang
    NAMESPACE chrono_compute::optim
)
