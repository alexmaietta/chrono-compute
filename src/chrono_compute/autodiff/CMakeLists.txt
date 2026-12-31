# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    chrono_compute
    PRIVATE
        Checkpoint.cpp
        Derivatives.cpp
        Derivatives.h
        GradCheck.cpp
        Jacobian.cpp
    PUBLIC
        FILE_SET HEADERS
            FILES
                Checkpoint.h
                GradCheck.h
                Jacobian.h
)

add_subdirectory(optim)
