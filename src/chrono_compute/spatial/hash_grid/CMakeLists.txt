# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    chrono_compute
    PRIVATE
        HashGrid.cpp
    PUBLIC
        FILE_SET HEADERS
            FILES
                HashGrid.h
                HashGrid.slang
                HashGridData.h
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/HashGridBuild.slang
    NAMESPACE chrono_compute
)
