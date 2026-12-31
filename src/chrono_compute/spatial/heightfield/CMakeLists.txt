# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    chrono_compute
    PRIVATE
        Heightfield.cpp
    PUBLIC
        FILE_SET HEADERS
            FILES
                Heightfield.h
                Heightfield.slang
                HeightfieldCursor.slang
                HeightfieldData.h
                HeightfieldGrid.slang
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/HeightfieldRefit.slang
    NAMESPACE chrono_compute
)
