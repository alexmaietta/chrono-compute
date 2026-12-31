# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    chrono_compute
    PRIVATE
        Colors.cpp
        Outline.cpp
        Pixels.cpp
        Pixels.h
    PUBLIC
        FILE_SET HEADERS
            FILES
                Colormap.h
                Colors.h
                Colors.slang
                Outline.h
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/ConvertPixels.slang
    NAMESPACE chrono_compute::image
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/Outline.slang
    NAMESPACE chrono_compute::image
)
