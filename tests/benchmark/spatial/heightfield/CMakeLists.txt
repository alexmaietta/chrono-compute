# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_benchmark(
    btest_HEIGHTFIELD
    LIBRARIES chrono_compute
    SOURCES
        btest_HEIGHTFIELD_heightfield.cpp
)
chrono_compute_add_kernels(
    btest_HEIGHTFIELD
    SOURCE btest_HEIGHTFIELD_heightfield.slang
    NAMESPACE heightfield_benchmark
)
