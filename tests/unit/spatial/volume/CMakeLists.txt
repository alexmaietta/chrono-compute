# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_test(
    utest_VOLUME
    RUNS_ON_CPU
    LIBRARIES
        chrono_compute
    SOURCES
        utest_VOLUME_allocation.cpp
        utest_VOLUME_file.cpp
        utest_VOLUME_gradients.cpp
        utest_VOLUME_volume.cpp
)
chrono_compute_add_kernels(
    utest_VOLUME
    SOURCE utest_VOLUME_volume.slang
    NAMESPACE volume_test
)
