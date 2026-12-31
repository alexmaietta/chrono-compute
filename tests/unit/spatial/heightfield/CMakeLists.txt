# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_test(
    utest_HEIGHTFIELD
    RUNS_ON_CPU
    LIBRARIES chrono_compute
    SOURCES
        utest_HEIGHTFIELD_gradients.cpp
        utest_HEIGHTFIELD_heightfield.cpp
)
chrono_compute_add_kernels(
    utest_HEIGHTFIELD
    SOURCE utest_HEIGHTFIELD_heightfield.slang
    NAMESPACE heightfield_test
)
