# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_test(
    utest_ATOMICS
    RUNS_ON_CPU
    LIBRARIES chrono_compute
    SOURCES
        utest_ATOMICS_atomics.cpp
)
chrono_compute_add_kernels(
    utest_ATOMICS
    SOURCE utest_ATOMICS_atomics.slang
    NAMESPACE atomics_test
)
