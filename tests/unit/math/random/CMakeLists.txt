# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_test(
    utest_RANDOM
    RUNS_ON_CPU
    LIBRARIES chrono_compute
    SOURCES
        utest_RANDOM_gradients.cpp
        utest_RANDOM_random.cpp
)
chrono_compute_add_kernels(
    utest_RANDOM
    SOURCE utest_RANDOM_random.slang
    NAMESPACE random_test
)
