# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_test(
    utest_NOISE
    RUNS_ON_CPU
    LIBRARIES chrono_compute
    SOURCES
        utest_NOISE_gradients.cpp
        utest_NOISE_noise.cpp
)
chrono_compute_add_kernels(
    utest_NOISE
    SOURCE utest_NOISE_noise.slang
    NAMESPACE noise_test
)
