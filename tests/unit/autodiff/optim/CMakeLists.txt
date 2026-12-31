# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_test(
    utest_OPTIM
    RUNS_ON_CPU
    LIBRARIES
        chrono_compute
        GTest::gmock
    SOURCES
        utest_OPTIM_optimizers.cpp
)
