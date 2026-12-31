# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_test(
    utest_IMAGE
    RUNS_ON_CPU
    LIBRARIES chrono_compute
    SOURCES
        utest_IMAGE_colors.cpp
        utest_IMAGE_outline.cpp
)
