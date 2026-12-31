# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_benchmark(
    btest_UTILS
    LIBRARIES chrono_compute
    SOURCES
        btest_UTILS_reduce.cpp
        btest_UTILS_scan.cpp
        btest_UTILS_sort.cpp
)
