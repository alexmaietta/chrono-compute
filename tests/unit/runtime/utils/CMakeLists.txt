# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_test(
    utest_UTILS
    RUNS_ON_CPU
    LIBRARIES chrono_compute
    SOURCES
        utest_UTILS_cast.cpp
        utest_UTILS_cpu.cpp
        utest_UTILS_extrema.cpp
        utest_UTILS_node_coloring.cpp
        utest_UTILS_reduce.cpp
        utest_UTILS_reduce_by_key.cpp
        utest_UTILS_run_length.cpp
        utest_UTILS_scan.cpp
        utest_UTILS_scatter.cpp
        utest_UTILS_search.cpp
        utest_UTILS_select.cpp
        utest_UTILS_sort.cpp
)
chrono_compute_add_kernels(
    utest_UTILS
    SOURCE utest_UTILS_search.slang
    NAMESPACE utils_test
)
