# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_test(
    utest_ARRAY
    RUNS_ON_CPU
    LIBRARIES chrono_compute
    SOURCES
        utest_ARRAY_any_array.cpp
        utest_ARRAY_appendable.cpp
        utest_ARRAY_array.cpp
        utest_ARRAY_array_views.cpp
        utest_ARRAY_gradients.cpp
        utest_ARRAY_indexed_array.cpp
)
chrono_compute_add_kernels(
    utest_ARRAY
    SOURCE utest_ARRAY_array.slang
    NAMESPACE array_test
)
