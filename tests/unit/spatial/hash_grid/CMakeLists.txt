# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_test(
    utest_HASH_GRID
    RUNS_ON_CPU
    LIBRARIES chrono_compute
    SOURCES
        utest_HASH_GRID_hash_grid.cpp
)
chrono_compute_add_kernels(
    utest_HASH_GRID
    SOURCE utest_HASH_GRID_hash_grid.slang
    NAMESPACE hash_grid_test
)
