# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_test(
    utest_COLLECTIONS
    RUNS_ON_CPU
    LIBRARIES chrono_compute
    SOURCES
        utest_COLLECTIONS_free_list.cpp
        utest_COLLECTIONS_hash_map.cpp
        utest_COLLECTIONS_split_keys.cpp
)
chrono_compute_add_kernels(
    utest_COLLECTIONS
    SOURCE utest_COLLECTIONS_collections.slang
    NAMESPACE collections_test
)
