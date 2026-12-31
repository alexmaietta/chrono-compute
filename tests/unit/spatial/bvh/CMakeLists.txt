# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_test(
    utest_BVH
    RUNS_ON_CPU
    LIBRARIES chrono_compute
    SOURCES
        utest_BVH_bvh.cpp
        utest_BVH_groups.cpp
        utest_BVH_growth.cpp
)
chrono_compute_add_kernels(
    utest_BVH
    SOURCE utest_BVH_bvh.slang
    NAMESPACE bvh_test
)
