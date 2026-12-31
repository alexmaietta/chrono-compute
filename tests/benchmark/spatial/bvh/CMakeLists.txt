# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_benchmark(
    btest_BVH
    LIBRARIES chrono_compute
    SOURCES
        btest_BVH_bvh.cpp
        btest_BVH_growth.cpp
)
chrono_compute_add_kernels(
    btest_BVH
    SOURCE btest_BVH_bvh.slang
    NAMESPACE bvh_benchmark
)
