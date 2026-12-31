# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_test(
    utest_GEOMETRY
    RUNS_ON_CPU
    LIBRARIES chrono_compute
    SOURCES
        utest_GEOMETRY_closest.cpp
        utest_GEOMETRY_intersect.cpp
)
chrono_compute_add_kernels(
    utest_GEOMETRY
    SOURCE utest_GEOMETRY_closest.slang
    NAMESPACE geometry_test
)
chrono_compute_add_kernels(
    utest_GEOMETRY
    SOURCE utest_GEOMETRY_intersect.slang
    NAMESPACE geometry_test
)
