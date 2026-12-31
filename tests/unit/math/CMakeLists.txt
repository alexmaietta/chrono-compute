# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_test(
    utest_MATH
    RUNS_ON_CPU
    LIBRARIES chrono_compute
    SOURCES
        utest_MATH_double_float.cpp
        utest_MATH_gradients.cpp
        utest_MATH_jet.cpp
        utest_MATH_math.cpp
)
chrono_compute_add_kernels(
    utest_MATH
    SOURCE utest_MATH_math.slang
    NAMESPACE math_test
)
