# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_test(
    utest_AUTODIFF
    RUNS_ON_CPU
    LIBRARIES chrono_compute
    SOURCES
        utest_AUTODIFF_checkpoint.cpp
        utest_AUTODIFF_grad_check.cpp
        utest_AUTODIFF_jacobian.cpp
        utest_AUTODIFF_retained_grad.cpp
)
