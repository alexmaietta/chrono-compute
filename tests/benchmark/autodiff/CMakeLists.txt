# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_benchmark(
    btest_AUTODIFF
    LIBRARIES chrono_compute
    SOURCES
        btest_AUTODIFF_checkpoint.cpp
        btest_AUTODIFF_queries.cpp
        btest_AUTODIFF_tape.cpp
)
