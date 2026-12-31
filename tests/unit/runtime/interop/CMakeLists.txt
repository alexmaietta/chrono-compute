# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_test(
    utest_INTEROP
    RUNS_ON_CPU
    LIBRARIES
        chrono_compute
        chrono_compute_volk
    SOURCES
        utest_INTEROP_cpu.cpp
        utest_INTEROP_cuda.cpp
        utest_INTEROP_vulkan.cpp
)
