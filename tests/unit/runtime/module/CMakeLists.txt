# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_test(
    utest_MODULE
    RUNS_ON_CPU
    LIBRARIES
        chrono_compute
        GTest::gmock
    SOURCES
        utest_MODULE_backward.cpp
        utest_MODULE_variant_kernel.cpp
        utest_MODULE_determinism.cpp
        utest_MODULE_overwrites.cpp
        utest_MODULE_tape.cpp
        utest_MODULE_kernel_cache.cpp
        utest_MODULE_launch.cpp
        utest_MODULE_map.cpp
        utest_MODULE_module.cpp
        utest_MODULE_specialize.cpp
        utest_MODULE_struct_arguments.cpp
)
chrono_compute_add_kernels(
    utest_MODULE
    SOURCE utest_MODULE_variant_kernel.slang
    NAMESPACE module_test
)
chrono_compute_add_kernels(
    utest_MODULE
    SOURCE utest_MODULE_specialize.slang
    NAMESPACE module_test
)
chrono_compute_add_kernels(
    utest_MODULE
    SOURCE utest_MODULE_struct_arguments.slang
    NAMESPACE module_test
)
