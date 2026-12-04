# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_test(
    chrono_compute_kernel_compiler_tests
    LINK
        chrono_compute_kernel_compiler_core
    SOURCES
        utest_kernel_compiler_compile.cpp
        utest_kernel_compiler_emit.cpp
        utest_kernel_compiler_merge.cpp
        utest_kernel_compiler_request.cpp
)
target_compile_definitions(
    chrono_compute_kernel_compiler_tests
    PRIVATE
        "CHRONO_COMPUTE_TEST_FIXTURES=\"${CMAKE_CURRENT_SOURCE_DIR}/fixtures\""
        "CHRONO_COMPUTE_TEST_INCLUDE=\"${CHRONO_COMPUTE_SOURCE_INCLUDE_DIR}\""
)
chrono_compute_copy_slang_runtime(chrono_compute_kernel_compiler_tests)
