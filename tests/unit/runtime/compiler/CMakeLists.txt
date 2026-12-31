# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_test(
    utest_COMPILER
    LIBRARIES chrono_compute chrono_compute_compiler
    SOURCES
        utest_COMPILER_slang_compiler.cpp
)
target_compile_definitions(
    utest_COMPILER
    PRIVATE
        CHRONO_COMPUTE_SOURCE_DIR="${PROJECT_SOURCE_DIR}/src"
)
