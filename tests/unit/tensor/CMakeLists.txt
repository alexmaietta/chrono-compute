# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_test(
    chrono_compute_tensor_tests
    LINK
        chrono_compute::tensor
    SOURCES
        utest_tensor_copy.cpp
        utest_tensor_creation.cpp
        utest_tensor_dtype.cpp
        utest_tensor_tensor.cpp
)
