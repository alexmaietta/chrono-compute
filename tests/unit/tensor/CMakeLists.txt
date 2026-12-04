# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_test(
    chrono_compute_tensor_tests
    LINK
        chrono_compute::tensor
    SOURCES
        utest_tensor_dlpack.cpp
        utest_tensor_dtype.cpp
        utest_tensor_operations.cpp
        utest_tensor_tensor.cpp
        utest_tensor_views.cpp
)
chrono_compute_target_kernels(
    chrono_compute_tensor_tests
    NAMESPACE test::kernels
    SOURCES
        kernels/views.slang
)
