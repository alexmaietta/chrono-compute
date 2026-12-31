# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_test(
    utest_TYPES
    LIBRARIES chrono_compute
    SOURCES
        utest_TYPES_array_view.cpp
        utest_TYPES_data_type.cpp
        utest_TYPES_gradients.cpp
        utest_TYPES_matrix.cpp
        utest_TYPES_quaternion.cpp
        utest_TYPES_scalar.cpp
        utest_TYPES_spatial.cpp
        utest_TYPES_transform.cpp
        utest_TYPES_vector.cpp
)
chrono_compute_add_kernels(
    utest_TYPES
    SOURCE utest_TYPES_array_view.slang
    NAMESPACE types_test
)
chrono_compute_add_kernels(
    utest_TYPES
    SOURCE utest_TYPES_matrix.slang
    NAMESPACE types_test
)
chrono_compute_add_kernels(
    utest_TYPES
    SOURCE utest_TYPES_quaternion.slang
    NAMESPACE types_test
)
chrono_compute_add_kernels(
    utest_TYPES
    SOURCE utest_TYPES_transform.slang
    NAMESPACE types_test
)
chrono_compute_add_kernels(
    utest_TYPES
    SOURCE utest_TYPES_scalar.slang
    NAMESPACE types_test
)
chrono_compute_add_kernels(
    utest_TYPES
    SOURCE utest_TYPES_spatial.slang
    NAMESPACE types_test
)
