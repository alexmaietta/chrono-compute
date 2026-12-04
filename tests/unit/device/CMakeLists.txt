# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_test(
    chrono_compute_device_tests
    LINK
        chrono_compute::device
        chrono_compute::json
    SOURCES
        utest_device_adapter.cpp
        utest_device_buffer.cpp
        utest_device_device.cpp
        utest_device_kernels.cpp
        utest_device_launch.cpp
        utest_device_queue.cpp
        utest_device_runtime.cpp
)
chrono_compute_target_kernels(
    chrono_compute_device_tests
    NAMESPACE test::kernels
    SOURCES
        kernels/scale.slang
    DETERMINISM
        None
        CrossBackend
)
chrono_compute_target_kernels(
    chrono_compute_device_tests
    NAMESPACE test::kernels
    SOURCES
        kernels/arithmetic.slang
        kernels/group.slang
    TARGETS
        cpu
        spirv
        cuda
)

add_test(
    NAME chrono_compute_kernel_compiler_undeclared_params
    COMMAND
        chrono_compute::kernel_compiler "${CMAKE_CURRENT_SOURCE_DIR}/undeclared/undeclared.slang"
        --namespace test --header "${CMAKE_CURRENT_BINARY_DIR}/undeclared/undeclared.h" --output
        "${CMAKE_CURRENT_BINARY_DIR}/undeclared/undeclared.cpp" --depfile
        "${CMAKE_CURRENT_BINARY_DIR}/undeclared/undeclared.d" --targets spirv --include-directories
        "${CHRONO_COMPUTE_SOURCE_INCLUDE_DIR}"
)
set_tests_properties(
    chrono_compute_kernel_compiler_undeclared_params
    PROPERTIES
        PASS_REGULAR_EXPRESSION
            "Undeclared takes ::test::UndeclaredParams, so the kernel needs .*undeclared\\.h declaring it for C\\+\\+"
)

add_test(
    NAME chrono_compute_kernel_compiler_cpu_needs_host_code
    COMMAND
        chrono_compute::kernel_compiler "${CMAKE_CURRENT_SOURCE_DIR}/kernels/scale.slang"
        --namespace test --header "${CMAKE_CURRENT_BINARY_DIR}/host_code/scale.h" --output
        "${CMAKE_CURRENT_BINARY_DIR}/host_code/scale.cpp" --depfile
        "${CMAKE_CURRENT_BINARY_DIR}/host_code/scale.d" --targets cpu
)
set_tests_properties(
    chrono_compute_kernel_compiler_cpu_needs_host_code
    PROPERTIES
        PASS_REGULAR_EXPRESSION
            "--host-code is required"
)
