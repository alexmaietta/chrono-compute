# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_test(
    chrono_compute_device_tests
    LINK
        chrono_compute::device
    SOURCES
        utest_device_adapter.cpp
        utest_device_atomics.cpp
        utest_device_buffer.cpp
        utest_device_device.cpp
        utest_device_failure.cpp
        utest_device_graph.cpp
        utest_device_kernels.cpp
        utest_device_launch.cpp
        utest_device_lifetime.cpp
        utest_device_queue.cpp
        utest_device_runtime.cpp
        utest_device_texture.cpp
        utest_device_unimplemented.cpp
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
chrono_compute_target_kernels(
    chrono_compute_device_tests
    NAMESPACE test::kernels
    SOURCES
        kernels/atomic.slang
        kernels/wave.slang
    TARGETS
        cpu
        spirv
        cuda
        hip
        metal
)

add_subdirectory(kernel_compiler)
