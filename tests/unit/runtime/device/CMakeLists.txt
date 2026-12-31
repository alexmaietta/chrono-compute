# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_test(
    utest_DEVICE
    RUNS_ON_CPU
    LIBRARIES
        chrono_compute
        GTest::gmock
    SOURCES
        utest_DEVICE_buffer.cpp
        utest_DEVICE_capture.cpp
        utest_DEVICE_cpu.cpp
        utest_DEVICE_device.cpp
        utest_DEVICE_event.cpp
        utest_DEVICE_gpu_zone.cpp
        utest_DEVICE_health.cpp
        utest_DEVICE_kernel_loader.cpp
        utest_DEVICE_launch_size.cpp
        utest_DEVICE_mailbox.cpp
        utest_DEVICE_memory_report.cpp
        utest_DEVICE_operation.cpp
        utest_DEVICE_printf.cpp
        utest_DEVICE_readback.cpp
        utest_DEVICE_stream.cpp
)
chrono_compute_add_kernels(
    utest_DEVICE
    SOURCE utest_DEVICE_cpu.slang
    NAMESPACE cpu_test
)
