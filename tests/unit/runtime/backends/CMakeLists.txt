# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_test(
    utest_BACKENDS
    RUNS_ON_CPU
    LIBRARIES
        chrono_compute
        chrono_compute_volk
    SOURCES
        utest_BACKENDS_command_list.cpp
        utest_BACKENDS_cpu_compiler.cpp
        utest_BACKENDS_cpu_device.cpp
        utest_BACKENDS_cpu_pool.cpp
        utest_BACKENDS_driver_compiler.cpp
        utest_BACKENDS_driver_interop.cpp
        utest_BACKENDS_driver_order.cpp
        utest_BACKENDS_kernel.cpp
        utest_BACKENDS_ray_tracing.cpp
        utest_BACKENDS_render_pass.cpp
        utest_BACKENDS_sampled_texture.cpp
        utest_BACKENDS_storage_texture.cpp
        utest_BACKENDS_vulkan_descriptors.cpp
        utest_BACKENDS_vulkan_instance.cpp
        utest_BACKENDS_vulkan_requirements.cpp
)
chrono_compute_add_kernels(
    utest_BACKENDS
    SOURCE utest_BACKENDS_render_pass.slang
    NAMESPACE render_pass_test
)
