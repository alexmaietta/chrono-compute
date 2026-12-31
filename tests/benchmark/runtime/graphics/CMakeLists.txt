# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_benchmark(
    btest_GRAPHICS
    LIBRARIES chrono_compute
    SOURCES
        btest_GRAPHICS_bottom_level_acceleration_structure.cpp
        btest_GRAPHICS_instance_acceleration_structure.cpp
)
chrono_compute_add_kernels(
    btest_GRAPHICS
    SOURCE btest_GRAPHICS_graphics.slang
    NAMESPACE graphics_benchmark
)
