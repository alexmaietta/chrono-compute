# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_test(
    utest_GRAPHICS
    LIBRARIES chrono_compute
    SOURCES
        utest_GRAPHICS_bottom_level_acceleration_structure.cpp
        utest_GRAPHICS_instance_acceleration_structure.cpp
        utest_GRAPHICS_render_pass.cpp
)
chrono_compute_add_kernels(
    utest_GRAPHICS
    SOURCE utest_GRAPHICS_graphics.slang
    NAMESPACE graphics_test
)
chrono_compute_add_kernels(
    utest_GRAPHICS
    SOURCE utest_GRAPHICS_render_pass.slang
    NAMESPACE render_pass_test
)
