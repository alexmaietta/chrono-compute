# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_test(
    utest_TEXTURE
    RUNS_ON_CPU
    LIBRARIES
        chrono_compute
        GTest::gmock
    SOURCES
        utest_TEXTURE_gradients.cpp
        utest_TEXTURE_mips.cpp
        utest_TEXTURE_sampling.cpp
        utest_TEXTURE_texel_gradients.cpp
        utest_TEXTURE_texture.cpp
        utest_TEXTURE_views.cpp
)
chrono_compute_add_kernels(
    utest_TEXTURE
    SOURCE utest_TEXTURE_sampling.slang
    NAMESPACE texture_test
)
chrono_compute_add_kernels(
    utest_TEXTURE
    SOURCE utest_TEXTURE_views.slang
    NAMESPACE texture_view_test
)
chrono_compute_add_kernels(
    utest_TEXTURE
    SOURCE utest_TEXTURE_gradients.slang
    NAMESPACE texture_gradient_test
)
