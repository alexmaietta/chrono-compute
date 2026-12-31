# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_benchmark(
    btest_TEXTURE
    LIBRARIES chrono_compute
    SOURCES
        btest_TEXTURE_texture.cpp
)
chrono_compute_add_kernels(
    btest_TEXTURE
    SOURCE btest_TEXTURE_texture.slang
    NAMESPACE texture_benchmark
)
