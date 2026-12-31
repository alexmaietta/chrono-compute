# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_benchmark(
    btest_MESH
    LIBRARIES chrono_compute
    SOURCES
        btest_MESH_mesh.cpp
)
chrono_compute_add_kernels(
    btest_MESH
    SOURCE btest_MESH_mesh.slang
    NAMESPACE mesh_benchmark
)
