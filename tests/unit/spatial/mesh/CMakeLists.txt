# SPDX-License-Identifier: BSD-3-Clause
chrono_compute_add_test(
    utest_MESH
    RUNS_ON_CPU
    LIBRARIES chrono_compute
    SOURCES
        utest_MESH_gradients.cpp
        utest_MESH_growth.cpp
        utest_MESH_mesh.cpp
        utest_MESH_rebuild.cpp
        utest_MESH_refit_meshes.cpp
)
chrono_compute_add_kernels(
    utest_MESH
    SOURCE utest_MESH_mesh.slang
    NAMESPACE mesh_test
)
