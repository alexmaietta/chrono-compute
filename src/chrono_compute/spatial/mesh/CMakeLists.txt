# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    chrono_compute
    PRIVATE
        Mesh.cpp
        MeshRefit.cpp
        MeshState.cpp
        MeshState.h
    PUBLIC
        FILE_SET HEADERS
            FILES
                Mesh.h
                Mesh.slang
                MeshData.h
                MeshFace.slang
                MeshPoint.slang
                MeshRay.slang
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/MeshBuild.slang
    NAMESPACE chrono_compute
)
