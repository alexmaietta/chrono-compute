# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    chrono_compute
    PRIVATE
        Bvh.cpp
        BvhGroups.cpp
        BvhState.h
        BvhTopology.cpp
        BvhTopology.h
    PUBLIC
        FILE_SET HEADERS
            FILES
                Bvh.h
                Bvh.slang
                BvhData.h
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/BvhBuild.slang
    NAMESPACE chrono_compute
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/BvhGrowth.slang
    NAMESPACE chrono_compute
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/BvhGroups.slang
    NAMESPACE chrono_compute
)
