# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    chrono_compute
    PRIVATE
        Volume.cpp
        VolumeAllocation.cpp
        VolumeBuild.cpp
        VolumeBuild.h
        VolumeFile.cpp
        VolumeGrid.cpp
        VolumeGrid.h
        VolumeLayout.cpp
    PUBLIC
        FILE_SET HEADERS
            FILES
                NanoVdb.slang
                Volume.h
                Volume.slang
                VolumeData.h
                VolumeGradients.slang
                VolumeMap.slang
                VolumeSampling.slang
                VolumeValues.slang
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/VolumeAccess.slang
    NAMESPACE chrono_compute
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/VolumeBuild.slang
    NAMESPACE chrono_compute
)
target_sources(
    chrono_compute
    PUBLIC
        FILE_SET HEADERS
            BASE_DIRS
                "${chrono_compute_pnanovdb_include_dir}"
            FILES
                "${chrono_compute_pnanovdb_include_dir}/nanovdb/PNanoVDB.h"
)
target_include_directories(
    chrono_compute
    SYSTEM
    PUBLIC
        "$<BUILD_INTERFACE:${chrono_compute_pnanovdb_include_dir}>"
)
target_compile_definitions(chrono_compute PUBLIC PNANOVDB_C)
target_link_libraries(chrono_compute PRIVATE chrono_compute_miniz)
