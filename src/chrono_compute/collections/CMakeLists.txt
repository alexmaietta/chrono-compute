# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    chrono_compute
    PRIVATE
        FreeList.cpp
        HashMap.cpp
    PUBLIC
        FILE_SET HEADERS
            FILES
                FreeList.h
                FreeList.slang
                FreeListData.h
                HashMap.h
                HashMap.slang
                HashMapData.h
                HashMapSlots.slang
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/FreeListBatches.slang
    NAMESPACE chrono_compute
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/HashMapBatches.slang
    NAMESPACE chrono_compute
)
