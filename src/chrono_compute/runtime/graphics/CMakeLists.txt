# SPDX-License-Identifier: BSD-3-Clause
target_sources(
    chrono_compute
    PRIVATE
        BottomLevelAccelerationStructure.cpp
        BuildDescriptions.cpp
        GraphicsPipeline.cpp
        InstanceAccelerationStructure.cpp
        RenderPass.cpp
    PUBLIC
        FILE_SET HEADERS
            FILES
                AccelerationStructures.slang
                BottomLevelAccelerationStructure.h
                GraphicsPipeline.h
                InstanceAccelerationStructure.h
                RenderPass.h
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/Boxes.slang
    NAMESPACE chrono_compute::graphics
)
chrono_compute_add_kernels(
    chrono_compute
    SOURCE kernels/InstanceRecords.slang
    NAMESPACE chrono_compute::graphics
)
