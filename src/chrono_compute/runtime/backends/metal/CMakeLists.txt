# SPDX-License-Identifier: BSD-3-Clause
if(APPLE OR CHRONO_COMPUTE_METAL_KERNELS)
    chrono_compute_add_kernels(
        chrono_compute
        SOURCE kernels/ConditionalDispatch.slang
        NAMESPACE chrono_compute::metal
    )
    chrono_compute_add_kernels(
        chrono_compute
        SOURCE kernels/InstanceDescriptors.slang
        NAMESPACE chrono_compute::metal
    )
    chrono_compute_add_kernels(
        chrono_compute
        SOURCE kernels/SwapchainFrame.slang
        NAMESPACE chrono_compute::metal
    )
endif()
if(NOT APPLE)
    target_sources(
        chrono_compute
        PRIVATE
            MetalBackend.h
            MetalUnavailable.cpp
    )
    return()
endif()

include(third_party/metal_cpp)
target_sources(
    chrono_compute
    PRIVATE
        MetalAccelerationStructure.cpp
        MetalAccelerationStructure.h
        MetalBackend.cpp
        MetalBackend.h
        MetalBuffer.cpp
        MetalBuffer.h
        MetalCommandList.cpp
        MetalCommandList.h
        MetalContext.cpp
        MetalContext.h
        MetalDevice.cpp
        MetalDevice.h
        MetalFence.cpp
        MetalFence.h
        MetalGraphicsPipeline.cpp
        MetalGraphicsPipeline.h
        MetalKernel.cpp
        MetalKernel.h
        MetalQueue.cpp
        MetalQueue.h
        MetalRayTracing.cpp
        MetalRayTracing.h
        MetalShader.cpp
        MetalShader.h
        MetalStepEncoder.cpp
        MetalStepEncoder.h
        MetalSteps.h
        MetalSwapchain.cpp
        MetalSwapchain.h
        MetalTexture.cpp
        MetalTexture.h
        MetalTextureHandles.cpp
        MetalTextureHandles.h
        MetalTimestamp.cpp
        MetalTimestamp.h
        kernels/InstanceDescriptors.h
)
target_link_libraries(chrono_compute PRIVATE chrono_compute_metal_cpp)
