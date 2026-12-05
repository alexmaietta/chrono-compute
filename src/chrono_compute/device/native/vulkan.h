// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>
#include <functional>

#include "chrono_compute/device/device.h"
#include "chrono_compute/device/execution/extension.h"
#include "chrono_compute/device/interop.h"
#include "chrono_compute/device/memory/texture.h"
#include "chrono_compute/device_export.h"

namespace chrono_compute::device::vulkan {

class CHRONO_COMPUTE_DEVICE_API Adoption final : public device::Adoption {
  public:
    std::function<uint64_t(uint64_t createInfo)> createInstance;
    std::function<uint64_t(uint64_t instance)> pickAdapter;
    std::function<uint64_t(uint64_t physicalDevice, uint64_t createInfo)> createDevice;
    uint64_t getInstanceProcAddr = 0;
};

struct DeviceHandles {
    uint64_t instance = 0;
    uint64_t physicalDevice = 0;
    uint64_t device = 0;
    uint32_t queueFamily = 0;
    uint32_t queueIndex = 0;
};

struct BufferHandle {
    uint64_t buffer = 0;
    uint64_t offset = 0;
};

struct ImageHandle {
    uint64_t image = 0;
    uint32_t format = 0;
    TextureLayout layout = TextureLayout::Undefined;
};

struct Bindings {
    uint64_t pipelineLayout = 0;
    uint64_t bindlessSet = 0;
    uint32_t pushConstantBytes = 0;
};

CHRONO_COMPUTE_DEVICE_API DeviceHandles GetHandles(const Device& device);

CHRONO_COMPUTE_DEVICE_API BufferHandle GetBufferHandle(const BufferRange& range);

CHRONO_COMPUTE_DEVICE_API ImageHandle GetImageHandle(const Texture& texture);

CHRONO_COMPUTE_DEVICE_API Bindings DescribeBindings(const Device& device);

CHRONO_COMPUTE_DEVICE_API void RunExclusive(CommandQueue& queue,
                                            const std::function<void(uint64_t queue)>& work);

CHRONO_COMPUTE_DEVICE_API Ref<Texture>
ImportImage(Device& device, uint64_t image, const TextureDesc& desc, const TextureHandoff& handoff);

CHRONO_COMPUTE_DEVICE_API Operation ReleaseImage(CommandQueue& queue, const Texture& texture,
                                                 const TextureHandoff& handoff);

CHRONO_COMPUTE_DEVICE_API int32_t Present(CommandQueue& queue, uint64_t presentInfo);

CHRONO_COMPUTE_DEVICE_API uint64_t GetCommandBuffer(BackendRecording& recording);

} // namespace chrono_compute::device::vulkan
