// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>

#include <vulkan/vulkan.h>

#include "chrono_compute/runtime/backends/IDevice.h"

namespace chrono_compute::vulkan {

struct DeviceHooks {
    std::function<VkInstance(const VkInstanceCreateInfo&)> create_instance;
    std::function<VkPhysicalDevice(VkInstance)> choose_physical_device;
    std::function<VkDevice(VkPhysicalDevice, const VkDeviceCreateInfo&)> create_device;
};

struct DeviceHandles {
    VkInstance instance;
    VkPhysicalDevice physical_device;
    VkDevice device;
};

struct QueueHandle {
    VkQueue queue;
    uint32_t family;
    uint32_t index;
};

std::unique_ptr<IDevice> CreateBackendDevice(const DeviceHooks& hooks);
DeviceHandles GetDeviceHandles(IDevice& device);
QueueHandle GetQueueHandle(IQueue& queue);
std::unique_lock<std::mutex> LockQueue(IQueue& queue);
std::unique_ptr<ITexture> WrapTexture(
    IDevice& device,
    VkImage image,
    const TextureDesc& desc,
    VkImageLayout layout
);
VkImage GetTextureHandle(const ITexture& texture);

}  // namespace chrono_compute::vulkan
