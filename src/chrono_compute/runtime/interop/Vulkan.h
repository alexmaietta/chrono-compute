// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <mutex>
#include <string>

#include "chrono_compute/runtime/backends/vulkan/VulkanInterop.h"
#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/texture/Texture.h"

namespace chrono_compute::vulkan {

class QueueLock {
  public:
    explicit QueueLock(const Stream& stream);

  private:
    std::unique_lock<std::mutex> m_lock;
};

Device CreateDevice(const std::string& alias, const DeviceHooks& hooks);
DeviceHandles GetDeviceHandles(const Device& device);
QueueHandle GetQueueHandle(const Stream& stream);
Texture WrapTexture(
    const Device& device,
    VkImage image,
    const TextureDesc& desc,
    VkImageLayout layout
);
VkImage GetTextureHandle(const Texture& texture);

}  // namespace chrono_compute::vulkan
