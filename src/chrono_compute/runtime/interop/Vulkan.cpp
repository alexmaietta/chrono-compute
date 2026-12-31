// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/interop/Vulkan.h"

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute::vulkan {

namespace {

const Device& RequireVulkanDevice(const Device& device)
{
    if (device.GetBackendKind() != BackendKind::Vulkan)
        throw UnsupportedError("This needs a Vulkan device, not '{}'", device.GetAlias());
    return device;
}

}  // namespace

QueueLock::QueueLock(const Stream& stream)
{
    RequireVulkanDevice(stream.GetDevice());
    m_lock = LockQueue(stream.GetBackend());
}

Device CreateDevice(const std::string& alias, const DeviceHooks& hooks)
{
    return RegisterDevice(alias, CreateBackendDevice(hooks));
}

DeviceHandles GetDeviceHandles(const Device& device)
{
    return GetDeviceHandles(RequireVulkanDevice(device).GetBackend());
}

QueueHandle GetQueueHandle(const Stream& stream)
{
    RequireVulkanDevice(stream.GetDevice());
    return GetQueueHandle(stream.GetBackend());
}

Texture WrapTexture(
    const Device& device,
    VkImage image,
    const TextureDesc& desc,
    VkImageLayout layout
)
{
    return Texture(
        device, WrapTexture(RequireVulkanDevice(device).GetBackend(), image, desc, layout)
    );
}

VkImage GetTextureHandle(const Texture& texture)
{
    RequireVulkanDevice(texture.GetDevice());
    return GetTextureHandle(texture.GetBackend());
}

}  // namespace chrono_compute::vulkan
