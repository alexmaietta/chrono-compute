// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/vulkan/VulkanInterop.h"

#include <optional>
#include <utility>

#include "chrono_compute/runtime/backends/vulkan/VulkanDevice.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanQueue.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanRequirements.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanTexture.h"

namespace chrono_compute::vulkan {

std::unique_ptr<IDevice> CreateBackendDevice(const DeviceHooks& hooks)
{
    auto instance = std::make_shared<const VulkanInstance>(hooks.create_instance);
    const VkPhysicalDevice physical_device = hooks.choose_physical_device(instance->GetHandle());
    if (physical_device == VK_NULL_HANDLE)
        throw ArgumentError("Choosing the Vulkan device gave no device");

    const std::optional<VulkanQueueFamilies> queue_families = ChooseQueueFamilies(physical_device);
    if (!queue_families || !MeetsRequirements(physical_device))
        throw UnsupportedError(
            "{} lacks the Vulkan 1.3 compute, atomic and conditional dispatch features needed",
            ReadProperties(physical_device).deviceName
        );

    auto context = std::make_shared<const VulkanContext>(
        std::move(instance),
        VulkanDeviceSetup{physical_device, *queue_families, hooks.create_device}
    );
    return std::make_unique<VulkanDevice>(std::move(context), DescribeDevice(physical_device));
}

DeviceHandles GetDeviceHandles(IDevice& device)
{
    const VulkanContext& context = static_cast<VulkanDevice&>(device).GetContext();
    return {context.GetInstance().GetHandle(), context.GetPhysicalDevice(), context.GetDevice()};
}

QueueHandle GetQueueHandle(IQueue& queue)
{
    const VulkanSharedQueue& shared = static_cast<VulkanQueue&>(queue).GetSharedQueue();
    return {shared.handle, shared.family, shared.index};
}

std::unique_lock<std::mutex> LockQueue(IQueue& queue)
{
    return std::unique_lock<std::mutex>(
        static_cast<VulkanQueue&>(queue).GetSharedQueue().submit_mutex
    );
}

std::unique_ptr<ITexture> WrapTexture(
    IDevice& device,
    VkImage image,
    const TextureDesc& desc,
    VkImageLayout layout
)
{
    if (image == VK_NULL_HANDLE)
        throw ArgumentError("Wrapping a texture needs a Vulkan image handle");
    return std::make_unique<VulkanTexture>(
        static_cast<VulkanDevice&>(device).GetSharedContext(), image, desc, layout
    );
}

VkImage GetTextureHandle(const ITexture& texture)
{
    return static_cast<const VulkanTexture&>(texture).GetHandle();
}

}  // namespace chrono_compute::vulkan
