// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include "chrono_compute/runtime/backends/IDevice.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanCheck.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanDriverMemory.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanHandle.h"

namespace chrono_compute {

struct VulkanQueueFamilies {
    uint32_t compute;
    uint32_t copy;
    std::optional<uint32_t> graphics;
};

using VulkanDeviceCreator = std::function<VkDevice(VkPhysicalDevice, const VkDeviceCreateInfo&)>;

struct VulkanQueueRequest {
    uint32_t family;
    uint32_t count;
};

bool MeetsRequirements(VkPhysicalDevice device);
bool DropsVisibleInstances(VkDriverId driver, uint32_t version);
bool SupportsRayTracing(VkPhysicalDevice device);
bool SupportsBlockCompression(VkPhysicalDevice device);
bool SupportsGraphics(VkPhysicalDevice device);
bool SupportsPresentation(VkPhysicalDevice device);
bool SupportsSharing(VkPhysicalDevice device);
bool SupportsMemoryReports(VkPhysicalDevice device);
size_t MeasureFreeMemory(VkPhysicalDevice device);
std::optional<PciAddress> ReadPciAddress(VkPhysicalDevice device);
VkPhysicalDeviceProperties ReadProperties(VkPhysicalDevice device);
DeviceInfo DescribeDevice(VkPhysicalDevice device);
std::vector<VkQueueFamilyProperties> ListQueueFamilies(VkPhysicalDevice device);
std::optional<VulkanQueueFamilies> ChooseQueueFamilies(VkPhysicalDevice device);
std::vector<VulkanQueueRequest> ListQueueRequests(
    VkPhysicalDevice device,
    const VulkanQueueFamilies& families
);
int ChooseQueuePriority(uint32_t index, uint32_t count);
VkDevice CreateDeviceHandle(VkPhysicalDevice device, const VkDeviceCreateInfo& info);
VulkanHandle<VkDevice> CreateLogicalDevice(
    VkPhysicalDevice device,
    const std::vector<VulkanQueueRequest>& requests,
    const VulkanDeviceCreator& create_device,
    VulkanDriverMemory& driver_memory
);

}  // namespace chrono_compute
