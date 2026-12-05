// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <volk.h>

#include "chrono_compute/device/adapter.h"

namespace chrono_compute::device::backends::vulkan {

struct FeatureChain {
    explicit FeatureChain(VkPhysicalDevice device);
    FeatureChain(const FeatureChain&) = delete;
    FeatureChain& operator=(const FeatureChain&) = delete;

    VkPhysicalDeviceFeatures2 base{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomicFloat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
    std::vector<const char*> extensions;
};

struct PropertyChain {
    explicit PropertyChain(VkPhysicalDevice device);
    PropertyChain(const PropertyChain&) = delete;
    PropertyChain& operator=(const PropertyChain&) = delete;

    VkPhysicalDeviceProperties2 base{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    VkPhysicalDeviceVulkan11Properties v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES};
    VkPhysicalDeviceVulkan12Properties v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
    VkPhysicalDeviceVulkan13Properties v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT hostImport{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
};

struct QueueFamily {
    uint32_t index = 0;
    uint32_t queues = 0;
};

struct QueueFamilies {
    QueueFamily compute;
    QueueFamily copy;
};

VkInstance LoadInstance();

std::vector<AdapterInfo> ListAdapters();

VkPhysicalDevice FindPhysicalDevice(const std::array<uint8_t, kUuidBytes>& uuid);

std::optional<QueueFamilies> FindQueueFamilies(VkPhysicalDevice device);

bool HasDeviceExtension(VkPhysicalDevice device, std::string_view name);

bool ImportsHostMemory(const FeatureChain& features);

std::string DescribeFailure(VkResult result, std::string_view call);

void Check(VkResult result, std::string_view call);

} // namespace chrono_compute::device::backends::vulkan
