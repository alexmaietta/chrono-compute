// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "chrono_compute/runtime/backends/IDevice.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanCheck.h"

namespace chrono_compute {

class VulkanDriverMemory {
  public:
    explicit VulkanDriverMemory(VkPhysicalDevice device);

    VulkanDriverMemory(const VulkanDriverMemory&) = delete;
    VulkanDriverMemory& operator=(const VulkanDriverMemory&) = delete;

    VkDeviceDeviceMemoryReportCreateInfoEXT DescribeReports();
    std::vector<MemoryUse> ListUses() const;

  private:
    struct Allocation {
        std::string label;
        size_t size;
    };

    static void VKAPI_PTR
    Receive(const VkDeviceMemoryReportCallbackDataEXT* event, void* driver_memory);
    void Add(const VkDeviceMemoryReportCallbackDataEXT& event);
    void Remove(uint64_t id);

    VkPhysicalDeviceMemoryProperties m_memory;
    mutable std::mutex m_mutex;
    std::unordered_map<uint64_t, Allocation> m_allocations;
    std::map<std::string, MemoryUse> m_uses;
};

}  // namespace chrono_compute
