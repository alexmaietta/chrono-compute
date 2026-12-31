// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/vulkan/VulkanDriverMemory.h"

#include <algorithm>

namespace chrono_compute {

namespace {

const char* DescribeOwner(VkObjectType type)
{
    switch (type)
    {
    case VK_OBJECT_TYPE_DEVICE:
        return "device";
    case VK_OBJECT_TYPE_QUEUE:
        return "queues";
    case VK_OBJECT_TYPE_COMMAND_POOL:
    case VK_OBJECT_TYPE_COMMAND_BUFFER:
        return "commands";
    case VK_OBJECT_TYPE_DESCRIPTOR_POOL:
    case VK_OBJECT_TYPE_DESCRIPTOR_SET:
        return "descriptors";
    case VK_OBJECT_TYPE_PIPELINE:
    case VK_OBJECT_TYPE_PIPELINE_CACHE:
    case VK_OBJECT_TYPE_SHADER_MODULE:
        return "pipelines";
    case VK_OBJECT_TYPE_QUERY_POOL:
        return "queries";
    case VK_OBJECT_TYPE_SWAPCHAIN_KHR:
        return "swapchains";
    default:
        return "other";
    }
}

}  // namespace

VulkanDriverMemory::VulkanDriverMemory(VkPhysicalDevice device)
{
    vkGetPhysicalDeviceMemoryProperties(device, &m_memory);
}

VkDeviceDeviceMemoryReportCreateInfoEXT VulkanDriverMemory::DescribeReports()
{
    VkDeviceDeviceMemoryReportCreateInfoEXT info = {};
    info.sType = VK_STRUCTURE_TYPE_DEVICE_DEVICE_MEMORY_REPORT_CREATE_INFO_EXT;
    info.pfnUserCallback = Receive;
    info.pUserData = this;
    return info;
}

std::vector<MemoryUse> VulkanDriverMemory::ListUses() const
{
    std::vector<MemoryUse> uses;
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        for (const auto& [label, use] : m_uses)
            uses.push_back(use);
    }

    const auto is_larger = [](const MemoryUse& a, const MemoryUse& b) { return a.size > b.size; };
    std::stable_sort(uses.begin(), uses.end(), is_larger);
    return uses;
}

void VKAPI_PTR
VulkanDriverMemory::Receive(const VkDeviceMemoryReportCallbackDataEXT* event, void* driver_memory)
{
    VulkanDriverMemory& memory = *static_cast<VulkanDriverMemory*>(driver_memory);
    if (event->type == VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_ALLOCATE_EXT)
        memory.Add(*event);
    if (event->type == VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_FREE_EXT)
        memory.Remove(event->memoryObjectId);
}

void VulkanDriverMemory::Add(const VkDeviceMemoryReportCallbackDataEXT& event)
{
    const bool is_requested = event.objectType == VK_OBJECT_TYPE_DEVICE_MEMORY;
    const VkMemoryHeapFlags heap_flags = m_memory.memoryHeaps[event.heapIndex].flags;
    const bool is_on_device = (heap_flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
    if (is_requested || !is_on_device)
        return;

    const std::string label = DescribeOwner(event.objectType);
    const std::lock_guard<std::mutex> lock(m_mutex);
    m_allocations[event.memoryObjectId] = {label, event.size};
    MemoryUse& use = m_uses[label];
    use.label = label;
    use.size += event.size;
    use.peak_size = std::max(use.peak_size, use.size);
    ++use.allocation_count;
}

void VulkanDriverMemory::Remove(uint64_t id)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    const auto found = m_allocations.find(id);
    if (found == m_allocations.end())
        return;

    MemoryUse& use = m_uses.at(found->second.label);
    use.size -= found->second.size;
    --use.allocation_count;
    m_allocations.erase(found);
}

}  // namespace chrono_compute
