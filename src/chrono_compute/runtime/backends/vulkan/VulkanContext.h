// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <vk_mem_alloc.h>

#include "chrono_compute/runtime/backends/IBuffer.h"
#include "chrono_compute/runtime/backends/IQueue.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanCheck.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanDescriptorTable.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanDriverMemory.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanHandle.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanInstance.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanRequirements.h"

namespace chrono_compute {

struct VulkanRayTracingFunctions {
    PFN_vkCreateAccelerationStructureKHR create_acceleration_structure;
    PFN_vkDestroyAccelerationStructureKHR destroy_acceleration_structure;
    PFN_vkGetAccelerationStructureBuildSizesKHR get_build_sizes;
    PFN_vkGetAccelerationStructureDeviceAddressKHR get_acceleration_structure_address;
    PFN_vkCmdBuildAccelerationStructuresKHR cmd_build_acceleration_structures;
    PFN_vkCmdWriteAccelerationStructuresPropertiesKHR cmd_write_acceleration_structure_properties;
    PFN_vkCmdCopyAccelerationStructureKHR cmd_copy_acceleration_structure;
};

struct VulkanRayTracingSupport {
    VulkanRayTracingFunctions functions;
    VkDeviceSize scratch_alignment;
};

struct VulkanConditionalFunctions {
    PFN_vkCmdBeginConditionalRenderingEXT cmd_begin_conditional_rendering;
    PFN_vkCmdEndConditionalRenderingEXT cmd_end_conditional_rendering;
};

class VulkanSharedBlocks {
  public:
    template <typename Share>
    std::shared_ptr<SharedBlock> FindOrShare(VkDeviceMemory memory, const Share& share)
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        std::shared_ptr<SharedBlock>& block = m_blocks[memory];
        if (!block)
            block = share();
        return block;
    }

    void Forget(VkDeviceMemory memory);

  private:
    std::mutex m_mutex;
    std::unordered_map<VkDeviceMemory, std::shared_ptr<SharedBlock>> m_blocks;
};

struct VulkanSharedQueue {
    VkQueue handle;
    uint32_t family;
    uint32_t index;
    int priority;
    std::mutex submit_mutex;
};

struct VulkanDeviceSetup {
    VkPhysicalDevice physical_device;
    VulkanQueueFamilies queue_families;
    VulkanDeviceCreator create_device;
};

class VulkanContext {
  public:
    VulkanContext(std::shared_ptr<const VulkanInstance> instance, const VulkanDeviceSetup& setup);
    ~VulkanContext();

    const VulkanInstance& GetInstance() const;
    VkPhysicalDevice GetPhysicalDevice() const;
    VkDevice GetDevice() const;
    uint32_t GetQueueFamily(QueueKind kind) const;
    std::vector<VulkanSharedQueue*> ListQueues(uint32_t family) const;
    const std::vector<uint32_t>& GetSharingFamilies() const;

    const VkPhysicalDeviceProperties& GetProperties() const;
    std::string GetDeviceName() const;
    double GetTimestampPeriod() const;
    uint32_t GetMaxPushConstantsSize() const;
    VkDeviceSize GetScratchAlignment() const;
    bool HasRayTracing() const;
    bool HasPresentation() const;
    bool HasGraphics() const;
    bool ReportsDriverMemory() const;

    const VulkanRayTracingFunctions& GetRayTracingFunctions() const;
    const VulkanConditionalFunctions& GetConditionalFunctions() const;
    const std::optional<VulkanDebugFunctions>& GetDebugFunctions() const;
    VmaAllocator GetAllocator() const;
    const std::optional<VulkanHandle<VmaPool>>& GetSharedPool() const;
    VulkanSharedBlocks& GetSharedBlocks() const;
    VkBufferUsageFlags GetBufferUsage() const;
    VulkanDescriptorTable& GetDescriptorTable() const;
    const VulkanDriverMemory& GetDriverMemory() const;

  private:
    const VulkanRayTracingSupport& RequireRayTracing() const;

    std::shared_ptr<const VulkanInstance> m_instance;
    VkPhysicalDevice m_physical_device;
    VulkanQueueFamilies m_queue_families;
    std::vector<VulkanQueueRequest> m_queue_requests;
    std::vector<uint32_t> m_sharing_families;

    VkPhysicalDeviceProperties m_properties;
    bool m_has_presentation;
    bool m_has_graphics;
    bool m_reports_driver_memory;

    VulkanDriverMemory m_driver_memory;
    VulkanHandle<VkDevice> m_device;
    std::vector<std::unique_ptr<VulkanSharedQueue>> m_queues;
    std::optional<VulkanRayTracingSupport> m_ray_tracing;
    VulkanConditionalFunctions m_conditional;
    mutable VulkanSharedBlocks m_shared_blocks;
    VulkanHandle<VmaAllocator> m_allocator;
    std::optional<VulkanHandle<VmaPool>> m_shared_pool;
    mutable VulkanDescriptorTable m_descriptor_table;
};

}  // namespace chrono_compute
