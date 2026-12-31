// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <mutex>
#include <vector>

#include "chrono_compute/runtime/backends/vulkan/VulkanCheck.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanHandle.h"
#include "chrono_compute/runtime/types/Prelude.h"

namespace chrono_compute {

class VulkanSlots {
  public:
    VulkanSlots(uint32_t capacity, const char* contents);

    uint32_t Take(uint32_t count);
    void Free(uint32_t first, uint32_t count);

  private:
    uint32_t m_capacity;
    const char* m_contents;
    std::mutex m_mutex;
    uint32_t m_next_slot;
    std::map<uint32_t, uint32_t> m_freed_runs;
};

class VulkanDescriptorTable {
  public:
    explicit VulkanDescriptorTable(VkDevice device);
    VulkanDescriptorTable(const VulkanDescriptorTable&) = delete;
    VulkanDescriptorTable& operator=(const VulkanDescriptorTable&) = delete;

    using SetLayouts = std::array<VkDescriptorSetLayout, descriptor_table_space + 1>;

    SetLayouts ListSetLayouts() const;
    void RecordBind(
        VkCommandBuffer commands,
        VkPipelineBindPoint bind_point,
        VkPipelineLayout layout
    ) const;

    VulkanHandle<uint32_t> AddSampledTexture(const VkDescriptorImageInfo& image);
    VulkanHandle<uint32_t> AddStorageLevels(const std::vector<VkDescriptorImageInfo>& levels);
    void BindIndexFaults(const VkDescriptorBufferInfo& block);

  private:
    void WriteDescriptors(
        uint32_t binding,
        uint32_t first_slot,
        VkDescriptorType type,
        const std::vector<VkDescriptorImageInfo>& images
    );

    VkDevice m_device;
    VulkanHandle<VkDescriptorSetLayout> m_fault_layout;
    VulkanHandle<VkDescriptorSetLayout> m_layout;
    VulkanHandle<VkDescriptorPool> m_pool;
    VkDescriptorSet m_fault_set;
    VkDescriptorSet m_set;
    VulkanSlots m_sampled_slots;
    VulkanSlots m_storage_slots;
};

}  // namespace chrono_compute
