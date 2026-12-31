// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/vulkan/VulkanDescriptorTable.h"

#include <iterator>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/types/IndexFault.h"

namespace chrono_compute {

namespace {

constexpr uint32_t sampled_texture_binding = 1;
constexpr uint32_t storage_level_binding = 2;
constexpr uint32_t sampled_texture_capacity = 65536;
constexpr uint32_t storage_level_capacity = 65536;

VulkanHandle<VkDescriptorSetLayout> CreateTableLayout(VkDevice device)
{
    const std::array<VkDescriptorSetLayoutBinding, 2> bindings = {{
        {sampled_texture_binding,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         sampled_texture_capacity,
         VK_SHADER_STAGE_ALL,
         nullptr},
        {storage_level_binding,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         storage_level_capacity,
         VK_SHADER_STAGE_ALL,
         nullptr},
    }};
    const VkDescriptorBindingFlags flags = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                                           VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                                           VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
    const std::array<VkDescriptorBindingFlags, 2> binding_flags = {flags, flags};

    VkDescriptorSetLayoutBindingFlagsCreateInfo flag_info = {};
    flag_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
    flag_info.bindingCount = static_cast<uint32_t>(binding_flags.size());
    flag_info.pBindingFlags = binding_flags.data();

    VkDescriptorSetLayoutCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    info.pNext = &flag_info;
    info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    info.bindingCount = static_cast<uint32_t>(bindings.size());
    info.pBindings = bindings.data();

    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    Check(
        vkCreateDescriptorSetLayout(device, &info, nullptr, &layout),
        "Creating the descriptor table layout"
    );
    return {device, layout, vkDestroyDescriptorSetLayout};
}

VulkanHandle<VkDescriptorSetLayout> CreateFaultLayout(VkDevice device)
{
    const VkDescriptorSetLayoutBinding binding = {
        index_fault_binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_ALL, nullptr
    };
    const VkDescriptorBindingFlags flags = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;

    VkDescriptorSetLayoutBindingFlagsCreateInfo flag_info = {};
    flag_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
    flag_info.bindingCount = 1;
    flag_info.pBindingFlags = &flags;

    VkDescriptorSetLayoutCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    info.pNext = &flag_info;
    info.bindingCount = 1;
    info.pBindings = &binding;

    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    Check(
        vkCreateDescriptorSetLayout(device, &info, nullptr, &layout),
        "Creating the index fault layout"
    );
    return {device, layout, vkDestroyDescriptorSetLayout};
}

VulkanHandle<VkDescriptorPool> CreatePool(VkDevice device)
{
    const std::array<VkDescriptorPoolSize, 3> sizes = {{
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, sampled_texture_capacity},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, storage_level_capacity},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
    }};

    VkDescriptorPoolCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    info.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
    info.maxSets = static_cast<uint32_t>(std::tuple_size_v<VulkanDescriptorTable::SetLayouts>);
    info.poolSizeCount = static_cast<uint32_t>(sizes.size());
    info.pPoolSizes = sizes.data();

    VkDescriptorPool pool = VK_NULL_HANDLE;
    Check(vkCreateDescriptorPool(device, &info, nullptr, &pool), "Creating the descriptor table");
    return {device, pool, vkDestroyDescriptorPool};
}

VkDescriptorSet AllocateSet(VkDevice device, VkDescriptorPool pool, VkDescriptorSetLayout layout)
{
    VkDescriptorSetAllocateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    info.descriptorPool = pool;
    info.descriptorSetCount = 1;
    info.pSetLayouts = &layout;

    VkDescriptorSet set = VK_NULL_HANDLE;
    Check(vkAllocateDescriptorSets(device, &info, &set), "Allocating a descriptor set");
    return set;
}

}  // namespace

VulkanDescriptorTable::VulkanDescriptorTable(VkDevice device)
    : m_device(device),
      m_fault_layout(CreateFaultLayout(device)),
      m_layout(CreateTableLayout(device)),
      m_pool(CreatePool(device)),
      m_fault_set(AllocateSet(device, m_pool.Get(), m_fault_layout.Get())),
      m_set(AllocateSet(device, m_pool.Get(), m_layout.Get())),
      m_sampled_slots(sampled_texture_capacity, "sampled textures"),
      m_storage_slots(storage_level_capacity, "storage texture levels")
{
}

VulkanDescriptorTable::SetLayouts VulkanDescriptorTable::ListSetLayouts() const
{
    SetLayouts layouts;
    layouts[device_binding_space] = m_fault_layout.Get();
    layouts[descriptor_table_space] = m_layout.Get();
    return layouts;
}

void VulkanDescriptorTable::RecordBind(
    VkCommandBuffer commands,
    VkPipelineBindPoint bind_point,
    VkPipelineLayout layout
) const
{
    std::array<VkDescriptorSet, std::tuple_size_v<SetLayouts>> sets;
    sets[device_binding_space] = m_fault_set;
    sets[descriptor_table_space] = m_set;
    vkCmdBindDescriptorSets(
        commands, bind_point, layout, 0, static_cast<uint32_t>(sets.size()), sets.data(), 0, nullptr
    );
}

VulkanHandle<uint32_t> VulkanDescriptorTable::AddSampledTexture(const VkDescriptorImageInfo& image)
{
    const uint32_t slot = m_sampled_slots.Take(1);
    WriteDescriptors(
        sampled_texture_binding, slot, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, {image}
    );
    return {slot, [this](uint32_t taken) { m_sampled_slots.Free(taken, 1); }};
}

VulkanHandle<uint32_t> VulkanDescriptorTable::AddStorageLevels(
    const std::vector<VkDescriptorImageInfo>& levels
)
{
    const auto count = static_cast<uint32_t>(levels.size());
    const uint32_t first_slot = m_storage_slots.Take(count);
    WriteDescriptors(storage_level_binding, first_slot, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, levels);
    return {first_slot, [this, count](uint32_t taken) { m_storage_slots.Free(taken, count); }};
}

void VulkanDescriptorTable::BindIndexFaults(const VkDescriptorBufferInfo& block)
{
    VkWriteDescriptorSet write = {};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = m_fault_set;
    write.dstBinding = index_fault_binding;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &block;
    vkUpdateDescriptorSets(m_device, 1, &write, 0, nullptr);
}

void VulkanDescriptorTable::WriteDescriptors(
    uint32_t binding,
    uint32_t first_slot,
    VkDescriptorType type,
    const std::vector<VkDescriptorImageInfo>& images
)
{
    VkWriteDescriptorSet write = {};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = m_set;
    write.dstBinding = binding;
    write.dstArrayElement = first_slot;
    write.descriptorCount = static_cast<uint32_t>(images.size());
    write.descriptorType = type;
    write.pImageInfo = images.data();
    vkUpdateDescriptorSets(m_device, 1, &write, 0, nullptr);
}

VulkanSlots::VulkanSlots(uint32_t capacity, const char* contents)
    : m_capacity(capacity),
      m_contents(contents),
      m_next_slot(0)
{
}

uint32_t VulkanSlots::Take(uint32_t count)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    for (auto run = m_freed_runs.begin(); run != m_freed_runs.end(); ++run)
    {
        const auto [first, length] = *run;
        if (length < count)
            continue;

        m_freed_runs.erase(run);
        if (length > count)
            m_freed_runs.emplace(first + count, length - count);
        return first;
    }

    if (count > m_capacity - m_next_slot)
        throw UnsupportedError("The device holds at most {} live {}", m_capacity, m_contents);
    const uint32_t first = m_next_slot;
    m_next_slot += count;
    return first;
}

void VulkanSlots::Free(uint32_t first, uint32_t count)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    auto run = m_freed_runs.emplace(first, count).first;

    const auto next = std::next(run);
    if (next != m_freed_runs.end() && run->first + run->second == next->first)
    {
        run->second += next->second;
        m_freed_runs.erase(next);
    }

    if (run == m_freed_runs.begin())
        return;
    const auto previous = std::prev(run);
    if (previous->first + previous->second == run->first)
    {
        previous->second += run->second;
        m_freed_runs.erase(run);
    }
}

}  // namespace chrono_compute
