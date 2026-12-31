// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/vulkan/VulkanStorageTexture.h"

#include <vector>

#include "chrono_compute/runtime/backends/vulkan/VulkanTexture.h"

namespace chrono_compute {

namespace {

VulkanHandle<uint32_t> AddDescriptors(const VulkanContext& context, const ITexture& texture)
{
    const auto& vulkan_texture = static_cast<const VulkanTexture&>(texture);
    if (vulkan_texture.GetLayout() != VK_IMAGE_LAYOUT_GENERAL)
        throw UnsupportedError("Kernels write only textures kept in the general image layout");

    std::vector<VkDescriptorImageInfo> levels;
    for (uint32_t level = 0; level < texture.GetDesc().mip_count; ++level)
        levels.push_back(
            {VK_NULL_HANDLE, vulkan_texture.GetLevelView(level), VK_IMAGE_LAYOUT_GENERAL}
        );
    return context.GetDescriptorTable().AddStorageLevels(levels);
}

}  // namespace

VulkanStorageTexture::VulkanStorageTexture(const VulkanContext& context, const ITexture& texture)
    : m_descriptors(AddDescriptors(context, texture))
{
}

uint64_t VulkanStorageTexture::GetFirstLevelHandle() const
{
    return m_descriptors.Get();
}

}  // namespace chrono_compute
