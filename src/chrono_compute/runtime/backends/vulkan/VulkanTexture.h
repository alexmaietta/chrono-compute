// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>

#include "chrono_compute/runtime/backends/ITexture.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanContext.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanHandle.h"

namespace chrono_compute {

struct ImageTransition {
    VkImage image;
    VkImageSubresourceRange range;
    VkImageLayout old_layout;
    VkImageLayout new_layout;
    VkPipelineStageFlags source_stage;
    VkAccessFlags source_access;
    VkPipelineStageFlags target_stage;
    VkAccessFlags target_access;
};

struct VulkanRegionCopy {
    VkBuffer buffer;
    size_t offset;
    TextureRegion region;
};

struct VulkanBlitTarget {
    VkImage image;
    VkExtent2D extent;
    VkFilter filter;
};

VkFormat DescribeVulkanFormat(TextureFormat format);
VkImageSubresourceRange DescribeLevel(const TextureDesc& desc, uint32_t level);
void RecordTransition(VkCommandBuffer commands, const ImageTransition& transition);

class VulkanTexture : public ITexture {
  public:
    VulkanTexture(std::shared_ptr<const VulkanContext> context, const TextureDesc& desc);
    VulkanTexture(
        std::shared_ptr<const VulkanContext> context,
        VkImage image,
        const TextureDesc& desc,
        VkImageLayout layout
    );
    VulkanTexture(const VulkanTexture&) = delete;
    VulkanTexture& operator=(const VulkanTexture&) = delete;

    const TextureDesc& GetDesc() const override;
    bool CanFilterLinearly() const override;
    VkImage GetHandle() const;
    VkImageView GetView() const;
    VkImageView GetLevelView(uint32_t level) const;
    VkImageView GetTargetView() const;
    VkImageLayout GetLayout() const;

    void RecordWrite(VkCommandBuffer commands, const VulkanRegionCopy& copy);
    void RecordRead(VkCommandBuffer commands, const VulkanRegionCopy& copy) const;
    void RecordBlit(VkCommandBuffer commands, const VulkanBlitTarget& target) const;
    void RecordCopy(VkCommandBuffer commands, const VulkanTexture& source);
    void RecordClear(VkCommandBuffer commands);
    void RecordTargetBegin(VkCommandBuffer commands);
    void RecordTargetEnd(VkCommandBuffer commands) const;

  private:
    void RecordFirstWrite(VkCommandBuffer commands);
    VkImageLayout DescribeCurrentLayout() const;
    VkImageSubresourceRange DescribeAllLevels() const;

    std::shared_ptr<const VulkanContext> m_context;
    TextureDesc m_desc;
    VulkanHandle<VkImage> m_image;
    VkImageLayout m_layout;
    bool m_holds_texels;
    std::optional<VulkanHandle<VkImageView>> m_view;
    std::deque<VulkanHandle<VkImageView>> m_level_views;
    std::optional<VulkanHandle<VkImageView>> m_target_view;
};

}  // namespace chrono_compute
