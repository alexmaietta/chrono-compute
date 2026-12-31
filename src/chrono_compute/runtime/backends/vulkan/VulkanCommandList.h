// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <memory>
#include <vector>

#include "chrono_compute/runtime/backends/ICommandList.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanContext.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanHandle.h"

namespace chrono_compute {

class VulkanTimestamp;

struct VulkanCommandAccess {
    VkPipelineStageFlags stage;
    VkAccessFlags reads;
    VkAccessFlags writes;
};

class VulkanCommandList : public ICommandList {
  public:
    VulkanCommandList(
        std::shared_ptr<const VulkanContext> context,
        QueueKind kind,
        CommandListUsage usage
    );

    bool IsEmpty() const override;
    void BeginLabel(const char* name) override;
    void EndLabel() override;

    VkCommandBuffer BeginCommand(const VulkanCommandAccess& access);
    VkCommandBuffer JoinCommand(const VulkanCommandAccess& access);
    VkCommandBuffer Close();
    void MarkSubmitted() const;

  private:
    void Record(const BufferCopy& copy) override;
    void Record(const BufferToTextureCopy& copy) override;
    void Record(const TextureToBufferCopy& copy) override;
    void Record(const TextureToTextureCopy& copy) override;
    void Record(const KernelDispatch& dispatch) override;
    void Record(const RenderPass& pass) override;
    void RecordClear(ITexture& texture) override;
    void RecordTimestamp(ITimestamp& timestamp) override;
    void RecordConditionBegin(const ConditionalPredicate& predicate) override;
    void RecordConditionEnd() override;
    void RecordDraw(const Draw& draw, const PixelRect& scissor);

    std::shared_ptr<const VulkanContext> m_context;
    VulkanHandle<VkCommandPool> m_pool;
    VkCommandBuffer m_commands;
    VulkanCommandAccess m_previous =
        {VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, VK_ACCESS_MEMORY_WRITE_BIT};

    std::vector<VulkanTimestamp*> m_timestamps;
    bool m_is_empty = true;
    bool m_is_closed = false;
};

}  // namespace chrono_compute
