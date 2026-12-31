// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/vulkan/VulkanCommandList.h"

#include <algorithm>
#include <utility>

#include "chrono_compute/runtime/backends/vulkan/VulkanBuffer.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanGraphicsPipeline.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanKernel.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanTexture.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanTimestamp.h"

namespace chrono_compute {
namespace {
VulkanHandle<VkCommandPool> CreateCommandPool(const VulkanContext& context, QueueKind kind)
{
    VkCommandPoolCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    info.queueFamilyIndex = context.GetQueueFamily(kind);

    const VkDevice device = context.GetDevice();
    VkCommandPool pool = VK_NULL_HANDLE;
    Check(vkCreateCommandPool(device, &info, nullptr, &pool), "Creating a command pool");
    return {device, pool, vkDestroyCommandPool};
}

VkCommandBufferUsageFlags DescribeUsage(CommandListUsage usage)
{
    switch (usage)
    {
    case CommandListUsage::Once:
        return VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    case CommandListUsage::Replay:
        return VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
    }
    throw ArgumentError("Unknown command list usage {}", static_cast<int>(usage));
}

VkCommandBuffer BeginCommandBuffer(VkDevice device, VkCommandPool pool, CommandListUsage usage)
{
    VkCommandBufferAllocateInfo allocate = {};
    allocate.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocate.commandPool = pool;
    allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate.commandBufferCount = 1;
    VkCommandBuffer commands = VK_NULL_HANDLE;
    Check(vkAllocateCommandBuffers(device, &allocate, &commands), "Allocating a command buffer");

    VkCommandBufferBeginInfo begin = {};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = DescribeUsage(usage);
    Check(vkBeginCommandBuffer(commands, &begin), "Beginning a command buffer");
    return commands;
}

void RecordMemoryBarrier(
    VkCommandBuffer commands,
    const VulkanCommandAccess& previous,
    const VulkanCommandAccess& next
)
{
    VkMemoryBarrier barrier = {};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = previous.writes;
    barrier.dstAccessMask = next.reads | next.writes;
    vkCmdPipelineBarrier(
        commands, previous.stage, next.stage, 0, 1, &barrier, 0, nullptr, 0, nullptr
    );
}

VkRect2D DescribeArea(const PixelRect& area)
{
    return {
        {static_cast<int32_t>(area.x), static_cast<int32_t>(area.y)}, {area.width, area.height}
    };
}

void RecordViewport(VkCommandBuffer commands, const TextureDesc& target)
{
    VkViewport upward = {};
    upward.y = static_cast<float>(target.height);
    upward.width = static_cast<float>(target.width);
    upward.height = -static_cast<float>(target.height);
    upward.maxDepth = 1.0f;
    vkCmdSetViewport(commands, 0, 1, &upward);
}

void RecordTargetLoad(VkCommandBuffer commands, const VulkanTexture& target, const RenderPass& pass)
{
    VkRenderingAttachmentInfo color = {};
    color.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    color.imageView = target.GetTargetView();
    color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color.loadOp = pass.clear_color ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    if (pass.clear_color)
        std::copy(
            pass.clear_color->begin(), pass.clear_color->end(), color.clearValue.color.float32
        );

    const TextureDesc& desc = target.GetDesc();
    VkRenderingInfo rendering = {};
    rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    rendering.renderArea.extent = {desc.width, desc.height};
    rendering.layerCount = 1;
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachments = &color;
    vkCmdBeginRendering(commands, &rendering);
}

VulkanCommandAccess DescribeDispatch(const VulkanContext& context, const KernelDispatch& dispatch)
{
    VulkanCommandAccess access = {
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT
    };
    if (context.HasRayTracing())
        access.reads |= VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    if (dispatch.indirect_group_count)
    {
        access.stage |= VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
        access.reads |= VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
    }
    return access;
}

}  // namespace

VulkanCommandList::VulkanCommandList(
    std::shared_ptr<const VulkanContext> context,
    QueueKind kind,
    CommandListUsage usage
)
    : ICommandList(kind),
      m_context(std::move(context)),
      m_pool(CreateCommandPool(*m_context, kind)),
      m_commands(BeginCommandBuffer(m_context->GetDevice(), m_pool.Get(), usage))
{
}

bool VulkanCommandList::IsEmpty() const
{
    return m_is_empty;
}

void VulkanCommandList::Record(const BufferCopy& copy)
{
    const VkBuffer source = static_cast<const VulkanBuffer&>(copy.source).GetHandle();
    const VkBuffer target = static_cast<const VulkanBuffer&>(copy.target).GetHandle();

    VkBufferCopy region = {};
    region.srcOffset = copy.source_offset;
    region.dstOffset = copy.target_offset;
    region.size = copy.size;
    const VulkanCommandAccess access = {
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT
    };
    vkCmdCopyBuffer(BeginCommand(access), source, target, 1, &region);
}

void VulkanCommandList::Record(const BufferToTextureCopy& copy)
{
    VulkanTexture& target = static_cast<VulkanTexture&>(copy.target);

    const VkBuffer source = static_cast<const VulkanBuffer&>(copy.source).GetHandle();
    const VulkanCommandAccess access = {
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT
    };
    target.RecordWrite(BeginCommand(access), {source, copy.source_offset, copy.region});
}

void VulkanCommandList::Record(const TextureToBufferCopy& copy)
{
    const VulkanTexture& source = static_cast<const VulkanTexture&>(copy.source);

    const VkBuffer target = static_cast<const VulkanBuffer&>(copy.target).GetHandle();
    const VulkanCommandAccess access = {
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT
    };
    source.RecordRead(BeginCommand(access), {target, copy.target_offset, copy.region});
}

void VulkanCommandList::Record(const TextureToTextureCopy& copy)
{
    const VulkanTexture& source = static_cast<const VulkanTexture&>(copy.source);
    VulkanTexture& target = static_cast<VulkanTexture&>(copy.target);

    const VulkanCommandAccess access = {
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT
    };
    target.RecordCopy(BeginCommand(access), source);
}

void VulkanCommandList::RecordClear(ITexture& texture)
{
    if (IsCompressed(texture.GetDesc().format))
        throw UnsupportedError("Vulkan can't clear compressed textures, copy zeroed blocks in");

    const VulkanCommandAccess access = {
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, VK_ACCESS_TRANSFER_WRITE_BIT
    };
    static_cast<VulkanTexture&>(texture).RecordClear(BeginCommand(access));
}

void VulkanCommandList::Record(const KernelDispatch& dispatch)
{
    const VulkanKernel& kernel = static_cast<const VulkanKernel&>(dispatch.kernel);

    const VulkanCommandAccess access = DescribeDispatch(*m_context, dispatch);
    const bool joins_previous = dispatch.order == DispatchOrder::WithPrevious &&
                                !dispatch.indirect_group_count && !m_is_empty;
    const VkCommandBuffer commands = joins_previous ? JoinCommand(access) : BeginCommand(access);
    vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, kernel.GetPipeline());
    m_context->GetDescriptorTable().RecordBind(
        commands, VK_PIPELINE_BIND_POINT_COMPUTE, kernel.GetLayout()
    );
    if (dispatch.parameter_size > 0)
        vkCmdPushConstants(
            commands,
            kernel.GetLayout(),
            VK_SHADER_STAGE_COMPUTE_BIT,
            0,
            static_cast<uint32_t>(dispatch.parameter_size),
            dispatch.parameters
        );

    if (const std::optional<IndirectGroupCount>& group_count = dispatch.indirect_group_count)
    {
        const auto& buffer = static_cast<const VulkanBuffer&>(group_count->buffer);
        vkCmdDispatchIndirect(commands, buffer.GetHandle(), group_count->offset);
        return;
    }
    vkCmdDispatch(
        commands, dispatch.group_count[0], dispatch.group_count[1], dispatch.group_count[2]
    );
}

void VulkanCommandList::Record(const RenderPass& pass)
{
    VulkanTexture& target = static_cast<VulkanTexture&>(pass.target);
    const TextureDesc& desc = target.GetDesc();
    const VulkanCommandAccess access = {
        VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_SHADER_READ_BIT,
        VK_ACCESS_SHADER_WRITE_BIT
    };

    const VkCommandBuffer commands = BeginCommand(access);
    target.RecordTargetBegin(commands);
    RecordTargetLoad(commands, target, pass);
    RecordViewport(commands, desc);
    for (const Draw& draw : pass.draws)
        RecordDraw(draw, draw.scissor.value_or(PixelRect{0, 0, desc.width, desc.height}));

    vkCmdEndRendering(commands);
    target.RecordTargetEnd(commands);
}

void VulkanCommandList::RecordDraw(const Draw& draw, const PixelRect& scissor)
{
    const auto& pipeline = static_cast<const VulkanGraphicsPipeline&>(draw.pipeline);
    const VkRect2D area = DescribeArea(scissor);

    vkCmdBindPipeline(m_commands, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline.GetPipeline());
    m_context->GetDescriptorTable().RecordBind(
        m_commands, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline.GetLayout()
    );
    if (draw.parameter_size > 0)
        vkCmdPushConstants(
            m_commands,
            pipeline.GetLayout(),
            VulkanGraphicsPipeline::stages,
            0,
            static_cast<uint32_t>(draw.parameter_size),
            draw.parameters
        );
    vkCmdSetScissor(m_commands, 0, 1, &area);
    vkCmdDraw(m_commands, draw.vertex_count, 1, 0, 0);
}

void VulkanCommandList::RecordTimestamp(ITimestamp& timestamp)
{
    auto& written = static_cast<VulkanTimestamp&>(timestamp);
    const VkQueryPool pool = written.GetPool();
    const VkCommandBuffer commands = BeginCommand({VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0});
    vkCmdResetQueryPool(commands, pool, 0, 1);
    vkCmdWriteTimestamp(commands, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool, 0);
    m_timestamps.push_back(&written);
}

void VulkanCommandList::RecordConditionBegin(const ConditionalPredicate& predicate)
{
    VkConditionalRenderingBeginInfoEXT info = {};
    info.sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT;
    info.buffer = static_cast<const VulkanBuffer&>(predicate.buffer).GetHandle();
    info.offset = predicate.offset;
    const VulkanCommandAccess access = {
        VK_PIPELINE_STAGE_CONDITIONAL_RENDERING_BIT_EXT,
        VK_ACCESS_CONDITIONAL_RENDERING_READ_BIT_EXT,
        0
    };
    m_context->GetConditionalFunctions().cmd_begin_conditional_rendering(
        BeginCommand(access), &info
    );
}

void VulkanCommandList::RecordConditionEnd()
{
    m_context->GetConditionalFunctions().cmd_end_conditional_rendering(m_commands);
}

VkCommandBuffer VulkanCommandList::Close()
{
    if (m_is_closed)
        return m_commands;
    RequireClosable();

    m_is_closed = true;
    RecordMemoryBarrier(
        m_commands, m_previous, {VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT, 0}
    );
    Check(vkEndCommandBuffer(m_commands), "Ending a command buffer");
    return m_commands;
}

void VulkanCommandList::BeginLabel(const char* name)
{
    const std::optional<VulkanDebugFunctions>& debug = m_context->GetDebugFunctions();
    if (!debug)
        return;

    VkDebugUtilsLabelEXT label = {};
    label.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT;
    label.pLabelName = name;
    debug->cmd_begin_label(m_commands, &label);
}

void VulkanCommandList::EndLabel()
{
    const std::optional<VulkanDebugFunctions>& debug = m_context->GetDebugFunctions();
    if (debug)
        debug->cmd_end_label(m_commands);
}

VkCommandBuffer VulkanCommandList::BeginCommand(const VulkanCommandAccess& access)
{
    RecordMemoryBarrier(m_commands, m_previous, access);
    m_previous = access;
    m_is_empty = false;
    return m_commands;
}

VkCommandBuffer VulkanCommandList::JoinCommand(const VulkanCommandAccess& access)
{
    m_previous.stage |= access.stage;
    m_previous.reads |= access.reads;
    m_previous.writes |= access.writes;
    return m_commands;
}

void VulkanCommandList::MarkSubmitted() const
{
    for (VulkanTimestamp* const timestamp : m_timestamps)
        timestamp->MarkSubmitted();
}

}  // namespace chrono_compute
