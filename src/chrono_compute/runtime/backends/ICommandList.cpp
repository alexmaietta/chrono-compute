// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/ICommandList.h"

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

namespace {

void RequireGroupCountInBuffer(const IndirectGroupCount& group_count)
{
    constexpr size_t axis_size = sizeof(uint32_t);
    constexpr size_t axis_count = 3;
    RequireRange(group_count.buffer, group_count.offset, axis_count * axis_size);
    if (group_count.offset % axis_size != 0)
        throw ArgumentError(
            "A group count starts on a multiple of {} bytes, not at byte {}",
            axis_size,
            group_count.offset
        );
}

void RequireRenderTarget(const TextureDesc& target)
{
    const bool is_one_image = target.dimension == TextureDimension::Texture2D &&
                              target.layer_count == 1 && target.mip_count == 1;
    if (!is_one_image || !HasUsage(target.usage, TextureUsage::RenderTarget))
        throw ArgumentError("Drawing needs a 2D render target with one layer and one level");
}

void RequireScissorInTarget(const PixelRect& scissor, const TextureDesc& target)
{
    const bool fits = scissor.x <= target.width && scissor.width <= target.width - scissor.x &&
                      scissor.y <= target.height && scissor.height <= target.height - scissor.y;
    if (!fits)
        throw ArgumentError(
            "A scissor of {}x{} pixels at ({}, {}) is outside a target of {}x{}",
            scissor.width,
            scissor.height,
            scissor.x,
            scissor.y,
            target.width,
            target.height
        );
}

void RequireDrawable(const Draw& draw, const TextureDesc& target)
{
    const IGraphicsPipeline& pipeline = draw.pipeline;
    if (draw.parameter_size != pipeline.GetParameterSize())
        throw ArgumentError(
            "{} takes {} bytes of parameters but was given {}",
            pipeline.GetName(),
            pipeline.GetParameterSize(),
            draw.parameter_size
        );
    if (pipeline.GetTargetFormat() != target.format)
        throw ArgumentError(
            "{} draws into texture format {}, not {}",
            pipeline.GetName(),
            static_cast<int>(pipeline.GetTargetFormat()),
            static_cast<int>(target.format)
        );
    if (draw.scissor)
        RequireScissorInTarget(*draw.scissor, target);
}

}  // namespace

ICommandList::ICommandList(QueueKind kind)
    : m_kind(kind)
{
}

void ICommandList::CopyBuffer(const BufferCopy& copy)
{
    RequireUngated("Buffer copies");
    RequireRange(copy.source, copy.source_offset, copy.size);
    RequireRange(copy.target, copy.target_offset, copy.size);

    Record(copy);
}

void ICommandList::CopyBufferToTexture(const BufferToTextureCopy& copy)
{
    const TextureDesc& target = copy.target.GetDesc();
    RequireUngated("Texture copies");
    RequireWholeTexels(target.format, copy.source_offset);
    RequireRegionInLevel(target, copy.region);
    RequireRange(copy.source, copy.source_offset, MeasureRegion(target, copy.region));

    Record(copy);
}

void ICommandList::CopyTextureToBuffer(const TextureToBufferCopy& copy)
{
    const TextureDesc& source = copy.source.GetDesc();
    RequireUngated("Texture copies");
    RequireWholeTexels(source.format, copy.target_offset);
    RequireRegionInLevel(source, copy.region);
    RequireRange(copy.target, copy.target_offset, MeasureRegion(source, copy.region));

    Record(copy);
}

void ICommandList::CopyTextureToTexture(const TextureToTextureCopy& copy)
{
    RequireUngated("Texture copies");

    Record(copy);
}

void ICommandList::ClearTexture(ITexture& texture)
{
    RequireKernelQueue("Texture clears");
    RequireUngated("Texture clears");

    RecordClear(texture);
}

void ICommandList::Dispatch(const KernelDispatch& dispatch)
{
    RequireKernelQueue("Kernels");
    if (dispatch.parameter_size != dispatch.kernel.GetParameterSize())
        throw ArgumentError(
            "{} takes {} bytes of parameters but was given {}",
            dispatch.kernel.GetName(),
            dispatch.kernel.GetParameterSize(),
            dispatch.parameter_size
        );
    if (dispatch.indirect_group_count)
        RequireGroupCountInBuffer(*dispatch.indirect_group_count);

    Record(dispatch);
}

void ICommandList::Render(const RenderPass& pass)
{
    const TextureDesc& target = pass.target.GetDesc();
    RequireGraphicsQueue("Drawing");
    RequireUngated("Drawing");
    RequireRenderTarget(target);
    for (const Draw& draw : pass.draws)
        RequireDrawable(draw, target);

    Record(pass);
}

void ICommandList::WriteTimestamp(ITimestamp& timestamp)
{
    RequireUngated("Timestamps");
    RequireKernelQueue("Timestamps");

    RecordTimestamp(timestamp);
}

void ICommandList::BeginConditionalDispatch(const ConditionalPredicate& predicate)
{
    constexpr size_t predicate_size = sizeof(uint32_t);
    RequireKernelQueue("Conditional dispatches");
    RequireRange(predicate.buffer, predicate.offset, predicate_size);
    if (predicate.offset % predicate_size != 0)
        throw ArgumentError(
            "A dispatch predicate starts on a multiple of {} bytes, not at byte {}",
            predicate_size,
            predicate.offset
        );
    if (m_is_conditional)
        throw ArgumentError("Conditional dispatches cannot nest in one command list");

    RecordConditionBegin(predicate);
    m_is_conditional = true;
}

void ICommandList::EndConditionalDispatch()
{
    if (!m_is_conditional)
        throw ArgumentError("Ending a conditional dispatch needs one to have begun");

    RecordConditionEnd();
    m_is_conditional = false;
}

void ICommandList::RequireUngated(const char* command) const
{
    if (m_is_conditional)
        throw UnsupportedError("{} cannot be recorded inside a conditional dispatch", command);
}

void ICommandList::RequireKernelQueue(const char* command) const
{
    if (m_kind == QueueKind::Copy)
        throw UnsupportedError("{} need a compute or graphics queue, not a copy queue", command);
}

void ICommandList::RequireGraphicsQueue(const char* command) const
{
    if (m_kind != QueueKind::Graphics)
        throw UnsupportedError("{} needs a graphics queue", command);
}

void ICommandList::RequireClosable() const
{
    if (m_is_conditional)
        throw ArgumentError("Closing a command list needs its conditional dispatch to end");
}

}  // namespace chrono_compute
