// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/metal/MetalCommandList.h"

#include <utility>
#include <variant>

#include "ConditionalDispatch_kernels.h"
#include "chrono_compute/runtime/backends/metal/MetalTexture.h"

namespace chrono_compute {

namespace {

const MTL::Buffer& FindHandle(const IBuffer& buffer)
{
    return static_cast<const MetalBuffer&>(buffer).GetHandle();
}

const MetalTexture& ToMetal(const ITexture& texture)
{
    return static_cast<const MetalTexture&>(texture);
}

}  // namespace

MetalCommandList::MetalCommandList(
    std::shared_ptr<const MetalContext> context,
    std::shared_ptr<MetalInternalKernel> gate_kernel,
    QueueKind kind
)
    : ICommandList(kind),
      m_context(std::move(context)),
      m_gate_kernel(std::move(gate_kernel))
{
}

bool MetalCommandList::IsEmpty() const
{
    return m_is_empty;
}

void MetalCommandList::BeginLabel(const char* name)
{
    m_steps.push_back(MetalLabelBegin{name});
}

void MetalCommandList::EndLabel()
{
    m_steps.push_back(MetalLabelEnd{});
}

void MetalCommandList::Add(MetalStep step)
{
    m_is_empty = false;
    m_steps.push_back(std::move(step));
}

MetalLaunch MetalCommandList::PrepareLaunch(const KernelDispatch& dispatch)
{
    const auto& kernel = static_cast<const MetalKernel&>(dispatch.kernel);
    const size_t parameters = ReserveParameters(kernel.GetParameters().GetPackedSize());
    kernel.GetParameters().Pack(dispatch.parameters, m_parameters.data() + parameters);
    return {kernel, dispatch.group_count, parameters, std::nullopt, std::nullopt, dispatch.order};
}

MetalDraw MetalCommandList::PrepareDraw(const MetalRenderPipeline& pipeline, const void* parameters)
{
    const size_t packed = ReserveParameters(pipeline.GetPackedSize());
    pipeline.PackParameters(parameters, m_parameters.data() + packed);
    return {pipeline, packed, 0, std::nullopt};
}

void MetalCommandList::Keep(std::shared_ptr<const void> resource)
{
    m_kept_resources.push_back(std::move(resource));
}

void MetalCommandList::Record(const BufferCopy& copy)
{
    m_is_empty = false;
    if (copy.size == 0)
        return;

    Add(MetalCopy{
        FindHandle(copy.source),
        copy.source_offset,
        FindHandle(copy.target),
        copy.target_offset,
        copy.size
    });
}

void MetalCommandList::Record(const BufferToTextureCopy& copy)
{
    Add(MetalTextureWrite{
        ToMetal(copy.target), {{FindHandle(copy.source), copy.source_offset, copy.region}}
    });
}

void MetalCommandList::Record(const TextureToBufferCopy& copy)
{
    Add(MetalTextureRead{
        ToMetal(copy.source), {FindHandle(copy.target), copy.target_offset, copy.region}
    });
}

void MetalCommandList::Record(const TextureToTextureCopy& copy)
{
    Add(MetalTextureCopy{ToMetal(copy.source).GetHandle(), ToMetal(copy.target).GetHandle()});
}

void MetalCommandList::RecordClear(ITexture& texture)
{
    const TextureDesc& desc = texture.GetDesc();
    const auto zeros = std::make_shared<const MetalBuffer>(
        m_context, BufferDesc{MeasureLevel(desc, 0), MemoryType::DeviceLocal}
    );
    Keep(zeros);
    Add(MetalZeroFill{zeros->GetHandle()});

    MetalTextureWrite write = {ToMetal(texture), {}};
    for (uint32_t level = 0; level < desc.mip_count; ++level)
        write.copies.push_back({zeros->GetHandle(), 0, DescribeLevelRegion(desc, level)});
    Add(std::move(write));
}

void MetalCommandList::Record(const KernelDispatch& dispatch)
{
    m_is_empty = false;
    const auto& [group_x, group_y, group_z] = dispatch.group_count;
    if (group_x == 0 || group_y == 0 || group_z == 0)
        return;

    MetalLaunch launch = PrepareLaunch(dispatch);
    if (const std::optional<IndirectGroupCount>& group_count = dispatch.indirect_group_count)
        launch.indirect_group_count = group_count->buffer.GetDeviceAddress() + group_count->offset;
    else if (m_open_gate)
    {
        launch.gated_dispatch = m_requested_groups.size();
        m_requested_groups.push_back(dispatch.group_count);
    }
    Add(launch);
}

void MetalCommandList::Record(const RenderPass& pass)
{
    MetalRenderPass recorded = {ToMetal(pass.target).GetHandle(), pass.clear_color, {}};
    for (const chrono_compute::Draw& draw : pass.draws)
    {
        const auto& pipeline = static_cast<const MetalGraphicsPipeline&>(draw.pipeline);
        MetalDraw prepared = PrepareDraw(pipeline.GetPipeline(), draw.parameters);
        prepared.vertex_count = draw.vertex_count;
        prepared.scissor = draw.scissor;
        recorded.draws.push_back(prepared);
    }
    Add(std::move(recorded));
}

void MetalCommandList::RecordTimestamp(ITimestamp& timestamp)
{
    Add(MetalTimeRecord{static_cast<MetalTimestamp&>(timestamp)});
}

void MetalCommandList::RecordConditionBegin(const ConditionalPredicate& predicate)
{
    const MetalKernel& kernel = m_gate_kernel->Get();
    const uint64_t address = predicate.buffer.GetDeviceAddress() + predicate.offset;
    const size_t parameters = ReserveParameters(kernel.GetParameters().GetPackedSize());

    m_open_gate = m_steps.size();
    Add(MetalGate{kernel, address, m_requested_groups.size(), 0, parameters});
}

void MetalCommandList::RecordConditionEnd()
{
    MetalGate& gate = std::get<MetalGate>(m_steps[*m_open_gate]);
    gate.dispatch_count = m_requested_groups.size() - gate.first_dispatch;
    m_open_gate.reset();
}

size_t MetalCommandList::ReserveParameters(size_t size)
{
    const size_t offset = m_parameters.size();
    m_parameters.resize(offset + size);
    return offset;
}

void MetalCommandList::Prepare()
{
    RequireClosable();
    std::call_once(m_prepared, [this] { CreateArguments(); });
}

void MetalCommandList::CreateArguments()
{
    const size_t group_bytes = m_requested_groups.size() * sizeof(m_requested_groups[0]);
    m_arguments.emplace(
        m_context, BufferDesc{m_parameters.size() + 2 * group_bytes, MemoryType::Upload}
    );

    const MetalArguments arguments = LocateArguments();
    for (const MetalStep& step : m_steps)
    {
        const auto* gate = std::get_if<MetalGate>(&step);
        if (!gate)
            continue;

        const metal::ApplyPredicateParameters parameters = {
            {gate->predicate},
            {arguments.LocateRequestedGroups(gate->first_dispatch)},
            {arguments.LocateGatedGroups(gate->first_dispatch)}
        };
        gate->kernel.GetParameters().Pack(&parameters, m_parameters.data() + gate->parameters);
    }

    m_arguments->Write(0, m_parameters.data(), m_parameters.size());
    m_arguments->Write(m_parameters.size(), m_requested_groups.data(), group_bytes);
}

MetalArguments MetalCommandList::LocateArguments() const
{
    const uint64_t parameters = m_arguments->GetDeviceAddress();
    const uint64_t requested_groups = parameters + m_parameters.size();
    const size_t group_bytes = m_requested_groups.size() * sizeof(m_requested_groups[0]);
    return {parameters, requested_groups, requested_groups + group_bytes};
}

void MetalCommandList::Encode(MTL4::CommandBuffer& commands, const MetalBindings& bindings) const
{
    MetalStepEncoder encoder(commands, bindings, LocateArguments());
    for (const MetalStep& step : m_steps)
        encoder.Encode(step);
    encoder.Finish();
}

void MetalCommandList::MarkSubmitted(const MetalFence& fence, uint64_t value) const
{
    for (const MetalStep& step : m_steps)
    {
        if (const auto* record = std::get_if<MetalTimeRecord>(&step))
            record->timestamp.MarkSubmitted(fence, value);
    }
}

}  // namespace chrono_compute
