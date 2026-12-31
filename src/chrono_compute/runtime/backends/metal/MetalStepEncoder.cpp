// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/metal/MetalStepEncoder.h"

#include <array>
#include <variant>

namespace chrono_compute {

namespace {

constexpr MTL::Stages every_command =
    MTL::StageDispatch | MTL::StageBlit | MTL::StageAccelerationStructure;

void BeginLabel(MTL4::ComputeCommandEncoder& encoder, const std::string& name)
{
    encoder.pushDebugGroup(NS::String::string(name.c_str(), NS::UTF8StringEncoding));
}

NS::SharedPtr<MTL4::RenderPassDescriptor> DescribePass(const MetalRenderPass& pass)
{
    auto desc = NS::TransferPtr(MTL4::RenderPassDescriptor::alloc()->init());
    MTL::RenderPassColorAttachmentDescriptor* const color = desc->colorAttachments()->object(0);
    color->setTexture(&pass.target);
    color->setStoreAction(MTL::StoreActionStore);
    if (!pass.clear_color)
    {
        color->setLoadAction(MTL::LoadActionLoad);
        return desc;
    }

    const auto& [red, green, blue, alpha] = *pass.clear_color;
    color->setLoadAction(MTL::LoadActionClear);
    color->setClearColor(MTL::ClearColor(red, green, blue, alpha));
    return desc;
}

}  // namespace

uint64_t MetalArguments::LocateRequestedGroups(size_t dispatch) const
{
    return requested_groups + dispatch * sizeof(std::array<uint32_t, 3>);
}

uint64_t MetalArguments::LocateGatedGroups(size_t dispatch) const
{
    return gated_groups + dispatch * sizeof(std::array<uint32_t, 3>);
}

MetalStepEncoder::MetalStepEncoder(
    MTL4::CommandBuffer& commands,
    const MetalBindings& bindings,
    const MetalArguments& arguments
)
    : m_commands(commands),
      m_bindings(bindings),
      m_arguments(arguments)
{
    OpenEncoder();
}

void MetalStepEncoder::Encode(const MetalStep& step)
{
    std::visit([this](const auto& chosen) { Encode(chosen); }, step);
}

void MetalStepEncoder::Finish()
{
    CloseEncoder();
}

void MetalStepEncoder::Encode(const MetalCopy& copy)
{
    RecordBarrier();
    m_encoder->copyFromBuffer(
        &copy.source, copy.source_offset, &copy.target, copy.target_offset, copy.size
    );
}

void MetalStepEncoder::Encode(const MetalZeroFill& fill)
{
    RecordBarrier();
    m_encoder->fillBuffer(&fill.target, NS::Range(0, fill.target.length()), 0);
}

void MetalStepEncoder::Encode(const MetalTextureWrite& write)
{
    RecordBarrier();
    for (const MetalRegionCopy& copy : write.copies)
        write.target.EncodeWrite(*m_encoder, copy);
}

void MetalStepEncoder::Encode(const MetalTextureRead& read)
{
    RecordBarrier();
    read.source.EncodeRead(*m_encoder, read.copy);
}

void MetalStepEncoder::Encode(const MetalTextureCopy& copy)
{
    RecordBarrier();
    m_encoder->copyFromTexture(&copy.source, &copy.target);
}

void MetalStepEncoder::Encode(const MetalLaunch& launch)
{
    const bool joins_previous =
        launch.order == DispatchOrder::WithPrevious && !launch.indirect_group_count;
    if (!joins_previous)
        RecordBarrier();
    Dispatch(launch);
}

void MetalStepEncoder::Encode(const MetalGate& gate)
{
    if (gate.dispatch_count == 0)
        return;

    RecordBarrier();
    BindKernel(gate.kernel, gate.parameters);
    m_encoder->dispatchThreadgroups(
        MTL::Size(gate.dispatch_count, 1, 1), gate.kernel.GetBlockShape()
    );
}

void MetalStepEncoder::Encode(const MetalRenderPass& pass)
{
    CloseEncoder();

    constexpr MTL::Stages drawing = MTL::StageVertex | MTL::StageFragment;
    MTL4::RenderCommandEncoder* const encoder =
        m_commands.renderCommandEncoder(DescribePass(pass).get());
    encoder->barrierAfterQueueStages(MTL::StageAll, drawing, MTL4::VisibilityOptionDevice);

    const PixelRect bounds = {
        0,
        0,
        static_cast<uint32_t>(pass.target.width()),
        static_cast<uint32_t>(pass.target.height())
    };
    for (const MetalDraw& draw : pass.draws)
        Draw(*encoder, draw, bounds);
    encoder->endEncoding();

    OpenEncoder();
}

void MetalStepEncoder::Encode(const MetalStructureBuilds& step)
{
    if (!step.preparations.empty())
        RecordBarrier();
    for (const MetalLaunch& preparation : step.preparations)
        Dispatch(preparation);

    RecordBarrier();
    for (const MetalStructureBuild& build : step.builds)
        Build(build);
}

void MetalStepEncoder::Encode(const MetalStructureCopy& copy)
{
    RecordBarrier();
    if (copy.mode == AccelerationStructureCopyMode::Compact)
        m_encoder->copyAndCompactAccelerationStructure(&copy.source, &copy.target);
    else
        m_encoder->copyAccelerationStructure(&copy.source, &copy.target);
}

void MetalStepEncoder::Encode(const MetalCompactedSizeWrite& write)
{
    RecordBarrier();
    m_encoder->writeCompactedAccelerationStructureSize(&write.source, write.target);
}

void MetalStepEncoder::Encode(const MetalTimeRecord& record)
{
    RecordBarrier();
    record.timestamp.Record(*m_encoder);
}

void MetalStepEncoder::Encode(const MetalLabelBegin& label)
{
    BeginLabel(*m_encoder, label.name);
    m_open_labels.push_back(label.name);
}

void MetalStepEncoder::Encode(const MetalLabelEnd&)
{
    m_encoder->popDebugGroup();
    m_open_labels.pop_back();
}

void MetalStepEncoder::OpenEncoder()
{
    m_encoder = m_commands.computeCommandEncoder();
    m_encoder->barrierAfterQueueStages(MTL::StageAll, every_command, MTL4::VisibilityOptionDevice);
    for (const std::string& label : m_open_labels)
        BeginLabel(*m_encoder, label);
}

void MetalStepEncoder::CloseEncoder()
{
    for (size_t label = 0; label < m_open_labels.size(); ++label)
        m_encoder->popDebugGroup();
    m_encoder->endEncoding();
}

void MetalStepEncoder::RecordBarrier()
{
    m_encoder->barrierAfterEncoderStages(
        every_command, every_command, MTL4::VisibilityOptionDevice
    );
}

void MetalStepEncoder::BindKernel(const MetalKernel& kernel, size_t parameters)
{
    MTL4::ArgumentTable* const table = m_bindings.kernel.get();
    kernel.GetParameters().Bind(*table, m_arguments.parameters + parameters);
    m_encoder->setComputePipelineState(&kernel.GetPipeline());
    m_encoder->setArgumentTable(table);
}

void MetalStepEncoder::Dispatch(const MetalLaunch& launch)
{
    BindKernel(launch.kernel, launch.parameters);
    const MTL::Size block_shape = launch.kernel.GetBlockShape();
    if (launch.indirect_group_count)
    {
        m_encoder->dispatchThreadgroups(*launch.indirect_group_count, block_shape);
        return;
    }
    if (launch.gated_dispatch)
    {
        m_encoder->dispatchThreadgroups(
            m_arguments.LocateGatedGroups(*launch.gated_dispatch), block_shape
        );
        return;
    }

    const auto& [group_x, group_y, group_z] = launch.group_count;
    m_encoder->dispatchThreadgroups(MTL::Size(group_x, group_y, group_z), block_shape);
}

void MetalStepEncoder::Build(const MetalStructureBuild& build)
{
    if (build.mode == AccelerationStructureBuildMode::Update)
        m_encoder->refitAccelerationStructure(
            &build.target, build.inputs.get(), &build.target, build.scratch
        );
    else
        m_encoder->buildAccelerationStructure(&build.target, build.inputs.get(), build.scratch);
}

void MetalStepEncoder::Draw(
    MTL4::RenderCommandEncoder& encoder,
    const MetalDraw& draw,
    const PixelRect& bounds
)
{
    if (draw.vertex_count == 0)
        return;

    const PixelRect& scissor = draw.scissor ? *draw.scissor : bounds;
    encoder.setScissorRect({scissor.x, scissor.y, scissor.width, scissor.height});
    draw.pipeline.Bind(encoder, m_bindings, m_arguments.parameters + draw.parameters);
    encoder.drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0), draw.vertex_count);
}

}  // namespace chrono_compute
