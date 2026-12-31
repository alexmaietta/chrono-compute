// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/metal/MetalGraphicsPipeline.h"

#include "chrono_compute/runtime/backends/metal/MetalTexture.h"
#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

namespace {

void DescribeTarget(
    MTL4::RenderPipelineColorAttachmentDescriptor& target,
    const MetalRenderPipelineDesc& desc
)
{
    target.setPixelFormat(desc.target_format);
    if (desc.blend_mode == BlendMode::Opaque)
        return;

    target.setBlendingState(MTL4::BlendStateEnabled);
    target.setRgbBlendOperation(MTL::BlendOperationAdd);
    target.setSourceRGBBlendFactor(MTL::BlendFactorSourceAlpha);
    target.setDestinationRGBBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
    target.setAlphaBlendOperation(MTL::BlendOperationAdd);
    target.setSourceAlphaBlendFactor(MTL::BlendFactorOne);
    target.setDestinationAlphaBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
}

NS::SharedPtr<MTL::RenderPipelineState> CreatePipeline(
    const MetalContext& context,
    const MetalRenderPipelineDesc& desc
)
{
    const MetalPool pool;
    const auto info = NS::TransferPtr(MTL4::RenderPipelineDescriptor::alloc()->init());
    info->setLabel(NS::String::string(desc.fragment.name, NS::UTF8StringEncoding));
    info->setVertexFunctionDescriptor(CompileFunction(context, desc.vertex).get());
    info->setFragmentFunctionDescriptor(CompileFunction(context, desc.fragment).get());
    DescribeTarget(*info->colorAttachments()->object(0), desc);

    NS::Error* error = nullptr;
    const MTL4::CompilerTaskOptions* const default_options = nullptr;
    auto pipeline = NS::TransferPtr(
        context.GetCompiler().newRenderPipelineState(info.get(), default_options, &error)
    );
    if (!pipeline)
        throw DriverError(
            "Metal could not make a pipeline for {} and {}, {}",
            desc.vertex.name,
            desc.fragment.name,
            DescribeMetalError(error)
        );
    return pipeline;
}

}  // namespace

MetalRenderPipeline::MetalRenderPipeline(
    const MetalContext& context,
    const MetalRenderPipelineDesc& desc,
    std::optional<uint64_t> index_fault_block
)
    : m_vertex(desc.vertex, index_fault_block),
      m_fragment(desc.fragment, index_fault_block),
      m_pipeline(CreatePipeline(context, desc))
{
}

size_t MetalRenderPipeline::GetPackedSize() const
{
    return m_vertex.GetPackedSize() + m_fragment.GetPackedSize();
}

void MetalRenderPipeline::PackParameters(const void* parameters, std::byte* packed) const
{
    m_vertex.Pack(parameters, packed);
    m_fragment.Pack(parameters, packed + m_vertex.GetPackedSize());
}

void MetalRenderPipeline::Bind(
    MTL4::RenderCommandEncoder& encoder,
    const MetalBindings& bindings,
    uint64_t packed_parameters
) const
{
    m_vertex.Bind(*bindings.vertex.get(), packed_parameters);
    m_fragment.Bind(*bindings.fragment.get(), packed_parameters + m_vertex.GetPackedSize());

    encoder.setRenderPipelineState(m_pipeline.get());
    encoder.setArgumentTable(bindings.vertex.get(), MTL::RenderStageVertex);
    encoder.setArgumentTable(bindings.fragment.get(), MTL::RenderStageFragment);
}

MetalGraphicsPipeline::MetalGraphicsPipeline(
    const MetalContext& context,
    const GraphicsPipelineDesc& desc,
    std::optional<uint64_t> index_fault_block
)
    : m_name(RequireMatchingShaders(desc).fragment.name),
      m_parameter_size(desc.fragment.parameter_size),
      m_target_format(desc.target_format),
      m_pipeline(
          context,
          {desc.vertex, desc.fragment, DescribeMetalFormat(desc.target_format), desc.blend_mode},
          index_fault_block
      )
{
}

const std::string& MetalGraphicsPipeline::GetName() const
{
    return m_name;
}

size_t MetalGraphicsPipeline::GetParameterSize() const
{
    return m_parameter_size;
}

TextureFormat MetalGraphicsPipeline::GetTargetFormat() const
{
    return m_target_format;
}

const MetalRenderPipeline& MetalGraphicsPipeline::GetPipeline() const
{
    return m_pipeline;
}

}  // namespace chrono_compute
