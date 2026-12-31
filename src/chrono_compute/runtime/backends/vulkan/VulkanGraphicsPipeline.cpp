// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/vulkan/VulkanGraphicsPipeline.h"

#include <iterator>
#include <utility>

#include "chrono_compute/runtime/backends/vulkan/VulkanShader.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanTexture.h"

namespace chrono_compute {

namespace {

VkPipelineColorBlendAttachmentState DescribeBlending(BlendMode mode)
{
    VkPipelineColorBlendAttachmentState blending = {};
    blending.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                              VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    switch (mode)
    {
    case BlendMode::Opaque:
        return blending;
    case BlendMode::Alpha:
        blending.blendEnable = VK_TRUE;
        blending.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        blending.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        blending.colorBlendOp = VK_BLEND_OP_ADD;
        blending.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        blending.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        blending.alphaBlendOp = VK_BLEND_OP_ADD;
        return blending;
    }
    throw ArgumentError("Unknown blend mode {}", static_cast<int>(mode));
}

VkPipeline CreateGraphicsPipeline(
    VkDevice device,
    const GraphicsPipelineDesc& desc,
    VkPipelineLayout layout,
    VkPipelineCache cache
)
{
    const VulkanShader vertex(device, desc.vertex, VK_SHADER_STAGE_VERTEX_BIT);
    const VulkanShader fragment(device, desc.fragment, VK_SHADER_STAGE_FRAGMENT_BIT);
    const VkPipelineShaderStageCreateInfo stages[] = {vertex.GetStage(), fragment.GetStage()};

    VkPipelineVertexInputStateCreateInfo vertex_input = {};
    vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

    VkPipelineInputAssemblyStateCreateInfo assembly = {};
    assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo viewport = {};
    viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewport.viewportCount = 1;
    viewport.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rasterization = {};
    rasterization.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rasterization.polygonMode = VK_POLYGON_MODE_FILL;
    rasterization.cullMode = VK_CULL_MODE_NONE;
    rasterization.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo multisampling = {};
    multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    const VkPipelineColorBlendAttachmentState blending = DescribeBlending(desc.blend_mode);
    VkPipelineColorBlendStateCreateInfo blend_state = {};
    blend_state.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    blend_state.attachmentCount = 1;
    blend_state.pAttachments = &blending;

    const VkDynamicState dynamic_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic = {};
    dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic.dynamicStateCount = static_cast<uint32_t>(std::size(dynamic_states));
    dynamic.pDynamicStates = dynamic_states;

    const VkFormat target_format = DescribeVulkanFormat(desc.target_format);
    VkPipelineRenderingCreateInfo rendering = {};
    rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachmentFormats = &target_format;

    VkGraphicsPipelineCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    info.pNext = &rendering;
    info.stageCount = static_cast<uint32_t>(std::size(stages));
    info.pStages = stages;
    info.pVertexInputState = &vertex_input;
    info.pInputAssemblyState = &assembly;
    info.pViewportState = &viewport;
    info.pRasterizationState = &rasterization;
    info.pMultisampleState = &multisampling;
    info.pColorBlendState = &blend_state;
    info.pDynamicState = &dynamic;
    info.layout = layout;

    VkPipeline pipeline = VK_NULL_HANDLE;
    Check(
        vkCreateGraphicsPipelines(device, cache, 1, &info, nullptr, &pipeline),
        "Creating a graphics pipeline"
    );
    return pipeline;
}

ContentHash HashDesc(const GraphicsPipelineDesc& desc)
{
    ContentHash hash;
    hash.Append(&desc.vertex.hash, sizeof(desc.vertex.hash));
    hash.Append(&desc.fragment.hash, sizeof(desc.fragment.hash));
    hash.Append(&desc.target_format, sizeof(desc.target_format));
    hash.Append(&desc.blend_mode, sizeof(desc.blend_mode));
    return hash;
}

}  // namespace

VulkanGraphicsPipeline::VulkanGraphicsPipeline(
    std::shared_ptr<const VulkanContext> context,
    const GraphicsPipelineDesc& desc
)
    : m_context(std::move(context)),
      m_name(RequireMatchingShaders(desc).fragment.name),
      m_parameter_size(desc.fragment.parameter_size),
      m_target_format(desc.target_format),
      m_layout(CreatePipelineLayout(*m_context, desc.fragment, stages)),
      m_pipeline(CreatePipeline(
          *m_context,
          {desc.fragment.name, HashDesc(desc), [&](VkPipelineCache cache) {
               return CreateGraphicsPipeline(m_context->GetDevice(), desc, m_layout.Get(), cache);
           }}
      ))
{
}

const std::string& VulkanGraphicsPipeline::GetName() const
{
    return m_name;
}

size_t VulkanGraphicsPipeline::GetParameterSize() const
{
    return m_parameter_size;
}

TextureFormat VulkanGraphicsPipeline::GetTargetFormat() const
{
    return m_target_format;
}

VkPipelineLayout VulkanGraphicsPipeline::GetLayout() const
{
    return m_layout.Get();
}

VkPipeline VulkanGraphicsPipeline::GetPipeline() const
{
    return m_pipeline.Get();
}

}  // namespace chrono_compute
