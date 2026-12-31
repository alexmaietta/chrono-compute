// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/vulkan/VulkanKernel.h"

#include <utility>

#include "chrono_compute/runtime/backends/vulkan/VulkanShader.h"

namespace chrono_compute {

namespace {

VulkanHandle<VkPipeline> CreateComputePipeline(
    const VulkanContext& context,
    const KernelCode& code,
    VkPipelineLayout layout
)
{
    const auto create = [&](VkPipelineCache cache) {
        const VkDevice device = context.GetDevice();
        const VulkanShader shader(device, code, VK_SHADER_STAGE_COMPUTE_BIT);

        VkComputePipelineCreateInfo info = {};
        info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        info.stage = shader.GetStage();
        info.layout = layout;

        VkPipeline pipeline = VK_NULL_HANDLE;
        Check(
            vkCreateComputePipelines(device, cache, 1, &info, nullptr, &pipeline),
            "Creating a compute pipeline"
        );
        return pipeline;
    };

    ContentHash hash;
    hash.Append(&code.hash, sizeof(code.hash));
    return CreatePipeline(context, {code.name, hash, create});
}

}  // namespace

VulkanKernel::VulkanKernel(std::shared_ptr<const VulkanContext> context, const KernelCode& code)
    : m_context(std::move(context)),
      m_name(code.name),
      m_parameter_size(code.parameter_size),
      m_layout(CreatePipelineLayout(*m_context, code, VK_SHADER_STAGE_COMPUTE_BIT)),
      m_pipeline(CreateComputePipeline(*m_context, code, m_layout.Get()))
{
}

const std::string& VulkanKernel::GetName() const
{
    return m_name;
}

size_t VulkanKernel::GetParameterSize() const
{
    return m_parameter_size;
}

VkPipelineLayout VulkanKernel::GetLayout() const
{
    return m_layout.Get();
}

VkPipeline VulkanKernel::GetPipeline() const
{
    return m_pipeline.Get();
}

}  // namespace chrono_compute
