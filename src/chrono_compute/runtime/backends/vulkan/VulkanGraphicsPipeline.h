// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <memory>
#include <string>

#include "chrono_compute/runtime/backends/IGraphicsPipeline.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanContext.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanHandle.h"

namespace chrono_compute {

class VulkanGraphicsPipeline : public IGraphicsPipeline {
  public:
    static constexpr VkShaderStageFlags stages =
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

    VulkanGraphicsPipeline(
        std::shared_ptr<const VulkanContext> context,
        const GraphicsPipelineDesc& desc
    );

    const std::string& GetName() const override;
    size_t GetParameterSize() const override;
    TextureFormat GetTargetFormat() const override;
    VkPipelineLayout GetLayout() const;
    VkPipeline GetPipeline() const;

  private:
    std::shared_ptr<const VulkanContext> m_context;

    std::string m_name;
    size_t m_parameter_size;
    TextureFormat m_target_format;

    VulkanHandle<VkPipelineLayout> m_layout;
    VulkanHandle<VkPipeline> m_pipeline;
};

}  // namespace chrono_compute
