// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>

#include "chrono_compute/runtime/backends/KernelCode.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanContext.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanHandle.h"
#include "chrono_compute/runtime/core/ContentHash.h"

namespace chrono_compute {

class VulkanShader {
  public:
    VulkanShader(VkDevice device, const KernelCode& code, VkShaderStageFlagBits stage);
    VulkanShader(const VulkanShader&) = delete;
    VulkanShader& operator=(const VulkanShader&) = delete;

    const VkPipelineShaderStageCreateInfo& GetStage() const;

  private:
    struct SpecializationValues {
        uint64_t kernel_hash;
        uint32_t texture_paths;
    };

    static const VkSpecializationMapEntry specialization_entries[2];

    VulkanHandle<VkShaderModule> m_module;
    SpecializationValues m_values;
    VkSpecializationInfo m_specialization;
    VkPipelineShaderStageCreateInfo m_stage;
};

struct VulkanPipelineDesc {
    const char* name;
    ContentHash code_hash;
    std::function<VkPipeline(VkPipelineCache)> create;
};

VulkanHandle<VkPipelineLayout> CreatePipelineLayout(
    const VulkanContext& context,
    const KernelCode& code,
    VkShaderStageFlags stages
);
VulkanHandle<VkPipeline> CreatePipeline(
    const VulkanContext& context,
    const VulkanPipelineDesc& desc
);

}  // namespace chrono_compute
