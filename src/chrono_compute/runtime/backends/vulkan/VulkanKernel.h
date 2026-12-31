// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <memory>
#include <string>

#include "chrono_compute/runtime/backends/IKernel.h"
#include "chrono_compute/runtime/backends/KernelCode.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanContext.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanHandle.h"

namespace chrono_compute {

class VulkanKernel : public IKernel {
  public:
    VulkanKernel(std::shared_ptr<const VulkanContext> context, const KernelCode& code);

    const std::string& GetName() const override;
    size_t GetParameterSize() const override;
    VkPipelineLayout GetLayout() const;
    VkPipeline GetPipeline() const;

  private:
    std::shared_ptr<const VulkanContext> m_context;

    std::string m_name;
    size_t m_parameter_size;

    VulkanHandle<VkPipelineLayout> m_layout;
    VulkanHandle<VkPipeline> m_pipeline;
};

}  // namespace chrono_compute
