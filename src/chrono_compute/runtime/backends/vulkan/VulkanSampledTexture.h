// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>

#include "chrono_compute/runtime/backends/ISampledTexture.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanContext.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanHandle.h"

namespace chrono_compute {

using VulkanSampler = VulkanHandle<VkSampler>;

class VulkanSampledTexture : public ISampledTexture {
  public:
    VulkanSampledTexture(
        const VulkanContext& context,
        const ITexture& texture,
        const SamplerDesc& desc,
        std::shared_ptr<const VulkanSampler> sampler
    );

    const SamplerDesc& GetSamplerDesc() const override;
    uint64_t GetHandle() const override;

  private:
    SamplerDesc m_desc;
    std::shared_ptr<const VulkanSampler> m_sampler;
    VulkanHandle<uint32_t> m_descriptor;
};

class VulkanSamplerCache {
  public:
    explicit VulkanSamplerCache(std::shared_ptr<const VulkanContext> context);

    std::shared_ptr<const VulkanSampler> FindSampler(const SamplerDesc& desc);

  private:
    std::shared_ptr<const VulkanContext> m_context;
    std::mutex m_mutex;
    std::map<SamplerDesc, std::weak_ptr<const VulkanSampler>> m_samplers;
};

}  // namespace chrono_compute
