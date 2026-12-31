// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "chrono_compute/runtime/backends/ISampledTexture.h"
#include "chrono_compute/runtime/backends/IStorageTexture.h"
#include "chrono_compute/runtime/backends/metal/MetalBuffer.h"
#include "chrono_compute/runtime/backends/metal/MetalContext.h"

namespace chrono_compute {

class MetalSampledTexture : public ISampledTexture {
  public:
    MetalSampledTexture(
        std::shared_ptr<const MetalContext> context,
        const ITexture& texture,
        const SamplerDesc& desc
    );

    const SamplerDesc& GetSamplerDesc() const override;
    uint64_t GetHandle() const override;

  private:
    SamplerDesc m_desc;
    NS::SharedPtr<MTL::SamplerState> m_sampler;
    MetalBuffer m_entry;
};

class MetalStorageTexture : public IStorageTexture {
  public:
    MetalStorageTexture(std::shared_ptr<const MetalContext> context, const ITexture& texture);

    uint64_t GetFirstLevelHandle() const override;

  private:
    std::vector<NS::SharedPtr<MTL::Texture>> m_levels;
    MetalBuffer m_entries;
};

}  // namespace chrono_compute
