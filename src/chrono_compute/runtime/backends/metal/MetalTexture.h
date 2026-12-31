// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <memory>

#include "chrono_compute/runtime/backends/ITexture.h"
#include "chrono_compute/runtime/backends/metal/MetalContext.h"

namespace chrono_compute {

MTL::PixelFormat DescribeMetalFormat(TextureFormat format);

struct MetalRegionCopy {
    const MTL::Buffer& buffer;
    size_t offset;
    TextureRegion region;
};

class MetalTexture : public ITexture {
  public:
    MetalTexture(std::shared_ptr<const MetalContext> context, const TextureDesc& desc);
    ~MetalTexture() override;

    MetalTexture(const MetalTexture&) = delete;
    MetalTexture& operator=(const MetalTexture&) = delete;

    const TextureDesc& GetDesc() const override;
    bool CanFilterLinearly() const override;

    MTL::Texture& GetHandle() const;

    void EncodeWrite(MTL4::ComputeCommandEncoder& encoder, const MetalRegionCopy& copy) const;
    void EncodeRead(MTL4::ComputeCommandEncoder& encoder, const MetalRegionCopy& copy) const;

  private:
    std::shared_ptr<const MetalContext> m_context;
    TextureDesc m_desc;
    NS::SharedPtr<MTL::Texture> m_handle;
};

}  // namespace chrono_compute
