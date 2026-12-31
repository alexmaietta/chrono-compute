// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/metal/MetalTextureHandles.h"

#include <utility>

#include "chrono_compute/runtime/backends/metal/MetalTexture.h"
#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

namespace {

MTL::SamplerMinMagFilter DescribeFilter(TextureFilterMode mode)
{
    return mode == TextureFilterMode::Linear ? MTL::SamplerMinMagFilterLinear
                                             : MTL::SamplerMinMagFilterNearest;
}

MTL::SamplerAddressMode DescribeAddressMode(TextureAddressMode mode)
{
    switch (mode)
    {
    case TextureAddressMode::Wrap:
        return MTL::SamplerAddressModeRepeat;
    case TextureAddressMode::Clamp:
        return MTL::SamplerAddressModeClampToEdge;
    case TextureAddressMode::Mirror:
        return MTL::SamplerAddressModeMirrorRepeat;
    case TextureAddressMode::Border:
        return MTL::SamplerAddressModeClampToBorderColor;
    }
    throw ArgumentError("Unknown texture address mode {}", static_cast<int>(mode));
}

NS::SharedPtr<MTL::SamplerState> CreateSampler(
    const MetalContext& context,
    const TextureDesc& texture,
    const SamplerDesc& desc
)
{
    const MetalPool pool;
    const bool is_line = texture.dimension == TextureDimension::Texture1D;
    const auto info = NS::TransferPtr(MTL::SamplerDescriptor::alloc()->init());
    info->setMinFilter(DescribeFilter(desc.filter_mode));
    info->setMagFilter(DescribeFilter(desc.filter_mode));
    info->setMipFilter(
        desc.mip_filter_mode == TextureFilterMode::Linear ? MTL::SamplerMipFilterLinear
                                                          : MTL::SamplerMipFilterNearest
    );
    info->setSAddressMode(DescribeAddressMode(desc.address_modes[0]));
    info->setTAddressMode(
        is_line ? MTL::SamplerAddressModeClampToEdge : DescribeAddressMode(desc.address_modes[1])
    );
    info->setRAddressMode(DescribeAddressMode(desc.address_modes[2]));
    info->setBorderColor(MTL::SamplerBorderColorTransparentBlack);
    info->setSupportArgumentBuffers(true);

    auto sampler = NS::TransferPtr(context.GetDevice().newSamplerState(info.get()));
    if (!sampler)
        throw DriverError("Creating a sampler on {} failed", context.GetAlias());
    return sampler;
}

const MTL::Texture& FindHandle(const ITexture& texture)
{
    return static_cast<const MetalTexture&>(texture).GetHandle();
}

MTL::PixelFormat DescribeStorageFormat(TextureFormat format)
{
    switch (DescribeTexelBlock(format).size)
    {
    case 1:
        return MTL::PixelFormatR8Uint;
    case 2:
        return MTL::PixelFormatR16Uint;
    case 4:
        return MTL::PixelFormatR32Uint;
    case 8:
        return MTL::PixelFormatRGBA16Uint;
    default:
        return MTL::PixelFormatRGBA32Uint;
    }
}

std::vector<NS::SharedPtr<MTL::Texture>> CreateLevelViews(const ITexture& texture)
{
    const TextureDesc& desc = texture.GetDesc();
    if (!HasUsage(desc.usage, TextureUsage::Storage))
        throw ArgumentError("Kernels write only textures chrono_compute made with storage usage");

    const MetalPool pool;
    MTL::Texture& handle = static_cast<const MetalTexture&>(texture).GetHandle();
    const MTL::TextureType type = desc.dimension == TextureDimension::TextureCube
                                      ? MTL::TextureType2DArray
                                      : handle.textureType();

    std::vector<NS::SharedPtr<MTL::Texture>> levels;
    for (uint32_t level = 0; level < desc.mip_count; ++level)
    {
        levels.push_back(
            NS::TransferPtr(handle.newTextureView(
                DescribeStorageFormat(desc.format),
                type,
                NS::Range(level, 1),
                NS::Range(0, desc.layer_count)
            ))
        );
        if (!levels.back())
            throw DriverError("Creating a view of texture level {} failed", level);
    }
    return levels;
}

}  // namespace

MetalSampledTexture::MetalSampledTexture(
    std::shared_ptr<const MetalContext> context,
    const ITexture& texture,
    const SamplerDesc& desc
)
    : m_desc(desc),
      m_sampler(CreateSampler(*context, texture.GetDesc(), desc)),
      m_entry(std::move(context), {2 * sizeof(MTL::ResourceID), MemoryType::Upload})
{
    const MTL::ResourceID entry[] = {
        FindHandle(texture).gpuResourceID(), m_sampler->gpuResourceID()
    };
    m_entry.Write(0, entry, sizeof(entry));
}

const SamplerDesc& MetalSampledTexture::GetSamplerDesc() const
{
    return m_desc;
}

uint64_t MetalSampledTexture::GetHandle() const
{
    return m_entry.GetDeviceAddress();
}

MetalStorageTexture::MetalStorageTexture(
    std::shared_ptr<const MetalContext> context,
    const ITexture& texture
)
    : m_levels(CreateLevelViews(texture)),
      m_entries(std::move(context), {m_levels.size() * sizeof(MTL::ResourceID), MemoryType::Upload})
{
    std::vector<MTL::ResourceID> entries;
    for (const NS::SharedPtr<MTL::Texture>& level : m_levels)
        entries.push_back(level->gpuResourceID());
    m_entries.Write(0, entries.data(), entries.size() * sizeof(MTL::ResourceID));
}

uint64_t MetalStorageTexture::GetFirstLevelHandle() const
{
    return m_entries.GetDeviceAddress();
}

}  // namespace chrono_compute
