// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/metal/MetalTexture.h"

#include <algorithm>
#include <cstdint>
#include <utility>

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

namespace {

MTL::TextureType DescribeType(const TextureDesc& desc)
{
    switch (desc.dimension)
    {
    case TextureDimension::Texture1D:
    case TextureDimension::Texture2D:
        return desc.layer_count > 1 ? MTL::TextureType2DArray : MTL::TextureType2D;
    case TextureDimension::Texture3D:
        return MTL::TextureType3D;
    case TextureDimension::TextureCube:
        return MTL::TextureTypeCube;
    }
    throw ArgumentError("Unknown texture dimension {}", static_cast<int>(desc.dimension));
}

MTL::TextureUsage DescribeUsage(TextureUsage usage)
{
    MTL::TextureUsage flags = MTL::TextureUsageShaderRead;
    if (HasUsage(usage, TextureUsage::Storage))
        flags |= MTL::TextureUsageShaderWrite | MTL::TextureUsagePixelFormatView;
    if (HasUsage(usage, TextureUsage::RenderTarget))
        flags |= MTL::TextureUsageRenderTarget;
    return flags;
}

void RequireSupported(const MetalContext& context, const TextureDesc& desc)
{
    if (!IsCompressed(desc.format))
        return;
    if (!context.GetDevice().supportsBCTextureCompression())
        throw UnsupportedError("{} can't sample BC compressed textures", context.GetAlias());

    const TextureUsage written = TextureUsage::Storage;
    if (HasUsage(desc.usage, written) || HasUsage(desc.usage, TextureUsage::RenderTarget))
        throw UnsupportedError("{} can't draw or store BC compressed blocks", context.GetAlias());
}

void RequireExtent(const MetalContext& context, const TextureDesc& desc)
{
    constexpr uint32_t largest_side = 16384;
    constexpr uint32_t largest_volume_side = 2048;
    constexpr uint32_t most_layers = 2048;

    const bool is_volume = desc.dimension == TextureDimension::Texture3D;
    const uint32_t side_limit = is_volume ? largest_volume_side : largest_side;
    const bool fits = std::max({desc.width, desc.height, desc.depth}) <= side_limit &&
                      desc.layer_count <= most_layers;
    if (!fits)
        throw UnsupportedError(
            "{} can't make a {}x{}x{} texture with {} layers",
            context.GetAlias(),
            desc.width,
            desc.height,
            desc.depth,
            desc.layer_count
        );
}

NS::SharedPtr<MTL::Texture> CreateTexture(const MetalContext& context, const TextureDesc& desc)
{
    RequireValidDesc(desc);
    RequireSupported(context, desc);
    RequireExtent(context, desc);

    const MetalPool pool;
    const bool is_cube = desc.dimension == TextureDimension::TextureCube;
    const auto info = NS::TransferPtr(MTL::TextureDescriptor::alloc()->init());
    info->setTextureType(DescribeType(desc));
    info->setPixelFormat(DescribeMetalFormat(desc.format));
    info->setWidth(desc.width);
    info->setHeight(desc.height);
    info->setDepth(desc.depth);
    info->setArrayLength(is_cube ? 1 : desc.layer_count);
    info->setMipmapLevelCount(desc.mip_count);
    info->setStorageMode(MTL::StorageModePrivate);
    info->setHazardTrackingMode(MTL::HazardTrackingModeUntracked);
    info->setUsage(DescribeUsage(desc.usage));

    auto texture = NS::TransferPtr(context.GetDevice().newTexture(info.get()));
    if (!texture)
        throw OutOfMemoryError(
            "{} could not allocate a {}x{}x{} texture",
            context.GetAlias(),
            desc.width,
            desc.height,
            desc.depth
        );
    context.AddMemory(*texture.get());
    return texture;
}

struct SliceCopy {
    size_t offset;
    size_t row_size;
    size_t image_size;
    MTL::Size extent;
    uint32_t slice;
    MTL::Origin origin;
};

template <typename Encode>
void VisitSlices(const TextureDesc& desc, const MetalRegionCopy& copy, const Encode& encode)
{
    const TextureRegion& texels = copy.region;
    const TextureExtent limits = DescribeLevelExtent(desc, texels.level);
    const TexelBlock block = DescribeTexelBlock(desc.format);
    const size_t row_size = size_t{CountBlocks(texels.extent.width, block.width)} * block.size;
    const size_t image_size = row_size * CountBlocks(texels.extent.height, block.height);

    const bool is_layered = desc.layer_count > 1;
    const uint32_t copy_count = is_layered ? texels.extent.depth : 1;
    const MTL::Size extent(
        std::min(texels.extent.width, limits.width - texels.offset[0]),
        std::min(texels.extent.height, limits.height - texels.offset[1]),
        is_layered ? 1 : texels.extent.depth
    );
    const MTL::Origin origin(texels.offset[0], texels.offset[1], is_layered ? 0 : texels.offset[2]);

    for (uint32_t index = 0; index < copy_count; ++index)
    {
        const uint32_t slice = is_layered ? texels.offset[2] + index : 0;
        encode(
            SliceCopy{copy.offset + index * image_size, row_size, image_size, extent, slice, origin}
        );
    }
}

}  // namespace

MTL::PixelFormat DescribeMetalFormat(TextureFormat format)
{
    switch (format)
    {
    case TextureFormat::R8Unorm:
        return MTL::PixelFormatR8Unorm;
    case TextureFormat::Rg8Unorm:
        return MTL::PixelFormatRG8Unorm;
    case TextureFormat::Rgba8Unorm:
        return MTL::PixelFormatRGBA8Unorm;
    case TextureFormat::R8Snorm:
        return MTL::PixelFormatR8Snorm;
    case TextureFormat::Rg8Snorm:
        return MTL::PixelFormatRG8Snorm;
    case TextureFormat::Rgba8Snorm:
        return MTL::PixelFormatRGBA8Snorm;
    case TextureFormat::R16Unorm:
        return MTL::PixelFormatR16Unorm;
    case TextureFormat::Rg16Unorm:
        return MTL::PixelFormatRG16Unorm;
    case TextureFormat::Rgba16Unorm:
        return MTL::PixelFormatRGBA16Unorm;
    case TextureFormat::R16Snorm:
        return MTL::PixelFormatR16Snorm;
    case TextureFormat::Rg16Snorm:
        return MTL::PixelFormatRG16Snorm;
    case TextureFormat::Rgba16Snorm:
        return MTL::PixelFormatRGBA16Snorm;
    case TextureFormat::R32Uint:
        return MTL::PixelFormatR32Uint;
    case TextureFormat::Rg32Uint:
        return MTL::PixelFormatRG32Uint;
    case TextureFormat::Rgba32Uint:
        return MTL::PixelFormatRGBA32Uint;
    case TextureFormat::R32Sint:
        return MTL::PixelFormatR32Sint;
    case TextureFormat::Rg32Sint:
        return MTL::PixelFormatRG32Sint;
    case TextureFormat::Rgba32Sint:
        return MTL::PixelFormatRGBA32Sint;
    case TextureFormat::R16Float:
        return MTL::PixelFormatR16Float;
    case TextureFormat::Rg16Float:
        return MTL::PixelFormatRG16Float;
    case TextureFormat::Rgba16Float:
        return MTL::PixelFormatRGBA16Float;
    case TextureFormat::R32Float:
        return MTL::PixelFormatR32Float;
    case TextureFormat::Rg32Float:
        return MTL::PixelFormatRG32Float;
    case TextureFormat::Rgba32Float:
        return MTL::PixelFormatRGBA32Float;
    case TextureFormat::Rgba8UnormSrgb:
        return MTL::PixelFormatRGBA8Unorm_sRGB;
    case TextureFormat::D32Float:
        return MTL::PixelFormatR32Float;
    case TextureFormat::Bc1RgbaUnorm:
        return MTL::PixelFormatBC1_RGBA;
    case TextureFormat::Bc1RgbaUnormSrgb:
        return MTL::PixelFormatBC1_RGBA_sRGB;
    case TextureFormat::Bc2RgbaUnorm:
        return MTL::PixelFormatBC2_RGBA;
    case TextureFormat::Bc2RgbaUnormSrgb:
        return MTL::PixelFormatBC2_RGBA_sRGB;
    case TextureFormat::Bc3RgbaUnorm:
        return MTL::PixelFormatBC3_RGBA;
    case TextureFormat::Bc3RgbaUnormSrgb:
        return MTL::PixelFormatBC3_RGBA_sRGB;
    case TextureFormat::Bc4RUnorm:
        return MTL::PixelFormatBC4_RUnorm;
    case TextureFormat::Bc4RSnorm:
        return MTL::PixelFormatBC4_RSnorm;
    case TextureFormat::Bc5RgUnorm:
        return MTL::PixelFormatBC5_RGUnorm;
    case TextureFormat::Bc5RgSnorm:
        return MTL::PixelFormatBC5_RGSnorm;
    case TextureFormat::Bc6hRgbUfloat:
        return MTL::PixelFormatBC6H_RGBUfloat;
    case TextureFormat::Bc6hRgbFloat:
        return MTL::PixelFormatBC6H_RGBFloat;
    case TextureFormat::Bc7RgbaUnorm:
        return MTL::PixelFormatBC7_RGBAUnorm;
    case TextureFormat::Bc7RgbaUnormSrgb:
        return MTL::PixelFormatBC7_RGBAUnorm_sRGB;
    }
    throw ArgumentError("Unknown texture format {}", static_cast<int>(format));
}

MetalTexture::MetalTexture(std::shared_ptr<const MetalContext> context, const TextureDesc& desc)
    : m_context(std::move(context)),
      m_desc(desc),
      m_handle(CreateTexture(*m_context, desc))
{
}

MetalTexture::~MetalTexture()
{
    m_context->RemoveMemory(*m_handle.get());
}

const TextureDesc& MetalTexture::GetDesc() const
{
    return m_desc;
}

bool MetalTexture::CanFilterLinearly() const
{
    switch (m_desc.format)
    {
    case TextureFormat::R32Float:
    case TextureFormat::Rg32Float:
    case TextureFormat::Rgba32Float:
    case TextureFormat::D32Float:
        return m_context->GetDevice().supports32BitFloatFiltering();
    default:
        return !HoldsIntegers(m_desc.format);
    }
}

MTL::Texture& MetalTexture::GetHandle() const
{
    return *m_handle.get();
}

void MetalTexture::EncodeWrite(
    MTL4::ComputeCommandEncoder& encoder,
    const MetalRegionCopy& copy
) const
{
    VisitSlices(m_desc, copy, [&](const SliceCopy& part) {
        encoder.copyFromBuffer(
            &copy.buffer,
            part.offset,
            part.row_size,
            part.image_size,
            part.extent,
            m_handle.get(),
            part.slice,
            copy.region.level,
            part.origin
        );
    });
}

void MetalTexture::EncodeRead(
    MTL4::ComputeCommandEncoder& encoder,
    const MetalRegionCopy& copy
) const
{
    VisitSlices(m_desc, copy, [&](const SliceCopy& part) {
        encoder.copyFromTexture(
            m_handle.get(),
            part.slice,
            copy.region.level,
            part.origin,
            part.extent,
            &copy.buffer,
            part.offset,
            part.row_size,
            part.image_size
        );
    });
}

}  // namespace chrono_compute
