// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cuda_hip/DriverTexture.h"

#include <utility>

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

namespace {

enum ArrayFormat : int {
    UInt8 = 0x01,
    UInt16 = 0x02,
    UInt32 = 0x03,
    Int8 = 0x08,
    Int16 = 0x09,
    Int32 = 0x0a,
    Half = 0x10,
    Float = 0x20,
    Bc1Unorm = 0x91,
    Bc1UnormSrgb = 0x92,
    Bc2Unorm = 0x93,
    Bc2UnormSrgb = 0x94,
    Bc3Unorm = 0x95,
    Bc3UnormSrgb = 0x96,
    Bc4Unorm = 0x97,
    Bc4Snorm = 0x98,
    Bc5Unorm = 0x99,
    Bc5Snorm = 0x9a,
    Bc6hUfloat = 0x9b,
    Bc6hFloat = 0x9c,
    Bc7Unorm = 0x9d,
    Bc7UnormSrgb = 0x9e,
};

struct ArrayTexel {
    ArrayFormat format;
    unsigned channel_count;
};

ArrayTexel DescribeArrayTexel(TextureFormat format)
{
    switch (format)
    {
    case TextureFormat::R8Unorm:
        return {UInt8, 1};
    case TextureFormat::Rg8Unorm:
        return {UInt8, 2};
    case TextureFormat::Rgba8Unorm:
    case TextureFormat::Rgba8UnormSrgb:
        return {UInt8, 4};
    case TextureFormat::R8Snorm:
        return {Int8, 1};
    case TextureFormat::Rg8Snorm:
        return {Int8, 2};
    case TextureFormat::Rgba8Snorm:
        return {Int8, 4};
    case TextureFormat::R16Unorm:
        return {UInt16, 1};
    case TextureFormat::Rg16Unorm:
        return {UInt16, 2};
    case TextureFormat::Rgba16Unorm:
        return {UInt16, 4};
    case TextureFormat::R16Snorm:
        return {Int16, 1};
    case TextureFormat::Rg16Snorm:
        return {Int16, 2};
    case TextureFormat::Rgba16Snorm:
        return {Int16, 4};
    case TextureFormat::R32Uint:
        return {UInt32, 1};
    case TextureFormat::Rg32Uint:
        return {UInt32, 2};
    case TextureFormat::Rgba32Uint:
        return {UInt32, 4};
    case TextureFormat::R32Sint:
        return {Int32, 1};
    case TextureFormat::Rg32Sint:
        return {Int32, 2};
    case TextureFormat::Rgba32Sint:
        return {Int32, 4};
    case TextureFormat::R16Float:
        return {Half, 1};
    case TextureFormat::Rg16Float:
        return {Half, 2};
    case TextureFormat::Rgba16Float:
        return {Half, 4};
    case TextureFormat::R32Float:
    case TextureFormat::D32Float:
        return {Float, 1};
    case TextureFormat::Rg32Float:
        return {Float, 2};
    case TextureFormat::Rgba32Float:
        return {Float, 4};
    case TextureFormat::Bc1RgbaUnorm:
        return {Bc1Unorm, 4};
    case TextureFormat::Bc1RgbaUnormSrgb:
        return {Bc1UnormSrgb, 4};
    case TextureFormat::Bc2RgbaUnorm:
        return {Bc2Unorm, 4};
    case TextureFormat::Bc2RgbaUnormSrgb:
        return {Bc2UnormSrgb, 4};
    case TextureFormat::Bc3RgbaUnorm:
        return {Bc3Unorm, 4};
    case TextureFormat::Bc3RgbaUnormSrgb:
        return {Bc3UnormSrgb, 4};
    case TextureFormat::Bc4RUnorm:
        return {Bc4Unorm, 1};
    case TextureFormat::Bc4RSnorm:
        return {Bc4Snorm, 1};
    case TextureFormat::Bc5RgUnorm:
        return {Bc5Unorm, 2};
    case TextureFormat::Bc5RgSnorm:
        return {Bc5Snorm, 2};
    case TextureFormat::Bc6hRgbUfloat:
        return {Bc6hUfloat, 3};
    case TextureFormat::Bc6hRgbFloat:
        return {Bc6hFloat, 3};
    case TextureFormat::Bc7RgbaUnorm:
        return {Bc7Unorm, 4};
    case TextureFormat::Bc7RgbaUnormSrgb:
        return {Bc7UnormSrgb, 4};
    }
    throw ArgumentError("Unknown texture format {}", static_cast<int>(format));
}

DriverArrayDesc DescribeArray(const TextureDesc& desc)
{
    constexpr unsigned layered = 0x01;
    constexpr unsigned writable = 0x02;
    constexpr unsigned cube = 0x04;
    const bool is_cube = desc.dimension == TextureDimension::TextureCube;
    const bool is_layered = !is_cube && desc.layer_count > 1;
    const bool is_volume = desc.dimension == TextureDimension::Texture3D;
    const auto [format, channel_count] = DescribeArrayTexel(desc.format);

    DriverArrayDesc array = {};
    array.width = desc.width;
    array.height = desc.height;
    if (is_volume)
        array.depth = desc.depth;
    else if (is_cube || is_layered)
        array.depth = desc.layer_count;
    array.format = format;
    array.channel_count = channel_count;
    array.flags = (is_cube ? cube : 0) | (is_layered ? layered : 0) |
                  (HasUsage(desc.usage, TextureUsage::Storage) ? writable : 0);
    return array;
}

std::shared_ptr<void> CreateLevels(const DriverContext& context, const TextureDesc& desc)
{
    RequireValidDesc(desc);
    const std::string& alias = context.GetTarget().alias;
    if (!context.GetApi().textures)
        throw UnsupportedError("{} has no texture hardware, use software textures", alias);
    if (HasUsage(desc.usage, TextureUsage::RenderTarget))
        throw UnsupportedError("{} can't render to textures", alias);
    if (IsCompressed(desc.format) && HasUsage(desc.usage, TextureUsage::Storage))
        throw UnsupportedError("{} can't write compressed textures from kernels", alias);

    constexpr int invalid_value = 1;
    const DriverApi& api = context.GetApi();
    const DriverArrayDesc array = DescribeArray(desc);
    void* levels = nullptr;
    const int code = context.Try(api.textures->create_levels, &levels, &array, desc.mip_count);
    if (code == invalid_value)
        throw UnsupportedError(
            "{} can't make a {}x{}x{} texture of format {} with {} layers and {} levels",
            alias,
            desc.width,
            desc.height,
            desc.depth,
            static_cast<int>(desc.format),
            desc.layer_count,
            desc.mip_count
        );
    api.Check(code, api.textures->create_levels.name);

    const auto destroy = [&context](void* created) {
        context.CallOrWarn(context.GetApi().textures->destroy_levels, created);
    };
    return {levels, destroy};
}

DriverCopyEnd LocateMemory(uint64_t address, const DriverBoxCopy& box)
{
    DriverCopyEnd end = {};
    end.kind = DriverMemoryKind::Device;
    end.address = address;
    end.pitch = box.row_bytes;
    end.row_count = box.row_count;
    return end;
}

}  // namespace

DriverTexture::DriverTexture(std::shared_ptr<const DriverContext> context, const TextureDesc& desc)
    : m_context(std::move(context)),
      m_desc(desc),
      m_levels(CreateLevels(*m_context, desc))
{
}

const TextureDesc& DriverTexture::GetDesc() const
{
    return m_desc;
}

bool DriverTexture::CanFilterLinearly() const
{
    return !HoldsIntegers(m_desc.format);
}

DriverResourceDesc DriverTexture::DescribeLevels() const
{
    return {DriverResourceKind::MipmappedArray, m_levels.get(), {}, 0};
}

DriverResourceDesc DriverTexture::DescribeLevel(uint32_t level) const
{
    return {DriverResourceKind::Array, FindLevel(level), {}, 0};
}

DriverBoxCopy DriverTexture::DescribeWrite(uint64_t source, const TextureRegion& region) const
{
    DriverBoxCopy copy = DescribeRegionBox(region);
    copy.source = LocateMemory(source, copy);
    copy.target = LocateTexels(region);
    return copy;
}

DriverBoxCopy DriverTexture::DescribeRead(uint64_t target, const TextureRegion& region) const
{
    DriverBoxCopy copy = DescribeRegionBox(region);
    copy.source = LocateTexels(region);
    copy.target = LocateMemory(target, copy);
    return copy;
}

DriverBoxCopy DriverTexture::DescribeLevelCopy(const DriverTexture& source, uint32_t level) const
{
    const TextureRegion region = DescribeLevelRegion(m_desc, level);
    DriverBoxCopy copy = DescribeRegionBox(region);
    copy.source = source.LocateTexels(region);
    copy.target = LocateTexels(region);
    return copy;
}

DriverBoxCopy DriverTexture::DescribeRegionBox(const TextureRegion& region) const
{
    const TexelBlock block = DescribeTexelBlock(m_desc.format);
    DriverBoxCopy box = {};
    box.row_bytes = static_cast<size_t>(CountBlocks(region.extent.width, block.width)) * block.size;
    box.row_count = CountBlocks(region.extent.height, block.height);
    box.slice_count = region.extent.depth;
    return box;
}

DriverCopyEnd DriverTexture::LocateTexels(const TextureRegion& region) const
{
    const TexelBlock block = DescribeTexelBlock(m_desc.format);
    DriverCopyEnd end = {};
    end.kind = DriverMemoryKind::Array;
    end.array = FindLevel(region.level);
    end.x_bytes = static_cast<size_t>(region.offset[0] / block.width) * block.size;
    end.y = region.offset[1] / block.height;
    end.z = region.offset[2];
    return end;
}

void* DriverTexture::FindLevel(uint32_t level) const
{
    void* array = nullptr;
    m_context->Call(m_context->GetApi().textures->get_level, &array, m_levels.get(), level);
    return array;
}

}  // namespace chrono_compute
