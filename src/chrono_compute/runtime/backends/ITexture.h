// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

enum class TextureDimension { Texture1D, Texture2D, Texture3D, TextureCube };

enum class TextureFormat {
    R8Unorm,
    Rg8Unorm,
    Rgba8Unorm,
    R8Snorm,
    Rg8Snorm,
    Rgba8Snorm,
    R16Unorm,
    Rg16Unorm,
    Rgba16Unorm,
    R16Snorm,
    Rg16Snorm,
    Rgba16Snorm,
    R32Uint,
    Rg32Uint,
    Rgba32Uint,
    R32Sint,
    Rg32Sint,
    Rgba32Sint,
    R16Float,
    Rg16Float,
    Rgba16Float,
    R32Float,
    Rg32Float,
    Rgba32Float,
    Rgba8UnormSrgb,
    D32Float,
    Bc1RgbaUnorm,
    Bc1RgbaUnormSrgb,
    Bc2RgbaUnorm,
    Bc2RgbaUnormSrgb,
    Bc3RgbaUnorm,
    Bc3RgbaUnormSrgb,
    Bc4RUnorm,
    Bc4RSnorm,
    Bc5RgUnorm,
    Bc5RgSnorm,
    Bc6hRgbUfloat,
    Bc6hRgbFloat,
    Bc7RgbaUnorm,
    Bc7RgbaUnormSrgb,
};

enum class TextureUsage : uint32_t {
    None = 0,
    Sampled = 1,
    Storage = 2,
    CopySource = 4,
    CopyTarget = 8,
    RenderTarget = 16,
};

inline TextureUsage operator|(TextureUsage left, TextureUsage right)
{
    return static_cast<TextureUsage>(static_cast<uint32_t>(left) | static_cast<uint32_t>(right));
}

inline bool HasUsage(TextureUsage usage, TextureUsage required)
{
    return (static_cast<uint32_t>(usage) & static_cast<uint32_t>(required)) ==
           static_cast<uint32_t>(required);
}

struct TextureDesc {
    TextureDimension dimension;
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t layer_count;
    uint32_t mip_count;
    TextureFormat format;
    TextureUsage usage;
};

struct TextureExtent {
    uint32_t width;
    uint32_t height;
    uint32_t depth;
};

inline TextureExtent DescribeLevelExtent(const TextureDesc& desc, uint32_t level)
{
    return {
        std::max(desc.width >> level, 1u),
        std::max(desc.height >> level, 1u),
        std::max(desc.depth >> level, 1u)
    };
}

inline uint32_t CountFullMipChain(const TextureDesc& desc)
{
    uint32_t largest = std::max({desc.width, desc.height, desc.depth});
    uint32_t level_count = 1;
    while (largest > 1)
    {
        largest >>= 1;
        ++level_count;
    }
    return level_count;
}

struct TexelBlock {
    uint32_t width;
    uint32_t height;
    uint32_t size;
};

inline TexelBlock DescribeTexelBlock(TextureFormat format)
{
    switch (format)
    {
    case TextureFormat::R8Unorm:
    case TextureFormat::R8Snorm:
        return {1, 1, 1};
    case TextureFormat::Rg8Unorm:
    case TextureFormat::Rg8Snorm:
    case TextureFormat::R16Unorm:
    case TextureFormat::R16Snorm:
    case TextureFormat::R16Float:
        return {1, 1, 2};
    case TextureFormat::Rgba8Unorm:
    case TextureFormat::Rgba8Snorm:
    case TextureFormat::Rgba8UnormSrgb:
    case TextureFormat::Rg16Unorm:
    case TextureFormat::Rg16Snorm:
    case TextureFormat::Rg16Float:
    case TextureFormat::R32Uint:
    case TextureFormat::R32Sint:
    case TextureFormat::R32Float:
    case TextureFormat::D32Float:
        return {1, 1, 4};
    case TextureFormat::Rgba16Unorm:
    case TextureFormat::Rgba16Snorm:
    case TextureFormat::Rgba16Float:
    case TextureFormat::Rg32Uint:
    case TextureFormat::Rg32Sint:
    case TextureFormat::Rg32Float:
        return {1, 1, 8};
    case TextureFormat::Rgba32Uint:
    case TextureFormat::Rgba32Sint:
    case TextureFormat::Rgba32Float:
        return {1, 1, 16};
    case TextureFormat::Bc1RgbaUnorm:
    case TextureFormat::Bc1RgbaUnormSrgb:
    case TextureFormat::Bc4RUnorm:
    case TextureFormat::Bc4RSnorm:
        return {4, 4, 8};
    case TextureFormat::Bc2RgbaUnorm:
    case TextureFormat::Bc2RgbaUnormSrgb:
    case TextureFormat::Bc3RgbaUnorm:
    case TextureFormat::Bc3RgbaUnormSrgb:
    case TextureFormat::Bc5RgUnorm:
    case TextureFormat::Bc5RgSnorm:
    case TextureFormat::Bc6hRgbUfloat:
    case TextureFormat::Bc6hRgbFloat:
    case TextureFormat::Bc7RgbaUnorm:
    case TextureFormat::Bc7RgbaUnormSrgb:
        return {4, 4, 16};
    }
    throw ArgumentError("Unknown texture format {}", static_cast<int>(format));
}

inline void RequireWholeTexels(TextureFormat format, size_t offset)
{
    if (offset % DescribeTexelBlock(format).size != 0)
        throw ArgumentError("Texels start on a whole texel or block, not at byte {}", offset);
}

inline bool IsCompressed(TextureFormat format)
{
    const TexelBlock block = DescribeTexelBlock(format);
    return block.width > 1 || block.height > 1;
}

inline uint32_t CountBlocks(uint32_t texels, uint32_t block_texels)
{
    return (texels + block_texels - 1) / block_texels;
}

inline bool HoldsIntegers(TextureFormat format)
{
    switch (format)
    {
    case TextureFormat::R32Uint:
    case TextureFormat::Rg32Uint:
    case TextureFormat::Rgba32Uint:
    case TextureFormat::R32Sint:
    case TextureFormat::Rg32Sint:
    case TextureFormat::Rgba32Sint:
        return true;
    default:
        return false;
    }
}

struct TextureRegion {
    uint32_t level;
    std::array<uint32_t, 3> offset;
    TextureExtent extent;
};

inline TextureRegion DescribeLevelRegion(const TextureDesc& desc, uint32_t level)
{
    const TextureExtent extent = DescribeLevelExtent(desc, level);
    return {level, {0, 0, 0}, {extent.width, extent.height, extent.depth * desc.layer_count}};
}

inline size_t MeasureRegion(const TextureDesc& desc, const TextureRegion& region)
{
    const TexelBlock block = DescribeTexelBlock(desc.format);
    return static_cast<size_t>(CountBlocks(region.extent.width, block.width)) *
           CountBlocks(region.extent.height, block.height) * region.extent.depth * block.size;
}

inline size_t MeasureLevel(const TextureDesc& desc, uint32_t level)
{
    return MeasureRegion(desc, DescribeLevelRegion(desc, level));
}

inline void RequireRegionInLevel(const TextureDesc& desc, const TextureRegion& region)
{
    if (region.level >= desc.mip_count)
        throw ArgumentError(
            "The texture has {} levels, not a level {}", desc.mip_count, region.level
        );

    const TexelBlock block = DescribeTexelBlock(desc.format);
    const TextureExtent level = DescribeLevelRegion(desc, region.level).extent;
    const std::array<uint32_t, 3> limits = {level.width, level.height, level.depth};
    const std::array<uint32_t, 3> sizes = {
        region.extent.width, region.extent.height, region.extent.depth
    };
    const std::array<uint32_t, 3> block_sizes = {block.width, block.height, 1};
    for (size_t axis = 0; axis < limits.size(); ++axis)
    {
        const uint32_t start = region.offset[axis];
        const uint32_t step = block_sizes[axis];
        const bool fits =
            sizes[axis] > 0 && start < limits[axis] &&
            CountBlocks(sizes[axis], step) <= CountBlocks(limits[axis], step) - start / step;
        if (!fits)
            throw ArgumentError(
                "Level {} spans {}x{}x{} texels and can't hold {}x{}x{} texels at ({}, {}, {})",
                region.level,
                level.width,
                level.height,
                level.depth,
                sizes[0],
                sizes[1],
                sizes[2],
                region.offset[0],
                region.offset[1],
                region.offset[2]
            );

        const bool is_whole_blocks =
            start % step == 0 && (sizes[axis] % step == 0 || start + sizes[axis] == limits[axis]);
        if (!is_whole_blocks)
            throw ArgumentError(
                "Compressed textures copy whole {}x{} blocks, not {}x{}x{} texels at ({}, {}, {})",
                block.width,
                block.height,
                sizes[0],
                sizes[1],
                sizes[2],
                region.offset[0],
                region.offset[1],
                region.offset[2]
            );
    }
}

inline size_t MeasureTexture(const TextureDesc& desc)
{
    size_t size = 0;
    for (uint32_t level = 0; level < desc.mip_count; ++level)
        size += MeasureLevel(desc, level);
    return size;
}

inline void RequireDimensionShape(const TextureDesc& desc)
{
    constexpr uint32_t cube_face_count = 6;
    switch (desc.dimension)
    {
    case TextureDimension::Texture1D:
        if (desc.height != 1 || desc.depth != 1)
            throw ArgumentError("A 1D texture has a height and depth of 1");
        return;
    case TextureDimension::Texture2D:
        if (desc.depth != 1)
            throw ArgumentError("A 2D texture has a depth of 1");
        return;
    case TextureDimension::Texture3D:
        if (desc.layer_count != 1)
            throw ArgumentError("A 3D texture has one layer");
        return;
    case TextureDimension::TextureCube:
        if (desc.width != desc.height || desc.depth != 1 || desc.layer_count != cube_face_count)
            throw ArgumentError("A cube texture has six square faces");
        return;
    }
}

inline const TextureDesc& RequireValidDesc(const TextureDesc& desc)
{
    const bool has_texels = desc.width > 0 && desc.height > 0 && desc.depth > 0 &&
                            desc.layer_count > 0 && desc.mip_count > 0;
    if (!has_texels)
        throw ArgumentError(
            "A texture needs at least one texel, layer and level, not {}x{}x{} with {} layers and "
            "{} levels",
            desc.width,
            desc.height,
            desc.depth,
            desc.layer_count,
            desc.mip_count
        );
    RequireDimensionShape(desc);

    const uint32_t full_chain = CountFullMipChain(desc);
    if (desc.mip_count > full_chain)
        throw ArgumentError(
            "A {}x{}x{} texture has at most {} levels, not {}",
            desc.width,
            desc.height,
            desc.depth,
            full_chain,
            desc.mip_count
        );
    if (desc.usage == TextureUsage::None)
        throw ArgumentError("A texture needs at least one usage");
    return desc;
}

class ITexture {
  public:
    virtual ~ITexture() = default;

    virtual const TextureDesc& GetDesc() const = 0;
    virtual bool CanFilterLinearly() const = 0;
};

}  // namespace chrono_compute
