// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/texture/Texels.h"

#include <algorithm>
#include <array>
#include <iterator>
#include <sstream>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/texture/kernels/TextureKernels.h"
#include "chrono_compute/runtime/types/TextureView.h"

namespace chrono_compute {

namespace {

constexpr TexelKind texel_kinds[] = {
    {ScalarType::UInt8, 1, TextureFormat::R8Unorm, unorm8_texels},
    {ScalarType::UInt8, 2, TextureFormat::Rg8Unorm, unorm8_texels},
    {ScalarType::UInt8, 4, TextureFormat::Rgba8Unorm, unorm8_texels},
    {ScalarType::Int8, 1, TextureFormat::R8Snorm, snorm8_texels},
    {ScalarType::Int8, 2, TextureFormat::Rg8Snorm, snorm8_texels},
    {ScalarType::Int8, 4, TextureFormat::Rgba8Snorm, snorm8_texels},
    {ScalarType::UInt16, 1, TextureFormat::R16Unorm, unorm16_texels},
    {ScalarType::UInt16, 2, TextureFormat::Rg16Unorm, unorm16_texels},
    {ScalarType::UInt16, 4, TextureFormat::Rgba16Unorm, unorm16_texels},
    {ScalarType::Int16, 1, TextureFormat::R16Snorm, snorm16_texels},
    {ScalarType::Int16, 2, TextureFormat::Rg16Snorm, snorm16_texels},
    {ScalarType::Int16, 4, TextureFormat::Rgba16Snorm, snorm16_texels},
    {ScalarType::UInt32, 1, TextureFormat::R32Uint, uint32_texels},
    {ScalarType::UInt32, 2, TextureFormat::Rg32Uint, uint32_texels},
    {ScalarType::UInt32, 4, TextureFormat::Rgba32Uint, uint32_texels},
    {ScalarType::Int32, 1, TextureFormat::R32Sint, sint32_texels},
    {ScalarType::Int32, 2, TextureFormat::Rg32Sint, sint32_texels},
    {ScalarType::Int32, 4, TextureFormat::Rgba32Sint, sint32_texels},
    {ScalarType::Float16, 1, TextureFormat::R16Float, float16_texels},
    {ScalarType::Float16, 2, TextureFormat::Rg16Float, float16_texels},
    {ScalarType::Float16, 4, TextureFormat::Rgba16Float, float16_texels},
    {ScalarType::Float32, 1, TextureFormat::R32Float, float32_texels},
    {ScalarType::Float32, 2, TextureFormat::Rg32Float, float32_texels},
    {ScalarType::Float32, 4, TextureFormat::Rgba32Float, float32_texels},
    {ScalarType::UInt8, 4, TextureFormat::Rgba8UnormSrgb, srgb8_texels},
    {ScalarType::Float32, 1, TextureFormat::D32Float, float32_texels},
    {ScalarType::UInt8,
     4,
     TextureFormat::Bc1RgbaUnorm,
     compressed_texels,
     TextureFormat::Rgba8Unorm,
     bc1_blocks},
    {ScalarType::UInt8,
     4,
     TextureFormat::Bc1RgbaUnormSrgb,
     compressed_texels,
     TextureFormat::Rgba8UnormSrgb,
     bc1_blocks},
    {ScalarType::UInt8,
     4,
     TextureFormat::Bc2RgbaUnorm,
     compressed_texels,
     TextureFormat::Rgba8Unorm,
     bc2_blocks},
    {ScalarType::UInt8,
     4,
     TextureFormat::Bc2RgbaUnormSrgb,
     compressed_texels,
     TextureFormat::Rgba8UnormSrgb,
     bc2_blocks},
    {ScalarType::UInt8,
     4,
     TextureFormat::Bc3RgbaUnorm,
     compressed_texels,
     TextureFormat::Rgba8Unorm,
     bc3_blocks},
    {ScalarType::UInt8,
     4,
     TextureFormat::Bc3RgbaUnormSrgb,
     compressed_texels,
     TextureFormat::Rgba8UnormSrgb,
     bc3_blocks},
    {ScalarType::UInt8,
     1,
     TextureFormat::Bc4RUnorm,
     compressed_texels,
     TextureFormat::R16Unorm,
     bc4_unorm_blocks},
    {ScalarType::UInt8,
     1,
     TextureFormat::Bc4RSnorm,
     compressed_texels,
     TextureFormat::R16Snorm,
     bc4_snorm_blocks},
    {ScalarType::UInt8,
     2,
     TextureFormat::Bc5RgUnorm,
     compressed_texels,
     TextureFormat::Rg16Unorm,
     bc5_unorm_blocks},
    {ScalarType::UInt8,
     2,
     TextureFormat::Bc5RgSnorm,
     compressed_texels,
     TextureFormat::Rg16Snorm,
     bc5_snorm_blocks},
    {ScalarType::UInt8,
     3,
     TextureFormat::Bc6hRgbUfloat,
     compressed_texels,
     TextureFormat::Rgba16Float,
     bc6h_ufloat_blocks},
    {ScalarType::UInt8,
     3,
     TextureFormat::Bc6hRgbFloat,
     compressed_texels,
     TextureFormat::Rgba16Float,
     bc6h_float_blocks},
    {ScalarType::UInt8,
     4,
     TextureFormat::Bc7RgbaUnorm,
     compressed_texels,
     TextureFormat::Rgba8Unorm,
     bc7_blocks},
    {ScalarType::UInt8,
     4,
     TextureFormat::Bc7RgbaUnormSrgb,
     compressed_texels,
     TextureFormat::Rgba8UnormSrgb,
     bc7_blocks},
};

int32_t CountElementsPerBlock(TextureFormat format)
{
    if (IsCompressed(format))
        return static_cast<int32_t>(DescribeTexelBlock(format).size);
    return DescribeTexels(format).num_channels;
}

}  // namespace

TextureDesc DescribeDecodedTexture(const TextureDesc& desc)
{
    TextureDesc decoded = desc;
    decoded.format = DescribeTexels(desc.format).decoded_format;
    return decoded;
}

TextureDesc DescribeGradTexture(const TextureDesc& desc)
{
    const TexelKind& texels = DescribeTexels(desc.format);
    TextureDesc grads = desc;
    grads.format = ChooseFormat(ScalarType::Float32, texels.num_channels);
    return grads;
}

TextureFormat ChooseFormat(ScalarType dtype, int32_t num_channels)
{
    const auto kind = std::find_if(std::begin(texel_kinds), std::end(texel_kinds), [&](auto kind) {
        return kind.dtype == dtype && kind.num_channels == num_channels;
    });
    if (kind == std::end(texel_kinds))
        throw ArgumentError(
            "Textures hold uint8, uint16, uint32, int8, int16, int32, float16 or float32 texels in "
            "1, 2 or 4 channels, not {} channels of {}",
            num_channels,
            DataType{dtype}.GetName()
        );
    return kind->format;
}

const TexelKind& DescribeTexels(TextureFormat format)
{
    return *std::find_if(std::begin(texel_kinds), std::end(texel_kinds), [&](auto kind) {
        return kind.format == format;
    });
}

std::vector<int32_t> ListTexelShape(const AnyArray& texels)
{
    std::vector<int32_t> shape = texels.GetShape();
    const int32_t components = texels.GetDtype().GetComponentCount();
    if (components > 1)
        shape.push_back(components);
    return shape;
}

std::vector<int32_t> ListRegionShape(const TextureDesc& desc, const TextureExtent& extent)
{
    const bool has_depth_axis =
        desc.dimension == TextureDimension::Texture3D || desc.layer_count > 1;
    const TexelBlock block = DescribeTexelBlock(desc.format);
    const int32_t elements = CountElementsPerBlock(desc.format);

    std::vector<int32_t> shape;
    if (has_depth_axis)
        shape.push_back(static_cast<int32_t>(extent.depth));
    if (desc.dimension != TextureDimension::Texture1D)
        shape.push_back(static_cast<int32_t>(CountBlocks(extent.height, block.height)));
    shape.push_back(static_cast<int32_t>(CountBlocks(extent.width, block.width)));
    if (elements > 1)
        shape.push_back(elements);
    return shape;
}

TextureExtent MeasureTexelExtent(const TextureDesc& desc, const std::vector<int32_t>& shape)
{
    const bool has_element_axis = CountElementsPerBlock(desc.format) > 1 && !shape.empty();
    const std::vector<int32_t> spatial(shape.begin(), shape.end() - (has_element_axis ? 1 : 0));

    const TexelBlock block = DescribeTexelBlock(desc.format);
    const std::array<uint32_t, 3> block_sizes = {block.width, block.height, 1};
    std::array<uint32_t, 3> sizes = {0, 1, 1};
    for (size_t axis = 0; axis < sizes.size() && axis < spatial.size(); ++axis)
        sizes[axis] = static_cast<uint32_t>(std::max(spatial[spatial.size() - 1 - axis], 0)) *
                      block_sizes[axis];
    return {sizes[0], sizes[1], sizes[2]};
}

std::string FormatShape(const std::vector<int32_t>& shape)
{
    std::ostringstream text;
    text << "(";
    for (size_t axis = 0; axis < shape.size(); ++axis)
        text << (axis > 0 ? ", " : "") << shape[axis];
    text << ")";
    return text.str();
}

uint32_t DescribeViewFormat(TextureFormat format)
{
    const TexelKind& texels = DescribeTexels(format);
    return static_cast<uint32_t>(texels.num_channels) | texels.encoding << format_encoding_shift;
}

}  // namespace chrono_compute
