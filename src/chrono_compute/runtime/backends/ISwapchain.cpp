// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/ISwapchain.h"

#include <algorithm>

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

void RequireColorTexels(TextureFormat format)
{
    if (format == TextureFormat::D32Float || HoldsIntegers(format))
        throw ArgumentError("A window shows color texels, not depth or integers");
}

const ITexture& RequireShownTexture(const ITexture& texture)
{
    const TextureDesc& desc = texture.GetDesc();
    const bool is_flat_image =
        desc.dimension == TextureDimension::Texture2D && desc.layer_count == 1;
    if (!is_flat_image)
        throw ArgumentError("A window shows 2D textures");
    if (!HasUsage(desc.usage, TextureUsage::CopySource))
        throw ArgumentError("A presented texture needs copy source usage");
    RequireColorTexels(desc.format);
    return texture;
}

TextureDesc DescribeStaging(const PresentPixels& pixels)
{
    RequireColorTexels(pixels.format);
    RequireWholeTexels(pixels.format, pixels.offset);
    return {
        TextureDimension::Texture2D,
        pixels.width,
        pixels.height,
        1,
        1,
        1,
        pixels.format,
        TextureUsage::CopySource | TextureUsage::CopyTarget
    };
}

bool HoldsPixels(const ITexture& staging, const PresentPixels& pixels)
{
    const TextureDesc& desc = staging.GetDesc();
    return desc.width == pixels.width && desc.height == pixels.height &&
           desc.format == pixels.format;
}

void RequireOffered(
    const std::vector<display::ColorSpace>& offered,
    display::ColorSpace color_space
)
{
    const bool is_offered = std::find(offered.begin(), offered.end(), color_space) != offered.end();
    if (!is_offered)
        throw UnsupportedError("This window does not offer the requested color space");
}

}  // namespace chrono_compute
