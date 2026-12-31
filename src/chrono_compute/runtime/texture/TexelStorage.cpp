// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/texture/TexelStorage.h"

#include <array>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "DecodeBlocks_kernels.h"
#include "chrono_compute/runtime/array/ArrayShape.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Allocation.h"
#include "chrono_compute/runtime/device/MemoryReport.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/texture/Texels.h"
#include "chrono_compute/runtime/texture/kernels/TextureKernels.h"

namespace chrono_compute {

namespace {

constexpr const char* memory_label = "textures";

void RequireFilterSupport(const ITexture& texture, const SamplerDesc& sampler)
{
    const bool filters_linearly = sampler.filter_mode == TextureFilterMode::Linear ||
                                  sampler.mip_filter_mode == TextureFilterMode::Linear;
    if (filters_linearly && !texture.CanFilterLinearly())
        throw UnsupportedError(
            "The device can't filter this texture's format linearly, use the closest filter and "
            "mip filter modes"
        );
}

std::optional<std::shared_ptr<IStorageTexture>> CreateStorageTexture(
    const Device& device,
    const ITexture& texture,
    TextureUsage usage
)
{
    if (!HasUsage(usage, TextureUsage::Storage))
        return std::nullopt;
    return AttachSurfaces(device, texture);
}

TextureDesc DescribeImage(const TextureDesc& desc)
{
    const bool generates_mips = desc.mip_count > 1 && !IsCompressed(desc.format);
    TextureDesc image = desc;
    if (generates_mips)
        image.usage = image.usage | TextureUsage::Storage;
    return image;
}

HardwareTexels CreateHardwareTexels(
    const Device& device,
    const TextureDesc& desc,
    const SamplerDesc& sampler
)
{
    const ScopedMemoryLabel label(memory_label);
    const TextureDesc image = DescribeImage(desc);
    const size_t size = MeasureTexture(image);
    const std::shared_ptr<ITexture> texture = AllocateMemory(device, [&] {
        device.RequireMemory(size);
        return device.AdoptResource(device.GetBackend().CreateTexture(image), size);
    });
    HardwareTexels texels = WrapHardwareTexels(device, texture, sampler);
    texels.storage_texture = CreateStorageTexture(device, *texels.texture, desc.usage);
    return texels;
}

Array<uint32_t> CreateTexelWords(const Device& device, const TextureDesc& desc)
{
    const ScopedMemoryLabel label(memory_label);
    const size_t word_size = sizeof(uint32_t);
    const size_t byte_count = MeasureTexture(desc);
    const size_t word_count = (byte_count + word_size - 1) / word_size;
    const auto largest_count = static_cast<size_t>(std::numeric_limits<int32_t>::max());
    if (word_count > largest_count)
        throw UnsupportedError(
            "A software texture holds at most {} bytes, not {}",
            largest_count * word_size,
            byte_count
        );
    return Empty<uint32_t, 1>({static_cast<int32_t>(word_count)}, device);
}

SoftwareTexels CreateSoftwareTexels(const Device& device, const TextureDesc& desc)
{
    RequireValidDesc(desc);
    SoftwareTexels texels = {CreateTexelWords(device, desc), std::nullopt};
    if (IsCompressed(desc.format))
        texels.decoded_blocks = CreateTexelWords(device, DescribeDecodedTexture(desc));
    return texels;
}

void RequireContinuousTexels(TextureFormat format)
{
    const uint32_t encoding = DescribeTexels(format).encoding;
    if (encoding == compressed_texels)
        throw ArgumentError(
            "Compressed textures have no gradients, use an uncompressed format while optimizing"
        );
    if (encoding == uint32_texels || encoding == sint32_texels)
        throw ArgumentError(
            "Textures of {} texels hold whole numbers and have no gradients",
            DataType{DescribeTexels(format).dtype}.GetName()
        );
}

}  // namespace

std::optional<std::shared_ptr<ISampledTexture>> CreateSampledTexture(
    const Device& device,
    const ITexture& texture,
    const SamplerDesc& sampler
)
{
    if (!HasUsage(texture.GetDesc().usage, TextureUsage::Sampled))
        return std::nullopt;

    RequireFilterSupport(texture, sampler);
    return device.AdoptResource(device.GetBackend().CreateSampledTexture(texture, sampler));
}

std::shared_ptr<IStorageTexture> AttachSurfaces(const Device& device, const ITexture& texture)
{
    return device.AdoptResource(device.GetBackend().CreateStorageTexture(texture));
}

HardwareTexels WrapHardwareTexels(
    const Device& device,
    std::shared_ptr<ITexture> texture,
    const SamplerDesc& sampler
)
{
    std::optional<std::shared_ptr<ISampledTexture>> sampled_texture =
        CreateSampledTexture(device, *texture, sampler);
    return {std::move(texture), std::move(sampled_texture), std::nullopt};
}

Texels CreateTexels(
    const Device& device,
    const TextureDesc& desc,
    const TextureSampling& sampling,
    const SamplerDesc& sampler
)
{
    const TextureMode preferred =
        device.SupportsHardwareTextures() ? TextureMode::Hardware : TextureMode::Software;
    if (sampling.mode.value_or(preferred) == TextureMode::Software)
        return CreateSoftwareTexels(device, desc);
    return CreateHardwareTexels(device, desc, sampler);
}

SoftwareTexels CreateGradTexels(const TextureDesc& desc, const Stream& stream)
{
    RequireContinuousTexels(desc.format);

    SoftwareTexels grads = {
        CreateTexelWords(stream.GetDevice(), DescribeGradTexture(desc)), std::nullopt
    };
    grads.words.Zero(stream);
    return grads;
}

size_t MeasureEarlierLevels(const TextureDesc& desc, uint32_t level)
{
    size_t size = 0;
    for (uint32_t earlier = 0; earlier < level; ++earlier)
        size += MeasureLevel(desc, earlier);
    return size;
}

LevelBytes LocateLevel(const SoftwareTexels& texels, const TextureDesc& desc, uint32_t level)
{
    const AnyArray& words = texels.words;
    return {words.GetBuffer().GetBackend(), words.GetOffset() + MeasureEarlierLevels(desc, level)};
}

AnyArray ViewRegion(
    const SoftwareTexels& texels,
    const TextureDesc& desc,
    const TextureRegion& region,
    const DataType& dtype
)
{
    const TextureExtent level = DescribeLevelRegion(desc, region.level).extent;
    const TexelBlock block = DescribeTexelBlock(desc.format);
    const size_t column_count = CountBlocks(level.width, block.width);
    const size_t row_count = CountBlocks(level.height, block.height);
    const size_t first_row = region.offset[2] * row_count + region.offset[1] / block.height;
    const size_t first_block = first_row * column_count + region.offset[0] / block.width;

    const size_t channel_size = DataType{DescribeTexels(desc.format).dtype}.GetSize();
    std::vector<int32_t> shape = ListRegionShape(desc, region.extent);
    std::vector<int32_t> strides =
        DescribeContiguousStrides(ListRegionShape(desc, level), channel_size);
    if (dtype.GetComponentCount() > 1)
    {
        shape.pop_back();
        strides.pop_back();
    }

    const AnyArray& words = texels.words;
    const size_t offset =
        words.GetOffset() + MeasureEarlierLevels(desc, region.level) + first_block * block.size;
    return AnyArray(words.GetBuffer(), dtype, std::move(shape), std::move(strides), offset);
}

void UpdateDecodedBlocks(
    const SoftwareTexels& texels,
    const TextureDesc& desc,
    const TextureRegion& region,
    const Stream& stream
)
{
    if (!texels.decoded_blocks)
        return;

    const TextureDesc decoded = DescribeDecodedTexture(desc);
    const TextureExtent level = DescribeLevelExtent(desc, region.level);
    const TexelBlock block = DescribeTexelBlock(desc.format);
    const std::array<uint32_t, 3> count = {
        CountBlocks(region.extent.width, block.width),
        CountBlocks(region.extent.height, block.height),
        region.extent.depth
    };

    const AnyArray& blocks = texels.words;
    const AnyArray& decoded_blocks = *texels.decoded_blocks;
    const BlockRegion block_region = {
        blocks.GetPtr() + MeasureEarlierLevels(desc, region.level),
        decoded_blocks.GetPtr() + MeasureEarlierLevels(decoded, region.level),
        static_cast<int32_t>(level.width),
        static_cast<int32_t>(level.height),
        {static_cast<int32_t>(region.offset[0] / block.width),
         static_cast<int32_t>(region.offset[1] / block.height),
         static_cast<int32_t>(region.offset[2])},
        {static_cast<int32_t>(count[0]),
         static_cast<int32_t>(count[1]),
         static_cast<int32_t>(count[2])},
        DescribeTexels(desc.format).block_encoding,
        block.size,
        DescribeViewFormat(decoded.format)
    };
    Launch(chrono_compute::DecodeBlocks, count, {block_region}, stream);
}

uint64_t IdentifyTexels(const Texels& texels)
{
    if (const auto* hardware = std::get_if<HardwareTexels>(&texels))
        return reinterpret_cast<uintptr_t>(hardware->texture.get());
    const AnyArray& words = std::get<SoftwareTexels>(texels).words;
    return words.GetPtr();
}

}  // namespace chrono_compute
