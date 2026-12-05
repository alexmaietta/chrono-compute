// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/memory/texture.h"

#include <iterator>
#include <string>
#include <utility>

#include "chrono_compute/device/device.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::device {
namespace {

struct FormatEntry {
    Format format;
    std::string_view name;
    FormatInfo info;
};

constexpr FormatEntry kFormats[] = {
    {Format::R8Unorm, "R8Unorm", {1, 1, 1, 1, 1, FormatEncoding::Unorm, false, false}},
    {Format::R8Snorm, "R8Snorm", {1, 1, 1, 1, 1, FormatEncoding::Snorm, false, false}},
    {Format::R8Uint, "R8Uint", {1, 1, 1, 1, 1, FormatEncoding::Uint, false, false}},
    {Format::R8Sint, "R8Sint", {1, 1, 1, 1, 1, FormatEncoding::Sint, false, false}},
    {Format::Rg8Unorm, "Rg8Unorm", {1, 1, 1, 2, 2, FormatEncoding::Unorm, false, false}},
    {Format::Rg8Snorm, "Rg8Snorm", {1, 1, 1, 2, 2, FormatEncoding::Snorm, false, false}},
    {Format::Rg8Uint, "Rg8Uint", {1, 1, 1, 2, 2, FormatEncoding::Uint, false, false}},
    {Format::Rg8Sint, "Rg8Sint", {1, 1, 1, 2, 2, FormatEncoding::Sint, false, false}},
    {Format::Rgba8Unorm, "Rgba8Unorm", {1, 1, 1, 4, 4, FormatEncoding::Unorm, false, false}},
    {Format::Rgba8Snorm, "Rgba8Snorm", {1, 1, 1, 4, 4, FormatEncoding::Snorm, false, false}},
    {Format::Rgba8Uint, "Rgba8Uint", {1, 1, 1, 4, 4, FormatEncoding::Uint, false, false}},
    {Format::Rgba8Sint, "Rgba8Sint", {1, 1, 1, 4, 4, FormatEncoding::Sint, false, false}},
    {Format::Rgba8Srgb, "Rgba8Srgb", {1, 1, 1, 4, 4, FormatEncoding::Unorm, true, false}},
    {Format::R16Unorm, "R16Unorm", {1, 1, 1, 2, 1, FormatEncoding::Unorm, false, false}},
    {Format::R16Snorm, "R16Snorm", {1, 1, 1, 2, 1, FormatEncoding::Snorm, false, false}},
    {Format::R16Uint, "R16Uint", {1, 1, 1, 2, 1, FormatEncoding::Uint, false, false}},
    {Format::R16Sint, "R16Sint", {1, 1, 1, 2, 1, FormatEncoding::Sint, false, false}},
    {Format::R16Float, "R16Float", {1, 1, 1, 2, 1, FormatEncoding::Float, false, false}},
    {Format::Rg16Unorm, "Rg16Unorm", {1, 1, 1, 4, 2, FormatEncoding::Unorm, false, false}},
    {Format::Rg16Snorm, "Rg16Snorm", {1, 1, 1, 4, 2, FormatEncoding::Snorm, false, false}},
    {Format::Rg16Uint, "Rg16Uint", {1, 1, 1, 4, 2, FormatEncoding::Uint, false, false}},
    {Format::Rg16Sint, "Rg16Sint", {1, 1, 1, 4, 2, FormatEncoding::Sint, false, false}},
    {Format::Rg16Float, "Rg16Float", {1, 1, 1, 4, 2, FormatEncoding::Float, false, false}},
    {Format::Rgba16Unorm, "Rgba16Unorm", {1, 1, 1, 8, 4, FormatEncoding::Unorm, false, false}},
    {Format::Rgba16Snorm, "Rgba16Snorm", {1, 1, 1, 8, 4, FormatEncoding::Snorm, false, false}},
    {Format::Rgba16Uint, "Rgba16Uint", {1, 1, 1, 8, 4, FormatEncoding::Uint, false, false}},
    {Format::Rgba16Sint, "Rgba16Sint", {1, 1, 1, 8, 4, FormatEncoding::Sint, false, false}},
    {Format::Rgba16Float, "Rgba16Float", {1, 1, 1, 8, 4, FormatEncoding::Float, false, false}},
    {Format::Bgra8Unorm, "Bgra8Unorm", {1, 1, 1, 4, 4, FormatEncoding::Unorm, false, false}},
    {Format::Bgra8Srgb, "Bgra8Srgb", {1, 1, 1, 4, 4, FormatEncoding::Unorm, true, false}},
    {Format::R32Uint, "R32Uint", {1, 1, 1, 4, 1, FormatEncoding::Uint, false, false}},
    {Format::R32Sint, "R32Sint", {1, 1, 1, 4, 1, FormatEncoding::Sint, false, false}},
    {Format::R32Float, "R32Float", {1, 1, 1, 4, 1, FormatEncoding::Float, false, false}},
    {Format::Rg32Uint, "Rg32Uint", {1, 1, 1, 8, 2, FormatEncoding::Uint, false, false}},
    {Format::Rg32Sint, "Rg32Sint", {1, 1, 1, 8, 2, FormatEncoding::Sint, false, false}},
    {Format::Rg32Float, "Rg32Float", {1, 1, 1, 8, 2, FormatEncoding::Float, false, false}},
    {Format::Rgba32Uint, "Rgba32Uint", {1, 1, 1, 16, 4, FormatEncoding::Uint, false, false}},
    {Format::Rgba32Sint, "Rgba32Sint", {1, 1, 1, 16, 4, FormatEncoding::Sint, false, false}},
    {Format::Rgba32Float, "Rgba32Float", {1, 1, 1, 16, 4, FormatEncoding::Float, false, false}},
    {Format::Rgb10A2Unorm, "Rgb10A2Unorm", {1, 1, 1, 4, 4, FormatEncoding::Unorm, false, false}},
    {Format::Rgb10A2Uint, "Rgb10A2Uint", {1, 1, 1, 4, 4, FormatEncoding::Uint, false, false}},
    {Format::Rg11B10Float, "Rg11B10Float", {1, 1, 1, 4, 3, FormatEncoding::Float, false, false}},
    {Format::Rgb9E5Float, "Rgb9E5Float", {1, 1, 1, 4, 3, FormatEncoding::Float, false, false}},
    {Format::D16Unorm, "D16Unorm", {1, 1, 1, 2, 1, FormatEncoding::Depth, false, false}},
    {Format::D32Float, "D32Float", {1, 1, 1, 4, 1, FormatEncoding::Depth, false, false}},
    {Format::D24UnormS8Uint,
     "D24UnormS8Uint",
     {1, 1, 1, 4, 2, FormatEncoding::DepthStencil, false, false}},
    {Format::D32FloatS8Uint,
     "D32FloatS8Uint",
     {1, 1, 1, 8, 2, FormatEncoding::DepthStencil, false, false}},
    {Format::Bc1Unorm, "Bc1Unorm", {4, 4, 1, 8, 4, FormatEncoding::Unorm, false, true}},
    {Format::Bc1Srgb, "Bc1Srgb", {4, 4, 1, 8, 4, FormatEncoding::Unorm, true, true}},
    {Format::Bc2Unorm, "Bc2Unorm", {4, 4, 1, 16, 4, FormatEncoding::Unorm, false, true}},
    {Format::Bc2Srgb, "Bc2Srgb", {4, 4, 1, 16, 4, FormatEncoding::Unorm, true, true}},
    {Format::Bc3Unorm, "Bc3Unorm", {4, 4, 1, 16, 4, FormatEncoding::Unorm, false, true}},
    {Format::Bc3Srgb, "Bc3Srgb", {4, 4, 1, 16, 4, FormatEncoding::Unorm, true, true}},
    {Format::Bc4Unorm, "Bc4Unorm", {4, 4, 1, 8, 1, FormatEncoding::Unorm, false, true}},
    {Format::Bc4Snorm, "Bc4Snorm", {4, 4, 1, 8, 1, FormatEncoding::Snorm, false, true}},
    {Format::Bc5Unorm, "Bc5Unorm", {4, 4, 1, 16, 2, FormatEncoding::Unorm, false, true}},
    {Format::Bc5Snorm, "Bc5Snorm", {4, 4, 1, 16, 2, FormatEncoding::Snorm, false, true}},
    {Format::Bc6hUfloat, "Bc6hUfloat", {4, 4, 1, 16, 3, FormatEncoding::Float, false, true}},
    {Format::Bc6hSfloat, "Bc6hSfloat", {4, 4, 1, 16, 3, FormatEncoding::Float, false, true}},
    {Format::Bc7Unorm, "Bc7Unorm", {4, 4, 1, 16, 4, FormatEncoding::Unorm, false, true}},
    {Format::Bc7Srgb, "Bc7Srgb", {4, 4, 1, 16, 4, FormatEncoding::Unorm, true, true}},
    {Format::Etc2Rgb8Unorm, "Etc2Rgb8Unorm", {4, 4, 1, 8, 3, FormatEncoding::Unorm, false, true}},
    {Format::Etc2Rgb8Srgb, "Etc2Rgb8Srgb", {4, 4, 1, 8, 3, FormatEncoding::Unorm, true, true}},
    {Format::Etc2Rgb8A1Unorm,
     "Etc2Rgb8A1Unorm",
     {4, 4, 1, 8, 4, FormatEncoding::Unorm, false, true}},
    {Format::Etc2Rgb8A1Srgb, "Etc2Rgb8A1Srgb", {4, 4, 1, 8, 4, FormatEncoding::Unorm, true, true}},
    {Format::Etc2Rgba8Unorm,
     "Etc2Rgba8Unorm",
     {4, 4, 1, 16, 4, FormatEncoding::Unorm, false, true}},
    {Format::Etc2Rgba8Srgb, "Etc2Rgba8Srgb", {4, 4, 1, 16, 4, FormatEncoding::Unorm, true, true}},
    {Format::EacR11Unorm, "EacR11Unorm", {4, 4, 1, 8, 1, FormatEncoding::Unorm, false, true}},
    {Format::EacR11Snorm, "EacR11Snorm", {4, 4, 1, 8, 1, FormatEncoding::Snorm, false, true}},
    {Format::EacRg11Unorm, "EacRg11Unorm", {4, 4, 1, 16, 2, FormatEncoding::Unorm, false, true}},
    {Format::EacRg11Snorm, "EacRg11Snorm", {4, 4, 1, 16, 2, FormatEncoding::Snorm, false, true}},
    {Format::Astc4x4Unorm, "Astc4x4Unorm", {4, 4, 1, 16, 4, FormatEncoding::Unorm, false, true}},
    {Format::Astc4x4Srgb, "Astc4x4Srgb", {4, 4, 1, 16, 4, FormatEncoding::Unorm, true, true}},
    {Format::Astc5x4Unorm, "Astc5x4Unorm", {5, 4, 1, 16, 4, FormatEncoding::Unorm, false, true}},
    {Format::Astc5x4Srgb, "Astc5x4Srgb", {5, 4, 1, 16, 4, FormatEncoding::Unorm, true, true}},
    {Format::Astc5x5Unorm, "Astc5x5Unorm", {5, 5, 1, 16, 4, FormatEncoding::Unorm, false, true}},
    {Format::Astc5x5Srgb, "Astc5x5Srgb", {5, 5, 1, 16, 4, FormatEncoding::Unorm, true, true}},
    {Format::Astc6x5Unorm, "Astc6x5Unorm", {6, 5, 1, 16, 4, FormatEncoding::Unorm, false, true}},
    {Format::Astc6x5Srgb, "Astc6x5Srgb", {6, 5, 1, 16, 4, FormatEncoding::Unorm, true, true}},
    {Format::Astc6x6Unorm, "Astc6x6Unorm", {6, 6, 1, 16, 4, FormatEncoding::Unorm, false, true}},
    {Format::Astc6x6Srgb, "Astc6x6Srgb", {6, 6, 1, 16, 4, FormatEncoding::Unorm, true, true}},
    {Format::Astc8x5Unorm, "Astc8x5Unorm", {8, 5, 1, 16, 4, FormatEncoding::Unorm, false, true}},
    {Format::Astc8x5Srgb, "Astc8x5Srgb", {8, 5, 1, 16, 4, FormatEncoding::Unorm, true, true}},
    {Format::Astc8x6Unorm, "Astc8x6Unorm", {8, 6, 1, 16, 4, FormatEncoding::Unorm, false, true}},
    {Format::Astc8x6Srgb, "Astc8x6Srgb", {8, 6, 1, 16, 4, FormatEncoding::Unorm, true, true}},
    {Format::Astc8x8Unorm, "Astc8x8Unorm", {8, 8, 1, 16, 4, FormatEncoding::Unorm, false, true}},
    {Format::Astc8x8Srgb, "Astc8x8Srgb", {8, 8, 1, 16, 4, FormatEncoding::Unorm, true, true}},
    {Format::Astc10x5Unorm, "Astc10x5Unorm", {10, 5, 1, 16, 4, FormatEncoding::Unorm, false, true}},
    {Format::Astc10x5Srgb, "Astc10x5Srgb", {10, 5, 1, 16, 4, FormatEncoding::Unorm, true, true}},
    {Format::Astc10x6Unorm, "Astc10x6Unorm", {10, 6, 1, 16, 4, FormatEncoding::Unorm, false, true}},
    {Format::Astc10x6Srgb, "Astc10x6Srgb", {10, 6, 1, 16, 4, FormatEncoding::Unorm, true, true}},
    {Format::Astc10x8Unorm, "Astc10x8Unorm", {10, 8, 1, 16, 4, FormatEncoding::Unorm, false, true}},
    {Format::Astc10x8Srgb, "Astc10x8Srgb", {10, 8, 1, 16, 4, FormatEncoding::Unorm, true, true}},
    {Format::Astc10x10Unorm,
     "Astc10x10Unorm",
     {10, 10, 1, 16, 4, FormatEncoding::Unorm, false, true}},
    {Format::Astc10x10Srgb, "Astc10x10Srgb", {10, 10, 1, 16, 4, FormatEncoding::Unorm, true, true}},
    {Format::Astc12x10Unorm,
     "Astc12x10Unorm",
     {12, 10, 1, 16, 4, FormatEncoding::Unorm, false, true}},
    {Format::Astc12x10Srgb, "Astc12x10Srgb", {12, 10, 1, 16, 4, FormatEncoding::Unorm, true, true}},
    {Format::Astc12x12Unorm,
     "Astc12x12Unorm",
     {12, 12, 1, 16, 4, FormatEncoding::Unorm, false, true}},
    {Format::Astc12x12Srgb, "Astc12x12Srgb", {12, 12, 1, 16, 4, FormatEncoding::Unorm, true, true}},
};

static_assert(std::size(kFormats) == kFormatCount, "every format has one table entry");

const FormatEntry& FindFormat(Format format) {
    const auto index = size_t(format);
    if (index >= kFormatCount || kFormats[index].format != format) {
        throw util::Error("format " + std::to_string(index) + " has no table entry");
    }
    return kFormats[index];
}

} // namespace

FormatInfo DescribeFormat(Format format) {
    return FindFormat(format).info;
}

std::string_view FormatName(Format format) {
    return FindFormat(format).name;
}

Sampler::Sampler(Ref<Device> device, SamplerDesc desc)
    : m_device(std::move(device)), m_desc(desc) {}

Sampler::~Sampler() = default;

Device& Sampler::GetDevice() const {
    return *m_device;
}

const SamplerDesc& Sampler::Desc() const {
    return m_desc;
}

Texture::Texture(Ref<Device> device, TextureDesc desc)
    : m_device(std::move(device)), m_desc(std::move(desc)) {}

Texture::~Texture() = default;

Device& Texture::GetDevice() const {
    return *m_device;
}

const TextureDesc& Texture::Desc() const {
    return m_desc;
}

SampledHandle Texture::Sampled(const Sampler&, const TextureView&) const {
    util::ThrowUnimplemented("Texture::Sampled");
}

StorageHandle Texture::Storage(uint32_t, const TextureView&) const {
    util::ThrowUnimplemented("Texture::Storage");
}

ExportedMemory Texture::Export() const {
    util::ThrowUnimplemented("Texture::Export");
}

} // namespace chrono_compute::device
