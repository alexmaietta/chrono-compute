// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cuda_hip/DriverSampledTexture.h"

#include <utility>

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

namespace {

int DescribeFilter(TextureFilterMode mode)
{
    constexpr int point = 0;
    constexpr int linear = 1;
    return mode == TextureFilterMode::Linear ? linear : point;
}

int DescribeAddressMode(TextureAddressMode mode)
{
    constexpr int wrap = 0;
    constexpr int clamp = 1;
    constexpr int mirror = 2;
    constexpr int border = 3;
    switch (mode)
    {
    case TextureAddressMode::Wrap:
        return wrap;
    case TextureAddressMode::Clamp:
        return clamp;
    case TextureAddressMode::Mirror:
        return mirror;
    case TextureAddressMode::Border:
        return border;
    }
    throw ArgumentError("Unknown texture address mode {}", static_cast<int>(mode));
}

bool HoldsSrgb(TextureFormat format)
{
    switch (format)
    {
    case TextureFormat::Rgba8UnormSrgb:
    case TextureFormat::Bc1RgbaUnormSrgb:
    case TextureFormat::Bc2RgbaUnormSrgb:
    case TextureFormat::Bc3RgbaUnormSrgb:
    case TextureFormat::Bc7RgbaUnormSrgb:
        return true;
    default:
        return false;
    }
}

unsigned DescribeFlags(const TextureDesc& desc)
{
    constexpr unsigned normalized_coordinates = 0x02;
    constexpr unsigned decodes_srgb = 0x10;
    constexpr unsigned seamless_cube = 0x40;

    unsigned flags = normalized_coordinates;
    if (HoldsSrgb(desc.format))
        flags |= decodes_srgb;
    if (desc.dimension == TextureDimension::TextureCube)
        flags |= seamless_cube;
    return flags;
}

DriverSamplerDesc DescribeSampler(const TextureDesc& texture, const SamplerDesc& desc)
{
    DriverSamplerDesc sampler = {};
    for (size_t axis = 0; axis < desc.address_modes.size(); ++axis)
        sampler.address_modes[axis] = DescribeAddressMode(desc.address_modes[axis]);
    sampler.filter_mode = DescribeFilter(desc.filter_mode);
    sampler.mip_filter_mode = DescribeFilter(desc.mip_filter_mode);
    sampler.last_level = static_cast<float>(texture.mip_count - 1);
    sampler.flags = DescribeFlags(texture);
    return sampler;
}

}  // namespace

DriverSampledTexture::DriverSampledTexture(
    std::shared_ptr<const DriverContext> context,
    const DriverTexture& texture,
    const SamplerDesc& desc
)
    : m_context(std::move(context)),
      m_desc(desc)
{
    if (!HasUsage(texture.GetDesc().usage, TextureUsage::Sampled))
        throw ArgumentError("Only a texture made for sampling can be sampled");

    const DriverResourceDesc levels = texture.DescribeLevels();
    const DriverSamplerDesc sampler = DescribeSampler(texture.GetDesc(), desc);
    const void* const every_level = nullptr;
    m_context->Call(
        m_context->GetApi().textures->create_texture, &m_handle, &levels, &sampler, every_level
    );
}

DriverSampledTexture::~DriverSampledTexture()
{
    m_context->CallOrWarn(m_context->GetApi().textures->destroy_texture, m_handle);
}

const SamplerDesc& DriverSampledTexture::GetSamplerDesc() const
{
    return m_desc;
}

uint64_t DriverSampledTexture::GetHandle() const
{
    return m_handle;
}

}  // namespace chrono_compute
