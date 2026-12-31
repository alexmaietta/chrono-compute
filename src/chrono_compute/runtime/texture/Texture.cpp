// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/texture/Texture.h"

#include <array>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Buffer.h"
#include "chrono_compute/runtime/device/StreamState.h"
#include "chrono_compute/runtime/texture/TexelStorage.h"
#include "chrono_compute/runtime/texture/Texels.h"

namespace chrono_compute {

namespace {

int32_t CountTexelAxes(TextureDimension dimension)
{
    if (dimension == TextureDimension::Texture1D)
        return 1;
    return dimension == TextureDimension::Texture3D ? 3 : 2;
}

TextureDesc DescribeOwnedTexture(TextureDimension dimension, const TextureLayout& layout)
{
    constexpr uint32_t cube_face_count = 6;
    const bool is_cube = dimension == TextureDimension::TextureCube;

    const TextureUsage usage =
        TextureUsage::Sampled | TextureUsage::CopySource | TextureUsage::CopyTarget;

    const std::optional<TextureFormat>& chosen = layout.allocation.format;
    const TextureFormat format = chosen ? *chosen : ChooseFormat(layout.dtype, layout.num_channels);
    if (format == TextureFormat::D32Float)
        throw ArgumentError("Depth textures come from render targets, not from a format");
    if (IsCompressed(format) && layout.allocation.surface_access)
        throw ArgumentError("Kernels can't write compressed textures");

    TextureDesc desc = {
        dimension,
        layout.width,
        is_cube ? layout.width : layout.height,
        layout.depth,
        is_cube ? cube_face_count : 1,
        layout.allocation.num_mip_levels,
        format,
        layout.allocation.surface_access ? usage | TextureUsage::Storage : usage
    };
    if (desc.mip_count == 0)
        desc.mip_count = CountFullMipChain(desc);
    return desc;
}

SamplerDesc DescribeSampler(const TextureDesc& desc, const TextureSampling& sampling)
{
    const bool holds_integers = HoldsIntegers(desc.format);
    const TextureFilterMode default_filter =
        holds_integers ? TextureFilterMode::Closest : TextureFilterMode::Linear;
    const TextureFilterMode filter_mode = sampling.filter_mode.value_or(default_filter);
    const TextureFilterMode mip_filter_mode = sampling.mip_filter_mode.value_or(default_filter);
    const bool is_mipmapped = desc.mip_count > 1;

    if (holds_integers && filter_mode != TextureFilterMode::Closest)
        throw ArgumentError("32-bit integer textures need the closest filter mode");
    if (holds_integers && is_mipmapped && mip_filter_mode != TextureFilterMode::Closest)
        throw ArgumentError("Mipmapped 32-bit integer textures need the closest mip filter mode");

    const bool blends_levels = !holds_integers || is_mipmapped;
    return {
        filter_mode,
        blends_levels ? mip_filter_mode : TextureFilterMode::Closest,
        sampling.address_modes,
        holds_integers ? BorderTexels::Integer : BorderTexels::Float,
    };
}

const TextureDesc& RequireHardwareMode(const TextureDesc& desc, const TextureSampling& sampling)
{
    if (sampling.mode == TextureMode::Software)
        throw ArgumentError("Wrapped textures keep their texels in the hardware");
    return desc;
}

uint32_t DescribeAddressBits(TextureAddressMode mode)
{
    switch (mode)
    {
    case TextureAddressMode::Wrap:
        return wrap_address;
    case TextureAddressMode::Clamp:
        return clamp_address;
    case TextureAddressMode::Mirror:
        return mirror_address;
    case TextureAddressMode::Border:
        return border_address;
    }
    throw ArgumentError("Unknown texture address mode {}", static_cast<int>(mode));
}

uint32_t DescribeViewSampling(
    const SamplerDesc& sampler,
    bool normalized_coords,
    uint32_t level_count
)
{
    uint32_t sampling = level_count << level_count_shift;
    if (normalized_coords)
        sampling |= normalized_coords_flag;
    if (sampler.filter_mode == TextureFilterMode::Linear)
        sampling |= linear_filter_flag;
    if (sampler.mip_filter_mode == TextureFilterMode::Linear)
        sampling |= linear_mip_filter_flag;
    for (uint32_t axis = 0; axis < sampler.address_modes.size(); ++axis)
    {
        const uint32_t mode = DescribeAddressBits(sampler.address_modes[axis]);
        sampling |= mode << (address_mode_shift + axis * address_mode_width);
    }
    return sampling;
}

TextureLayout DescribeDataLayout(
    const AnyArray& data,
    TextureDimension dimension,
    const TextureAllocation& allocation
)
{
    const std::vector<int32_t> shape = ListTexelShape(data);
    const bool is_cube = dimension == TextureDimension::TextureCube;
    const size_t axis_count = static_cast<size_t>(CountTexelAxes(dimension)) + (is_cube ? 1 : 0);
    const bool has_channel_axis = shape.size() == axis_count + 1;
    if (shape.size() != axis_count && !has_channel_axis)
        throw ArgumentError(
            "This texture's texels have {} axes and an optional channel axis, not the shape {}",
            axis_count,
            FormatShape(shape)
        );

    TextureLayout layout;
    layout.num_channels = has_channel_axis ? shape.back() : 1;
    layout.dtype = data.GetDtype().scalar_type;
    layout.allocation = allocation;

    const std::optional<TextureFormat>& chosen = allocation.format;
    const TexelBlock block =
        DescribeTexelBlock(chosen ? *chosen : ChooseFormat(layout.dtype, layout.num_channels));
    const auto axis_from_end = [&](size_t position) {
        return static_cast<uint32_t>(shape[axis_count - position]);
    };
    layout.width = axis_from_end(1) * block.width;
    layout.height = axis_count > 1 ? axis_from_end(2) * block.height : 1;
    layout.depth = dimension == TextureDimension::Texture3D ? axis_from_end(3) : 1;
    return layout;
}

}  // namespace

Texture::Texture(
    const Device& device,
    std::unique_ptr<ITexture> texture,
    const TextureSampling& sampling
)
    : m_device(device),
      m_desc(RequireHardwareMode(texture->GetDesc(), sampling)),
      m_sampler(DescribeSampler(m_desc, sampling)),
      m_normalized_coords(sampling.normalized_coords),
      m_texels(WrapHardwareTexels(device, device.AdoptResource(std::move(texture)), m_sampler))
{
}

Texture::Texture(const Device& device, const TextureDesc& desc, const TextureSampling& sampling)
    : Texture(device, device.GetBackend().CreateTexture(desc), sampling)
{
}

Texture::Texture(
    const Device& device,
    TextureDimension dimension,
    const TextureLayout& layout,
    const TextureSampling& sampling
)
    : m_device(device),
      m_desc(DescribeOwnedTexture(dimension, layout)),
      m_sampler(DescribeSampler(m_desc, sampling)),
      m_normalized_coords(sampling.normalized_coords),
      m_texels(CreateTexels(device, m_desc, sampling, m_sampler))
{
}

Texture::Texture(
    const Stream& stream,
    TextureDimension dimension,
    const TextureLayout& layout,
    const TextureSampling& sampling
)
    : Texture(stream.GetDevice(), dimension, layout, sampling)
{
    if (layout.allocation.requires_grad)
        m_grads = CreateGradTexels(m_desc, stream);
    Clear(stream);
}

Texture::Texture(
    const AnyArray& data,
    TextureDimension dimension,
    const Stream& stream,
    const TextureAllocation& allocation,
    const TextureSampling& sampling
)
    : Texture(
          data.GetDevice(),
          dimension,
          DescribeDataLayout(data, dimension, allocation),
          sampling
      )
{
    if (allocation.requires_grad || data.RequiresGrad())
        m_grads = CreateGradTexels(m_desc, stream);
    if (IsCompressed(GetFormat()))
    {
        Clear(stream);
        CopyFrom(data, stream);
        return;
    }

    CopyFrom(data, stream);
    if (CanDownsampleInPlace())
        DownsampleInPlace(stream);
    else
        DownsampleThroughScratch(data.Detach(), stream);
    RecordMips(stream);
}

const Device& Texture::GetDevice() const
{
    return m_device;
}

TextureDimension Texture::GetDimension() const
{
    return m_desc.dimension;
}

int32_t Texture::GetNdim() const
{
    return CountTexelAxes(GetDimension());
}

uint32_t Texture::GetWidth() const
{
    return m_desc.width;
}

uint32_t Texture::GetHeight() const
{
    return m_desc.height;
}

uint32_t Texture::GetDepth() const
{
    return m_desc.depth;
}

uint32_t Texture::GetLayerCount() const
{
    return m_desc.layer_count;
}

int32_t Texture::GetNumChannels() const
{
    return DescribeTexels(GetFormat()).num_channels;
}

DataType Texture::GetDtype() const
{
    return {DescribeTexels(GetFormat()).dtype};
}

uint32_t Texture::GetNumMipLevels() const
{
    return m_desc.mip_count;
}

bool Texture::IsMipmapped() const
{
    return GetNumMipLevels() > 1;
}

TextureFormat Texture::GetFormat() const
{
    return m_desc.format;
}

TextureUsage Texture::GetUsage() const
{
    return m_desc.usage;
}

size_t Texture::GetSize() const
{
    return MeasureTexture(m_desc);
}

TextureFilterMode Texture::GetFilterMode() const
{
    return m_sampler.filter_mode;
}

TextureFilterMode Texture::GetMipFilterMode() const
{
    return m_sampler.mip_filter_mode;
}

TextureAddressMode Texture::GetAddressModeU() const
{
    return m_sampler.address_modes[0];
}

TextureAddressMode Texture::GetAddressModeV() const
{
    return m_sampler.address_modes[1];
}

TextureAddressMode Texture::GetAddressModeW() const
{
    return m_sampler.address_modes[2];
}

bool Texture::GetNormalizedCoords() const
{
    return m_normalized_coords;
}

TextureMode Texture::GetMode() const
{
    return std::holds_alternative<SoftwareTexels>(m_texels) ? TextureMode::Software
                                                            : TextureMode::Hardware;
}

const TextureDesc& Texture::GetDesc() const
{
    return m_desc;
}

ITexture& Texture::GetBackend() const
{
    const auto* hardware = std::get_if<HardwareTexels>(&m_texels);
    if (!hardware)
        throw ArgumentError(
            "A software texture keeps its texels in an array, not a backend texture"
        );
    return *hardware->texture;
}

uint64_t Texture::GetSampledHandle() const
{
    const auto* hardware = std::get_if<HardwareTexels>(&m_texels);
    if (!hardware || !hardware->sampled_texture)
        throw ArgumentError("Only a hardware texture made for sampling has a sampled handle");
    return (*hardware->sampled_texture)->GetHandle();
}

bool Texture::SharesTexels(const Texture& other) const
{
    return IdentifyTexels(m_texels) == IdentifyTexels(other.m_texels);
}

Texture Texture::WithSampling(const TextureSampling& sampling) const
{
    Texture sampled = *this;
    sampled.ChangeSampling(sampling);
    return sampled;
}

void Texture::ChangeSampling(const TextureSampling& sampling)
{
    if (sampling.mode && *sampling.mode != GetMode())
        throw ArgumentError("Sampling a texture differently doesn't move its texels");

    m_sampler = DescribeSampler(m_desc, sampling);
    m_normalized_coords = sampling.normalized_coords;
    if (auto* hardware = std::get_if<HardwareTexels>(&m_texels))
        hardware->sampled_texture = CreateSampledTexture(m_device, *hardware->texture, m_sampler);
}

bool Texture::RequiresGrad() const
{
    return m_grads.has_value();
}

std::optional<AnyArray> Texture::GetGrad(uint32_t level) const
{
    if (level >= GetNumMipLevels())
        throw ArgumentError("The texture has {} levels, not a level {}", GetNumMipLevels(), level);
    return ViewGrad(DescribeLevelRegion(m_desc, level), dtype_for<float>);
}

std::optional<AnyArray> Texture::GetGradTexels() const
{
    if (!m_grads)
        return std::nullopt;
    const AnyArray& words = m_grads->words;
    return words.View(dtype_for<float>);
}

std::optional<AnyArray> Texture::ViewGrad(const TextureRegion& region, const DataType& dtype) const
{
    if (!m_grads)
        return std::nullopt;
    return ViewRegion(*m_grads, DescribeGradTexture(m_desc), region, dtype);
}

TextureBinding Texture::DescribeBinding() const
{
    const uint64_t grads = m_grads ? m_grads->words.GetPtr().address : no_grads;
    const uint32_t format = DescribeViewFormat(GetFormat());
    const uint32_t sampling =
        DescribeViewSampling(m_sampler, m_normalized_coords, GetNumMipLevels());
    if (const auto* software = std::get_if<SoftwareTexels>(&m_texels))
    {
        const AnyArray& words =
            software->decoded_blocks ? *software->decoded_blocks : software->words;
        const bool is_writable = HasUsage(GetUsage(), TextureUsage::Storage);
        const uint64_t surfaces = is_writable ? words.GetPtr() : no_surfaces;
        const uint32_t decoded_format = DescribeViewFormat(DescribeDecodedTexture(m_desc).format);
        return {words.GetPtr(), surfaces, grads, decoded_format, sampling | software_texels_flag};
    }

    const HardwareTexels& hardware = std::get<HardwareTexels>(m_texels);
    if (!hardware.sampled_texture)
        throw ArgumentError("Only a texture made for sampling has a view for kernels");
    const uint64_t surfaces =
        hardware.storage_texture ? (*hardware.storage_texture)->GetFirstLevelHandle() : no_surfaces;
    return {(*hardware.sampled_texture)->GetHandle(), surfaces, grads, format, sampling};
}

void Texture::Clear(const Stream& stream)
{
    if (auto* software = std::get_if<SoftwareTexels>(&m_texels))
    {
        software->words.Fill(0, stream);
        for (uint32_t level = 0; level < m_desc.mip_count; ++level)
            UpdateDecodedBlocks(*software, m_desc, DescribeLevelRegion(m_desc, level), stream);
        return;
    }

    ITexture& texture = *std::get<HardwareTexels>(m_texels).texture;
    if (!IsCompressed(GetFormat()))
    {
        stream.m_state->ClearTexture(texture);
        return;
    }

    const uint8_t zero = 0;
    const Buffer zeros(m_device, MeasureLevel(m_desc, 0));
    zeros.Fill(0, zeros.GetSize(), &zero, sizeof(zero), stream);
    for (uint32_t level = 0; level < m_desc.mip_count; ++level)
        stream.m_state->CopyBufferToTexture(
            {zeros.GetBackend(), 0, texture, DescribeLevelRegion(m_desc, level)}
        );
}

void Texture::RequireUsage(TextureUsage usage, const char* action) const
{
    if (!HasUsage(GetUsage(), usage))
        throw ArgumentError("The texture's usage doesn't allow {}", action);
}

}  // namespace chrono_compute
