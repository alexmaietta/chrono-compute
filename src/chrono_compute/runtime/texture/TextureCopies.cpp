// SPDX-License-Identifier: BSD-3-Clause

#include <array>
#include <cstdint>
#include <variant>
#include <vector>

#include "chrono_compute/runtime/array/tape/TapeRecording.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/StreamState.h"
#include "chrono_compute/runtime/texture/TexelStorage.h"
#include "chrono_compute/runtime/texture/Texels.h"
#include "chrono_compute/runtime/texture/Texture.h"

namespace chrono_compute {

namespace {

DataType ChooseGradDtype(const AnyArray& texels)
{
    return texels.RequiresGrad() ? texels.GetDtype() : dtype_for<float>;
}

}  // namespace

void Texture::CopyFrom(
    const AnyArray& source,
    const Stream& stream,
    uint32_t level,
    const std::array<uint32_t, 3>& offset
) const
{
    RequireSameDevice(m_device, stream.GetDevice());
    RequireUsage(TextureUsage::CopyTarget, "copying into it");
    const TextureRegion region = LocateRegion(source, level, offset);

    Upload(source.Detach(), region, stream);
    RecordGradientCopy(ViewGrad(region, ChooseGradDtype(source)), source.GetGrad(), stream);
}

void Texture::CopyFrom(const Texture& source, const Stream& stream) const
{
    RequireSameDevice(m_device, source.GetDevice());
    RequireSameDevice(m_device, stream.GetDevice());
    if (IdentifyTexels(m_texels) == IdentifyTexels(source.m_texels))
        throw ArgumentError("A texture can't copy into itself");
    RequireUsage(TextureUsage::CopyTarget, "copying into it");
    source.RequireUsage(TextureUsage::CopySource, "copying out of it");

    const TextureDesc& target_desc = m_desc;
    const TextureDesc& source_desc = source.m_desc;
    const bool is_same_shape =
        target_desc.dimension == source_desc.dimension && target_desc.width == source_desc.width &&
        target_desc.height == source_desc.height && target_desc.depth == source_desc.depth &&
        target_desc.layer_count == source_desc.layer_count &&
        target_desc.mip_count == source_desc.mip_count && target_desc.format == source_desc.format;
    if (!is_same_shape)
        throw ArgumentError(
            "Textures copy only into textures of the same shape, levels and format"
        );
    RecordGradientCopy(GetGradTexels(), source.GetGradTexels(), stream);

    const auto* hardware_source = std::get_if<HardwareTexels>(&source.m_texels);
    const auto* hardware_target = std::get_if<HardwareTexels>(&m_texels);
    if (hardware_source && hardware_target)
    {
        stream.m_state->CopyTextureToTexture(
            {*hardware_source->texture, *hardware_target->texture}
        );
        return;
    }
    for (uint32_t level = 0; level < m_desc.mip_count; ++level)
        CopyLevelFrom(source, level, stream);
}

void Texture::CopyTo(
    const AnyArray& target,
    const Stream& stream,
    uint32_t level,
    const std::array<uint32_t, 3>& offset
) const
{
    RequireSameDevice(m_device, stream.GetDevice());
    RequireUsage(TextureUsage::CopySource, "copying out of it");
    const TextureRegion region = LocateRegion(target, level, offset);

    Download(target.Detach(), region, stream);
    RecordGradientCopy(
        target.GetGrad(), ViewGrad(region, ChooseGradDtype(target)), stream, ChooseTreatment(target)
    );
}

void Texture::CopyTo(const Texture& target, const Stream& stream) const
{
    target.CopyFrom(*this, stream);
}

void Texture::Upload(
    const AnyArray& source,
    const TextureRegion& region,
    const Stream& stream
) const
{
    if (const auto* hardware = std::get_if<HardwareTexels>(&m_texels))
    {
        stream.m_state->CopyBufferToTexture(
            {source.GetBuffer().GetBackend(), source.GetOffset(), *hardware->texture, region}
        );
        return;
    }
    const SoftwareTexels& software = std::get<SoftwareTexels>(m_texels);
    Copy(ViewRegion(software, m_desc, region, source.GetDtype()), source, stream);
    UpdateDecodedBlocks(software, m_desc, region, stream);
}

void Texture::Download(
    const AnyArray& target,
    const TextureRegion& region,
    const Stream& stream
) const
{
    if (const auto* hardware = std::get_if<HardwareTexels>(&m_texels))
    {
        stream.m_state->CopyTextureToBuffer(
            {*hardware->texture, region, target.GetBuffer().GetBackend(), target.GetOffset()}
        );
        return;
    }
    const SoftwareTexels& software = std::get<SoftwareTexels>(m_texels);
    Copy(target, ViewRegion(software, m_desc, region, target.GetDtype()), stream);
}

void Texture::CopyLevelFrom(const Texture& source, uint32_t level, const Stream& stream) const
{
    const auto* software_source = std::get_if<SoftwareTexels>(&source.m_texels);
    const auto* software_target = std::get_if<SoftwareTexels>(&m_texels);
    if (software_source && software_target)
    {
        const LevelBytes from = LocateLevel(*software_source, m_desc, level);
        const LevelBytes to = LocateLevel(*software_target, m_desc, level);
        stream.m_state->CopyBuffer(
            {from.buffer, from.offset, to.buffer, to.offset, MeasureLevel(m_desc, level)}
        );
        UpdateDecodedBlocks(*software_target, m_desc, DescribeLevelRegion(m_desc, level), stream);
        return;
    }
    if (software_source)
    {
        const LevelBytes from = LocateLevel(*software_source, m_desc, level);
        stream.m_state->CopyBufferToTexture(
            {from.buffer,
             from.offset,
             *std::get<HardwareTexels>(m_texels).texture,
             DescribeLevelRegion(m_desc, level)}
        );
        return;
    }

    const LevelBytes to = LocateLevel(*software_target, m_desc, level);
    stream.m_state->CopyTextureToBuffer(
        {*std::get<HardwareTexels>(source.m_texels).texture,
         DescribeLevelRegion(m_desc, level),
         to.buffer,
         to.offset}
    );
    UpdateDecodedBlocks(*software_target, m_desc, DescribeLevelRegion(m_desc, level), stream);
}

TextureRegion Texture::LocateRegion(
    const AnyArray& texels,
    uint32_t level,
    const std::array<uint32_t, 3>& offset
) const
{
    RequireSameDevice(m_device, texels.GetDevice());
    if (level >= GetNumMipLevels())
        throw ArgumentError("The texture has {} levels, not a level {}", GetNumMipLevels(), level);
    if (!texels.IsContiguous())
        throw ArgumentError("Texels must be contiguous");
    if (texels.GetDtype().scalar_type != DescribeTexels(GetFormat()).dtype)
        throw ArgumentError(
            "The texture holds {} texels, not {}",
            GetDtype().GetName(),
            DataType{texels.GetDtype().scalar_type}.GetName()
        );

    const std::vector<int32_t> given = ListTexelShape(texels);
    const TextureRegion region = {level, offset, MeasureTexelExtent(m_desc, given)};
    if (ListRegionShape(m_desc, region.extent) != given)
        throw ArgumentError(
            "Level {} holds texels shaped like {}, not {}",
            level,
            FormatShape(ListRegionShape(m_desc, DescribeLevelRegion(m_desc, level).extent)),
            FormatShape(given)
        );
    RequireRegionInLevel(m_desc, region);
    return region;
}

}  // namespace chrono_compute
