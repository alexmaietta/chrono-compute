// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/texture/Texture.h"

#include <array>
#include <cstdint>
#include <vector>

#include "GenerateMips_kernels.h"
#include "chrono_compute/runtime/array/tape/TapeRecording.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Buffer.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/texture/TexelStorage.h"
#include "chrono_compute/runtime/texture/Texels.h"
#include "chrono_compute/runtime/texture/kernels/TextureKernels.h"

namespace chrono_compute {

namespace {

MipExtent DescribeMipExtent(const TextureDesc& desc, uint32_t level)
{
    const TextureExtent extent = DescribeLevelExtent(desc, level);
    return {
        static_cast<int32_t>(extent.width),
        static_cast<int32_t>(extent.height),
        static_cast<int32_t>(extent.depth)
    };
}

MipLevels DescribeMipLevels(
    const TextureDesc& desc,
    uint32_t level,
    uint64_t source,
    uint64_t target
)
{
    return {
        source,
        target,
        DescribeMipExtent(desc, level - 1),
        DescribeMipExtent(desc, level),
        static_cast<int32_t>(desc.layer_count),
        DescribeViewFormat(desc.format),
    };
}

std::array<uint32_t, 3> CoverTargetTexels(const MipLevels& levels)
{
    return {
        static_cast<uint32_t>(levels.target_extent.width),
        static_cast<uint32_t>(levels.target_extent.height),
        static_cast<uint32_t>(levels.target_extent.depth * levels.layer_count)
    };
}

std::array<uint32_t, 3> CoverSourceTexels(const MipLevels& levels)
{
    return {
        static_cast<uint32_t>(levels.source_extent.width),
        static_cast<uint32_t>(levels.source_extent.height),
        static_cast<uint32_t>(levels.source_extent.depth * levels.layer_count)
    };
}

uint32_t DescribeSurfaceShape(TextureDimension dimension)
{
    switch (dimension)
    {
    case TextureDimension::Texture1D:
        return line_surfaces;
    case TextureDimension::Texture2D:
        return image_surfaces;
    case TextureDimension::Texture3D:
        return volume_surfaces;
    case TextureDimension::TextureCube:
        return face_surfaces;
    }
    throw ArgumentError("Unknown texture dimension {}", static_cast<int>(dimension));
}

void DownsampleLevels(
    const TextureDesc& desc,
    const std::vector<uint64_t>& level_addresses,
    const Stream& stream
)
{
    for (uint32_t level = 1; level < desc.mip_count; ++level)
    {
        const MipLevels levels =
            DescribeMipLevels(desc, level, level_addresses[level - 1], level_addresses[level]);
        Launch(DownsampleBufferLevel, CoverTargetTexels(levels), {levels}, stream);
    }
}

void DownsampleSurfaces(const TextureDesc& desc, uint64_t surfaces, const Stream& stream)
{
    const uint32_t shape = DescribeSurfaceShape(desc.dimension);
    for (uint32_t level = 1; level < desc.mip_count; ++level)
    {
        const MipSurfaces levels = {
            DescribeMipLevels(desc, level, surfaces, surfaces), shape, static_cast<int32_t>(level)
        };
        Launch(DownsampleSurfaceLevel, CoverTargetTexels(levels.levels), {levels}, stream);
    }
}

}  // namespace

void Texture::GenerateMips(const Stream& stream) const
{
    if (IsCompressed(GetFormat()))
        throw ArgumentError("Compressed textures can't generate mips, copy each level in");
    if (CanDownsampleInPlace())
    {
        DownsampleInPlace(stream);
        RecordMips(stream);
        return;
    }

    const AnyArray base = Empty(
        ListRegionShape(m_desc, DescribeLevelRegion(m_desc, 0).extent), GetDtype(), GetDevice()
    );
    Download(base, DescribeLevelRegion(m_desc, 0), stream);
    DownsampleThroughScratch(base, stream);
    RecordMips(stream);
}

bool Texture::CanDownsampleInPlace() const
{
    const auto* hardware = std::get_if<HardwareTexels>(&m_texels);
    return !hardware || HasUsage(hardware->texture->GetDesc().usage, TextureUsage::Storage);
}

void Texture::DownsampleInPlace(const Stream& stream) const
{
    if (const auto* hardware = std::get_if<HardwareTexels>(&m_texels))
    {
        const std::shared_ptr<IStorageTexture> surfaces =
            hardware->storage_texture ? *hardware->storage_texture
                                      : AttachSurfaces(m_device, *hardware->texture);
        DownsampleSurfaces(m_desc, surfaces->GetFirstLevelHandle(), stream);
        return;
    }

    const AnyArray& words = std::get<SoftwareTexels>(m_texels).words;
    std::vector<uint64_t> level_addresses;
    for (uint32_t level = 0; level < m_desc.mip_count; ++level)
        level_addresses.push_back(words.GetPtr() + MeasureEarlierLevels(m_desc, level));

    DownsampleLevels(m_desc, level_addresses, stream);
}

void Texture::DownsampleThroughScratch(const AnyArray& base, const Stream& stream) const
{
    if (m_desc.mip_count == 1)
        return;

    const size_t base_size = MeasureLevel(m_desc, 0);
    const Buffer later_levels(m_device, MeasureTexture(m_desc) - base_size);
    std::vector<size_t> offsets = {0};
    std::vector<uint64_t> level_addresses = {base.GetPtr()};
    for (uint32_t level = 1; level < m_desc.mip_count; ++level)
    {
        offsets.push_back(MeasureEarlierLevels(m_desc, level) - base_size);
        level_addresses.push_back(later_levels.GetAddress() + offsets.back());
    }

    DownsampleLevels(m_desc, level_addresses, stream);

    for (uint32_t level = 1; level < m_desc.mip_count; ++level)
        Upload(
            AnyArray(
                later_levels,
                GetDtype(),
                ListRegionShape(m_desc, DescribeLevelRegion(m_desc, level).extent),
                {},
                offsets[level]
            ),
            DescribeLevelRegion(m_desc, level),
            stream
        );
}

void Texture::RecordMips(const Stream& stream) const
{
    if (!IsTapeActive() || !m_grads || !IsMipmapped())
        return;

    const auto spread = [desc = DescribeGradTexture(m_desc),
                         grads = *m_grads](const Stream& backward_stream) {
        const uint64_t texels = grads.words.GetPtr().address;
        for (uint32_t level = desc.mip_count - 1; level > 0; --level)
        {
            const MipLevels levels = DescribeMipLevels(
                desc,
                level,
                texels + MeasureEarlierLevels(desc, level - 1),
                texels + MeasureEarlierLevels(desc, level)
            );
            Launch(SpreadLevelGrads, CoverSourceTexels(levels), {levels}, backward_stream);
            ViewRegion(grads, desc, DescribeLevelRegion(desc, level), dtype_for<float>)
                .Zero(backward_stream);
        }
    };
    RecordStep({stream, {*GetGradTexels()}, spread});
}

}  // namespace chrono_compute
