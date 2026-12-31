// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <variant>

#include "chrono_compute/runtime/backends/IBuffer.h"
#include "chrono_compute/runtime/backends/ITexture.h"
#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/texture/Texture.h"

namespace chrono_compute {

using Texels = std::variant<HardwareTexels, SoftwareTexels>;

struct LevelBytes {
    IBuffer& buffer;
    size_t offset;
};

std::optional<std::shared_ptr<ISampledTexture>> CreateSampledTexture(
    const Device& device,
    const ITexture& texture,
    const SamplerDesc& sampler
);
std::shared_ptr<IStorageTexture> AttachSurfaces(const Device& device, const ITexture& texture);
HardwareTexels WrapHardwareTexels(
    const Device& device,
    std::shared_ptr<ITexture> texture,
    const SamplerDesc& sampler
);
Texels CreateTexels(
    const Device& device,
    const TextureDesc& desc,
    const TextureSampling& sampling,
    const SamplerDesc& sampler
);
SoftwareTexels CreateGradTexels(const TextureDesc& desc, const Stream& stream);
size_t MeasureEarlierLevels(const TextureDesc& desc, uint32_t level);
LevelBytes LocateLevel(const SoftwareTexels& texels, const TextureDesc& desc, uint32_t level);
AnyArray ViewRegion(
    const SoftwareTexels& texels,
    const TextureDesc& desc,
    const TextureRegion& region,
    const DataType& dtype
);
void UpdateDecodedBlocks(
    const SoftwareTexels& texels,
    const TextureDesc& desc,
    const TextureRegion& region,
    const Stream& stream
);
uint64_t IdentifyTexels(const Texels& texels);

}  // namespace chrono_compute
