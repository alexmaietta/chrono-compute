// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <tuple>

#include "chrono_compute/runtime/backends/ITexture.h"

namespace chrono_compute {

enum class TextureFilterMode { Closest, Linear };

enum class TextureAddressMode { Wrap, Clamp, Mirror, Border };

enum class BorderTexels { Float, Integer };

struct SamplerDesc {
    TextureFilterMode filter_mode;
    TextureFilterMode mip_filter_mode;
    std::array<TextureAddressMode, 3> address_modes;
    BorderTexels border_texels;

    bool operator<(const SamplerDesc& other) const
    {
        const auto order = [](const SamplerDesc& desc) {
            return std::tie(
                desc.filter_mode, desc.mip_filter_mode, desc.address_modes, desc.border_texels
            );
        };
        return order(*this) < order(other);
    }
};

class ISampledTexture {
  public:
    virtual ~ISampledTexture() = default;

    virtual const SamplerDesc& GetSamplerDesc() const = 0;
    virtual uint64_t GetHandle() const = 0;
};

}  // namespace chrono_compute
