// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <string>

#include "chrono_compute/runtime/backends/ITexture.h"
#include "chrono_compute/runtime/backends/KernelCode.h"
#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

enum class BlendMode { Opaque, Alpha };

struct GraphicsPipelineDesc {
    const KernelCode& vertex;
    const KernelCode& fragment;
    TextureFormat target_format;
    BlendMode blend_mode;
};

inline const GraphicsPipelineDesc& RequireMatchingShaders(const GraphicsPipelineDesc& desc)
{
    if (desc.vertex.parameter_size != desc.fragment.parameter_size)
        throw ArgumentError(
            "{} and {} draw together, so both take the same parameters, not {} and {} bytes",
            desc.vertex.name,
            desc.fragment.name,
            desc.vertex.parameter_size,
            desc.fragment.parameter_size
        );
    if (desc.target_format == TextureFormat::D32Float || IsCompressed(desc.target_format))
        throw ArgumentError("{} draws colors, not depth or compressed blocks", desc.fragment.name);
    return desc;
}

class IGraphicsPipeline {
  public:
    virtual ~IGraphicsPipeline() = default;

    virtual const std::string& GetName() const = 0;
    virtual size_t GetParameterSize() const = 0;
    virtual TextureFormat GetTargetFormat() const = 0;
};

}  // namespace chrono_compute
