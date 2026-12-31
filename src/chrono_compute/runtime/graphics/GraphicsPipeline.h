// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <memory>

#include "chrono_compute/runtime/backends/IGraphicsPipeline.h"
#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/device/TypedKernel.h"

namespace chrono_compute::graphics {

class RenderPass;

struct GraphicsPipelineOptions {
    TextureFormat target_format;
    BlendMode blend_mode = BlendMode::Opaque;
};

class GraphicsPipeline {
  public:
    template <typename VertexParameters, typename FragmentParameters>
    GraphicsPipeline(
        const Device& device,
        const TypedShader<VertexParameters>& vertex,
        const TypedShader<FragmentParameters>& fragment,
        const GraphicsPipelineOptions& options
    )
        : GraphicsPipeline(device, vertex.code, fragment.code, options)
    {
    }

    const Device& GetDevice() const;
    TextureFormat GetTargetFormat() const;

  private:
    friend class RenderPass;

    GraphicsPipeline(
        const Device& device,
        const KernelCode& vertex,
        const KernelCode& fragment,
        const GraphicsPipelineOptions& options
    );

    Device m_device;
    std::shared_ptr<const IGraphicsPipeline> m_pipeline;
};

}  // namespace chrono_compute::graphics
