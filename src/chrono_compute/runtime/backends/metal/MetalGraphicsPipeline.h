// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include "chrono_compute/runtime/backends/IGraphicsPipeline.h"
#include "chrono_compute/runtime/backends/metal/MetalContext.h"
#include "chrono_compute/runtime/backends/metal/MetalShader.h"

namespace chrono_compute {

struct MetalRenderPipelineDesc {
    const KernelCode& vertex;
    const KernelCode& fragment;
    MTL::PixelFormat target_format;
    BlendMode blend_mode;
};

class MetalRenderPipeline {
  public:
    MetalRenderPipeline(
        const MetalContext& context,
        const MetalRenderPipelineDesc& desc,
        std::optional<uint64_t> index_fault_block
    );

    size_t GetPackedSize() const;
    void PackParameters(const void* parameters, std::byte* packed) const;
    void Bind(
        MTL4::RenderCommandEncoder& encoder,
        const MetalBindings& bindings,
        uint64_t packed_parameters
    ) const;

  private:
    MetalShaderParameters m_vertex;
    MetalShaderParameters m_fragment;
    NS::SharedPtr<MTL::RenderPipelineState> m_pipeline;
};

class MetalGraphicsPipeline : public IGraphicsPipeline {
  public:
    MetalGraphicsPipeline(
        const MetalContext& context,
        const GraphicsPipelineDesc& desc,
        std::optional<uint64_t> index_fault_block
    );

    const std::string& GetName() const override;
    size_t GetParameterSize() const override;
    TextureFormat GetTargetFormat() const override;

    const MetalRenderPipeline& GetPipeline() const;

  private:
    std::string m_name;
    size_t m_parameter_size;
    TextureFormat m_target_format;
    MetalRenderPipeline m_pipeline;
};

}  // namespace chrono_compute
