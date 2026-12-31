// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include "chrono_compute/runtime/backends/IKernel.h"
#include "chrono_compute/runtime/backends/KernelCode.h"
#include "chrono_compute/runtime/backends/metal/MetalContext.h"
#include "chrono_compute/runtime/backends/metal/MetalShader.h"

namespace chrono_compute {

class MetalKernel : public IKernel {
  public:
    MetalKernel(
        const MetalContext& context,
        const KernelCode& code,
        std::optional<uint64_t> index_fault_block
    );

    const std::string& GetName() const override;
    size_t GetParameterSize() const override;

    const MetalShaderParameters& GetParameters() const;
    MTL::Size GetBlockShape() const;
    const MTL::ComputePipelineState& GetPipeline() const;

  private:
    std::string m_name;
    std::array<uint32_t, 3> m_block_shape;
    MetalShaderParameters m_parameters;
    NS::SharedPtr<MTL::ComputePipelineState> m_pipeline;
};

class MetalInternalKernel {
  public:
    MetalInternalKernel(std::shared_ptr<const MetalContext> context, const KernelCode& code);

    const MetalKernel& Get();

  private:
    std::shared_ptr<const MetalContext> m_context;
    const KernelCode& m_code;
    std::once_flag m_created;
    std::optional<MetalKernel> m_kernel;
};

}  // namespace chrono_compute
