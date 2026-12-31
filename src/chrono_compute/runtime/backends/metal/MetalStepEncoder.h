// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "chrono_compute/runtime/backends/metal/MetalContext.h"
#include "chrono_compute/runtime/backends/metal/MetalShader.h"
#include "chrono_compute/runtime/backends/metal/MetalSteps.h"

namespace chrono_compute {

struct MetalArguments {
    uint64_t parameters;
    uint64_t requested_groups;
    uint64_t gated_groups;

    uint64_t LocateRequestedGroups(size_t dispatch) const;
    uint64_t LocateGatedGroups(size_t dispatch) const;
};

class MetalStepEncoder {
  public:
    MetalStepEncoder(
        MTL4::CommandBuffer& commands,
        const MetalBindings& bindings,
        const MetalArguments& arguments
    );

    void Encode(const MetalStep& step);
    void Finish();

  private:
    void Encode(const MetalCopy& copy);
    void Encode(const MetalZeroFill& fill);
    void Encode(const MetalTextureWrite& write);
    void Encode(const MetalTextureRead& read);
    void Encode(const MetalTextureCopy& copy);
    void Encode(const MetalLaunch& launch);
    void Encode(const MetalGate& gate);
    void Encode(const MetalRenderPass& pass);
    void Encode(const MetalStructureBuilds& step);
    void Encode(const MetalStructureCopy& copy);
    void Encode(const MetalCompactedSizeWrite& write);
    void Encode(const MetalTimeRecord& record);
    void Encode(const MetalLabelBegin& label);
    void Encode(const MetalLabelEnd& label);

    void OpenEncoder();
    void CloseEncoder();
    void RecordBarrier();
    void BindKernel(const MetalKernel& kernel, size_t parameters);
    void Dispatch(const MetalLaunch& launch);
    void Build(const MetalStructureBuild& build);
    void Draw(MTL4::RenderCommandEncoder& encoder, const MetalDraw& draw, const PixelRect& bounds);

    MTL4::CommandBuffer& m_commands;
    const MetalBindings& m_bindings;
    MetalArguments m_arguments;
    MTL4::ComputeCommandEncoder* m_encoder = nullptr;
    std::vector<std::string> m_open_labels;
};

}  // namespace chrono_compute
