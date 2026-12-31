// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include "chrono_compute/runtime/backends/ICommandList.h"
#include "chrono_compute/runtime/backends/metal/MetalBuffer.h"
#include "chrono_compute/runtime/backends/metal/MetalContext.h"
#include "chrono_compute/runtime/backends/metal/MetalKernel.h"
#include "chrono_compute/runtime/backends/metal/MetalStepEncoder.h"
#include "chrono_compute/runtime/backends/metal/MetalSteps.h"

namespace chrono_compute {

class MetalCommandList : public ICommandList {
  public:
    MetalCommandList(
        std::shared_ptr<const MetalContext> context,
        std::shared_ptr<MetalInternalKernel> gate_kernel,
        QueueKind kind
    );

    bool IsEmpty() const override;
    void BeginLabel(const char* name) override;
    void EndLabel() override;

    void Add(MetalStep step);
    MetalLaunch PrepareLaunch(const KernelDispatch& dispatch);
    MetalDraw PrepareDraw(const MetalRenderPipeline& pipeline, const void* parameters);
    void Keep(std::shared_ptr<const void> resource);

    void Prepare();
    void Encode(MTL4::CommandBuffer& commands, const MetalBindings& bindings) const;
    void MarkSubmitted(const MetalFence& fence, uint64_t value) const;

  private:
    void Record(const BufferCopy& copy) override;
    void Record(const BufferToTextureCopy& copy) override;
    void Record(const TextureToBufferCopy& copy) override;
    void Record(const TextureToTextureCopy& copy) override;
    void Record(const KernelDispatch& dispatch) override;
    void Record(const RenderPass& pass) override;
    void RecordClear(ITexture& texture) override;
    void RecordTimestamp(ITimestamp& timestamp) override;
    void RecordConditionBegin(const ConditionalPredicate& predicate) override;
    void RecordConditionEnd() override;

    size_t ReserveParameters(size_t size);
    void CreateArguments();
    MetalArguments LocateArguments() const;

    std::shared_ptr<const MetalContext> m_context;
    std::shared_ptr<MetalInternalKernel> m_gate_kernel;
    std::vector<MetalStep> m_steps;
    std::vector<std::byte> m_parameters;
    std::vector<std::array<uint32_t, 3>> m_requested_groups;
    std::vector<std::shared_ptr<const void>> m_kept_resources;
    std::optional<size_t> m_open_gate;
    bool m_is_empty = true;

    std::once_flag m_prepared;
    std::optional<MetalBuffer> m_arguments;
};

}  // namespace chrono_compute
