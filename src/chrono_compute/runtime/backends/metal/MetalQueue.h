// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <deque>
#include <memory>

#include "chrono_compute/runtime/backends/IQueue.h"
#include "chrono_compute/runtime/backends/metal/MetalContext.h"
#include "chrono_compute/runtime/backends/metal/MetalShader.h"

namespace chrono_compute {

struct MetalSubmission {
    NS::SharedPtr<MTL4::CommandAllocator> allocator;
    NS::SharedPtr<MTL4::CommandBuffer> commands;
    MetalBindings bindings;
    NS::SharedPtr<MTL::SharedEvent> event;
    uint64_t value;
};

class MetalQueue : public IQueue {
  public:
    MetalQueue(std::shared_ptr<const MetalContext> context, const QueueDesc& desc);

    QueueKind GetKind() const override;
    int GetPriority() const override;
    QueueAccess GetAccess() const override;
    MTL4::CommandQueue& GetHandle() const;

    void Wait(const IFence& fence, uint64_t value) override;
    void Submit(ICommandList& commands, IFence& fence, uint64_t signal_value) override;

  private:
    MetalSubmission TakeSubmission();
    void Commit(const MTL4::CommandBuffer& commands);

    std::shared_ptr<const MetalContext> m_context;
    QueueDesc m_desc;
    NS::SharedPtr<MTL4::CommandQueue> m_queue;
    std::deque<MetalSubmission> m_submissions;
};

}  // namespace chrono_compute
