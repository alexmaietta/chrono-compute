// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <atomic>
#include <memory>

#include "chrono_compute/runtime/backends/IFence.h"
#include "chrono_compute/runtime/backends/metal/MetalContext.h"

namespace chrono_compute {

class MetalFence : public IFence {
  public:
    explicit MetalFence(std::shared_ptr<const MetalContext> context);

    uint64_t GetCompletedValue() const override;
    bool WaitFor(uint64_t value, std::chrono::nanoseconds timeout) const override;
    void Signal(uint64_t value) override;
    SharedHandle Share() const override;

    void Signal(MTL4::CommandQueue& queue, uint64_t value);
    void MakeWait(MTL4::CommandQueue& queue, uint64_t value) const;
    const NS::SharedPtr<MTL::SharedEvent>& GetEvent() const;

  private:
    void RequireSubmitted(uint64_t value) const;

    std::shared_ptr<const MetalContext> m_context;
    NS::SharedPtr<MTL::SharedEvent> m_event;
    std::atomic<uint64_t> m_last_submitted = 0;
};

}  // namespace chrono_compute
