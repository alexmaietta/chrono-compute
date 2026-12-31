// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <memory>

#include "chrono_compute/runtime/backends/ITimestamp.h"
#include "chrono_compute/runtime/backends/metal/MetalContext.h"
#include "chrono_compute/runtime/backends/metal/MetalFence.h"

namespace chrono_compute {

class MetalTimestamp : public ITimestamp {
  public:
    explicit MetalTimestamp(std::shared_ptr<const MetalContext> context);

    uint64_t ReadNanoseconds() const override;

    void Record(MTL4::ComputeCommandEncoder& encoder) const;
    void MarkSubmitted(const MetalFence& fence, uint64_t value);

  private:
    std::shared_ptr<const MetalContext> m_context;
    NS::SharedPtr<MTL4::CounterHeap> m_heap;
    NS::SharedPtr<MTL::SharedEvent> m_written_event;
    uint64_t m_written_value = 0;
};

}  // namespace chrono_compute
