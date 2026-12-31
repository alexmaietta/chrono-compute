// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <memory>

#include "chrono_compute/runtime/backends/IQueue.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverContext.h"

namespace chrono_compute {

class DriverQueue : public IQueue {
  public:
    DriverQueue(std::shared_ptr<const DriverContext> context, const QueueDesc& desc);
    DriverQueue(std::shared_ptr<const DriverContext> context, void* stream);

    QueueKind GetKind() const override;
    int GetPriority() const override;
    QueueAccess GetAccess() const override;
    void* GetStream() const;

    void Wait(const IFence& fence, uint64_t value) override;
    void Submit(ICommandList& commands, IFence& fence, uint64_t signal_value) override;

  private:
    std::shared_ptr<const DriverContext> m_context;
    QueueDesc m_desc;
    std::shared_ptr<void> m_stream;
};

}  // namespace chrono_compute
