// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <memory>

#include "chrono_compute/runtime/backends/IQueue.h"
#include "chrono_compute/runtime/backends/cpu/CpuPool.h"

namespace chrono_compute {

class CpuQueue : public IQueue {
  public:
    CpuQueue(std::shared_ptr<CpuPool> pool, const QueueDesc& desc);

    QueueKind GetKind() const override;
    int GetPriority() const override;
    QueueAccess GetAccess() const override;

    void Wait(const IFence& fence, uint64_t value) override;
    void Submit(ICommandList& commands, IFence& fence, uint64_t signal_value) override;

  private:
    std::shared_ptr<CpuPool> m_pool;
    QueueDesc m_desc;
};

}  // namespace chrono_compute
