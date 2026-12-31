// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>

#include "chrono_compute/runtime/backends/IFence.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverEvent.h"

namespace chrono_compute {

class DriverFence : public IFence {
  public:
    explicit DriverFence(std::shared_ptr<const DriverContext> context);

    uint64_t GetCompletedValue() const override;
    bool WaitFor(uint64_t value, std::chrono::nanoseconds timeout) const override;
    void Signal(uint64_t value) override;
    SharedHandle Share() const override;

    void Signal(void* stream, uint64_t value);
    void MakeWait(void* stream, uint64_t value) const;

  private:
    struct Mark {
        uint64_t value;
        std::shared_ptr<DriverEvent> event;
    };

    std::shared_ptr<const DriverEvent> FindPendingEvent(uint64_t value) const;
    std::shared_ptr<DriverEvent> TakeEvent();
    void RetireCompleted();

    std::shared_ptr<const DriverContext> m_context;
    mutable std::mutex m_mutex;
    uint64_t m_retired_value = 0;
    std::deque<Mark> m_pending;
    std::vector<std::shared_ptr<DriverEvent>> m_unused;
};

}  // namespace chrono_compute
