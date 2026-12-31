// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <condition_variable>
#include <mutex>

#include "chrono_compute/runtime/backends/IFence.h"

namespace chrono_compute {

class CpuFence : public IFence {
  public:
    uint64_t GetCompletedValue() const override;
    bool WaitFor(uint64_t value, std::chrono::nanoseconds timeout) const override;
    void Signal(uint64_t value) override;

    SharedHandle Share() const override;

  private:
    mutable std::mutex m_mutex;
    mutable std::condition_variable m_signaled;
    uint64_t m_completed = 0;
};

}  // namespace chrono_compute
