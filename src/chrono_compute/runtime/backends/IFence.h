// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>

#include "chrono_compute/runtime/core/SharedHandle.h"

namespace chrono_compute {

using ProgressMeasure = std::function<uint64_t()>;

class IFence {
  public:
    virtual ~IFence() = default;

    void Wait(uint64_t value) const;
    void Wait(uint64_t value, const ProgressMeasure& measure_progress) const;

    virtual uint64_t GetCompletedValue() const = 0;
    virtual bool WaitFor(uint64_t value, std::chrono::nanoseconds timeout) const = 0;
    virtual void Signal(uint64_t value) = 0;

    virtual SharedHandle Share() const = 0;

  private:
    mutable std::atomic<bool> m_has_stalled = false;
};

struct FenceMark {
    std::shared_ptr<const IFence> fence;
    uint64_t value;
};

}  // namespace chrono_compute
