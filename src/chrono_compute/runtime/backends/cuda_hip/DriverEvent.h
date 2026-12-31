// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <chrono>
#include <memory>

#include "chrono_compute/runtime/backends/cuda_hip/DriverContext.h"

namespace chrono_compute {

enum class DriverEventKind { Order, Time };

class DriverEvent {
  public:
    DriverEvent(std::shared_ptr<const DriverContext> context, DriverEventKind kind);
    ~DriverEvent();

    DriverEvent(const DriverEvent&) = delete;
    DriverEvent& operator=(const DriverEvent&) = delete;

    void Record(void* stream);
    [[nodiscard]] bool TryRecordContext();
    void MakeWait(void* stream) const;
    void Synchronize() const;
    bool WaitFor(std::chrono::nanoseconds timeout) const;
    bool IsComplete() const;
    double MeasureNanosecondsSince(const DriverEvent& start) const;

  private:
    std::shared_ptr<const DriverContext> m_context;
    void* m_event = nullptr;
};

}  // namespace chrono_compute
