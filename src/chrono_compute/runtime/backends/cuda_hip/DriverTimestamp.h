// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>

#include "chrono_compute/runtime/backends/ITimestamp.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverEvent.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverFence.h"

namespace chrono_compute {

struct DriverEpoch {
    std::unique_ptr<const DriverEvent> event;
    double nanoseconds;
    std::chrono::steady_clock::time_point created;
};

class DriverClock {
  public:
    explicit DriverClock(std::shared_ptr<const DriverContext> context);

    std::shared_ptr<const DriverEpoch> GetEpoch();

  private:
    std::shared_ptr<const DriverContext> m_context;
    std::shared_ptr<void> m_stream;
    DriverFence m_fence;
    uint64_t m_epoch_count = 0;
    std::mutex m_mutex;
    std::shared_ptr<const DriverEpoch> m_epoch;
};

class DriverTimestamp : public ITimestamp {
  public:
    DriverTimestamp(
        const std::shared_ptr<const DriverContext>& context,
        std::shared_ptr<DriverClock> clock
    );

    uint64_t ReadNanoseconds() const override;

    void Record(void* stream);

  private:
    std::shared_ptr<DriverClock> m_clock;
    DriverEvent m_event;
    std::shared_ptr<const DriverEpoch> m_epoch;
};

}  // namespace chrono_compute
