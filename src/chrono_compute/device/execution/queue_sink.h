// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>
#include <deque>
#include <memory>

#include "chrono_compute/device/backends/backend.h"
#include "chrono_compute/device/execution/recording.h"

namespace chrono_compute::device {

class QueueSink {
  public:
    explicit QueueSink(std::unique_ptr<backends::BackendQueue> backend);

    uint64_t Submit(RecordedWork work);
    void Retire(uint64_t completed);

    uint64_t Submitted() const;
    uint64_t Completed() const;
    backends::BackendTimeline& Timeline() const;

  private:
    struct SubmittedWork {
        uint64_t value = 0;
        Retained retained;
        HostCompletions completions;
    };

    std::deque<SubmittedWork> m_unfinished;
    std::unique_ptr<backends::BackendQueue> m_backend;
    backends::BackendTimeline& m_timeline;
    uint64_t m_submitted = 0;
};

} // namespace chrono_compute::device
