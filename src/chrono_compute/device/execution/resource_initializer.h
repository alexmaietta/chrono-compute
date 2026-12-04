// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <memory>
#include <mutex>
#include <vector>

#include "chrono_compute/device/adapter.h"
#include "chrono_compute/device/backends/backend.h"
#include "chrono_compute/device/execution/recording.h"
#include "chrono_compute/device/execution/sinks.h"
#include "chrono_compute/device/memory/allocation.h"

namespace chrono_compute::device {

class ResourceInitializer {
  public:
    ResourceInitializer(std::unique_ptr<backends::BackendQueue> backend, const Features& features);

    void Zero(const std::shared_ptr<const Allocation>& allocation);
    void Precede(RecordedWork& work);
    void Retire();

  private:
    void SubmitClears();

    const bool m_hostAddressable;
    std::mutex m_mutex;
    std::vector<std::weak_ptr<const Allocation>> m_uncleared;
    SubmissionLog m_log;
    std::unique_ptr<backends::BackendQueue> m_backend;
    backends::BackendTimeline& m_timeline;
};

} // namespace chrono_compute::device
