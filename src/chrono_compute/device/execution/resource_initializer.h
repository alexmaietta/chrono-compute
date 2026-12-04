// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <memory>
#include <mutex>
#include <vector>

#include "chrono_compute/device/adapter.h"
#include "chrono_compute/device/backends/backend.h"
#include "chrono_compute/device/execution/queue_sink.h"
#include "chrono_compute/device/execution/recording.h"
#include "chrono_compute/device/execution/traffic.h"
#include "chrono_compute/device/memory/allocation.h"

namespace chrono_compute::device {

class ResourceInitializer {
  public:
    ResourceInitializer(std::unique_ptr<backends::BackendQueue> backend, const Features& features,
                        TrafficCounters& traffic);

    void Zero(const std::shared_ptr<const Allocation>& allocation);
    void Precede(Recording& recording);
    void Retire();

  private:
    void SubmitClears();

    const bool m_hostAddressable;
    TrafficCounters& m_traffic;
    std::mutex m_mutex;
    std::vector<std::weak_ptr<const Allocation>> m_uncleared;
    QueueSink m_sink;
};

} // namespace chrono_compute::device
