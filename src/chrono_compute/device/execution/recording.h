// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <functional>
#include <memory>
#include <vector>

#include "chrono_compute/device/backends/backend.h"
#include "chrono_compute/device/execution/commands.h"
#include "chrono_compute/device/execution/hazards.h"
#include "chrono_compute/device/execution/traffic.h"
#include "chrono_compute/device/memory/buffer.h"
#include "chrono_compute/device/memory/resource.h"
#include "chrono_compute/util/span.h"

namespace chrono_compute::device {

using Retained = std::vector<std::shared_ptr<const Resource>>;
using HostCompletions = std::vector<std::function<void()>>;

struct RecordedWork {
    CommandList commands;
    std::vector<backends::TimelinePoint> waits;
    Retained retained;
    HostCompletions completions;
};

Location Locate(const BufferRange& range);

class Recording {
  public:
    explicit Recording(TrafficCounters& traffic);

    void Record(Command command, util::Span<const Access> accesses, Retained retained);
    void RecordCopy(const BufferRange& destination, const BufferRange& source);
    void RecordFill(const BufferRange& destination, uint32_t value);
    void Follow(backends::TimelinePoint point);
    void RunWhenComplete(std::function<void()> completion);

    bool Empty() const;
    RecordedWork Finish();

  private:
    TrafficCounters& m_traffic;
    HazardTracker m_hazards;
    RecordedWork m_work;
};

} // namespace chrono_compute::device
