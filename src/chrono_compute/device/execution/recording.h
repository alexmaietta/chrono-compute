// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <functional>
#include <memory>
#include <unordered_set>
#include <vector>

#include "chrono_compute/device/backends/backend.h"
#include "chrono_compute/device/execution/commands.h"
#include "chrono_compute/device/execution/hazards.h"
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
    uint64_t barriers = 0;
};

Location Locate(const BufferRange& range);

class Recording {
  public:
    void Record(Command command, util::Span<const Access> accesses);
    void RecordCopy(const BufferRange& destination, const BufferRange& source);
    void RecordFill(const BufferRange& destination, uint32_t value);
    void Follow(backends::TimelinePoint point);
    void RunWhenComplete(std::function<void()> completion);

    template <class R> void Retain(const std::shared_ptr<R>& resource) {
        if (m_retainedResources.insert(resource.get()).second) {
            m_work.retained.push_back(resource);
        }
    }

    bool Empty() const;
    RecordedWork Finish();

  private:
    HazardTracker m_hazards;
    std::unordered_set<const Resource*> m_retainedResources;
    RecordedWork m_work;
};

} // namespace chrono_compute::device
