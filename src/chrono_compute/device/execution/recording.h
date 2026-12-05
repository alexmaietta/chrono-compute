// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "chrono_compute/device/backends/backend.h"
#include "chrono_compute/device/execution/commands.h"
#include "chrono_compute/device/memory/buffer.h"
#include "chrono_compute/device/memory/resource.h"
#include "chrono_compute/util/span.h"

namespace chrono_compute::device {

enum class AccessMode : uint32_t { Read, Write };

struct Access {
    std::reference_wrapper<const Resource> resource;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    AccessMode mode = AccessMode::Read;
};

class HazardTracker {
  public:
    bool Conflicts(util::Span<const Access> accesses) const;
    void Add(util::Span<const Access> accesses);
    void Clear();

  private:
    class ByteRanges {
      public:
        bool Overlaps(uint64_t begin, uint64_t end) const;
        void Add(uint64_t begin, uint64_t end);

      private:
        std::map<uint64_t, uint64_t> m_ends;
    };

    struct Touched {
        ByteRanges reads;
        ByteRanges writes;
    };

    bool Conflicts(const Access& access) const;

    std::unordered_map<const Resource*, Touched> m_touched;
};

struct CapturedGraph;

using Retained = std::vector<std::shared_ptr<const Resource>>;
using HostCompletions = std::vector<std::function<void()>>;

struct RecordedWork {
    CommandList commands;
    std::vector<backends::TimelinePoint> waits;
    Retained retained;
    HostCompletions completions;
    Stages stages = Stages::None;
    uint64_t barriers = 0;
    uint64_t copiedBytes = 0;
};

class Recording {
  public:
    void Record(Command command, util::Span<const Access> accesses, Stages stages);
    void RecordCopy(const BufferRange& destination, const BufferRange& source);
    void RecordFill(const BufferRange& destination, uint32_t value);
    void CountCopiedBytes(uint64_t bytes);
    void RecordGraph(const std::shared_ptr<const CapturedGraph>& graph);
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
    void SeparatePhase();
    void ClosePhase();

    HazardTracker m_hazards;
    std::unordered_set<const Resource*> m_retainedResources;
    RecordedWork m_work;
    Stages m_phaseStages = Stages::None;
    std::optional<size_t> m_openBarrier;
};

} // namespace chrono_compute::device
