// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <string_view>
#include <vector>

#include "chrono_compute/device/backends/backend.h"
#include "chrono_compute/device/execution/commands.h"
#include "chrono_compute/device/execution/recording.h"

namespace chrono_compute::device {

class ResourceInitializer;
struct TrafficCounters;

class SubmissionSink {
  public:
    virtual ~SubmissionSink() = default;

    virtual uint64_t Submit(RecordedWork work) = 0;
    virtual void Retire(uint64_t completed) = 0;

    virtual uint64_t Submitted() const = 0;
    virtual uint64_t Completed() const = 0;
    virtual backends::BackendTimeline& Timeline() const = 0;
    virtual void RequireExecution(std::string_view call) const = 0;
};

class SubmissionLog {
  public:
    void Add(uint64_t value, Retained retained, HostCompletions completions);
    void Retire(uint64_t completed);

    uint64_t Submitted() const;

  private:
    struct SubmittedWork {
        uint64_t value = 0;
        Retained retained;
        HostCompletions completions;
    };

    std::deque<SubmittedWork> m_unfinished;
    uint64_t m_submitted = 0;
};

class QueueSink final : public SubmissionSink {
  public:
    QueueSink(std::unique_ptr<backends::BackendQueue> backend, ResourceInitializer& initializer,
              TrafficCounters& traffic);

    uint64_t Submit(RecordedWork work) override;
    void Retire(uint64_t completed) override;

    uint64_t Submitted() const override;
    uint64_t Completed() const override;
    backends::BackendTimeline& Timeline() const override;
    void RequireExecution(std::string_view call) const override;

  private:
    ResourceInitializer& m_initializer;
    TrafficCounters& m_traffic;
    SubmissionLog m_log;
    std::unique_ptr<backends::BackendQueue> m_backend;
    backends::BackendTimeline& m_timeline;
};

struct CapturedGraph : RecordedGraph {
    std::vector<ResourceAccess> accesses;
    Retained retained;
    std::map<size_t, std::shared_ptr<const Allocation>> updatedParams;
    Stages stages = Stages::None;
    uint64_t barriers = 0;
    uint64_t copiedBytes = 0;
};

class CaptureSink final : public SubmissionSink {
  public:
    CaptureSink();

    uint64_t Submit(RecordedWork work) override;
    void Retire(uint64_t completed) override;

    uint64_t Submitted() const override;
    uint64_t Completed() const override;
    backends::BackendTimeline& Timeline() const override;
    void RequireExecution(std::string_view call) const override;

    std::shared_ptr<CapturedGraph> Finish();

  private:
    std::shared_ptr<CapturedGraph> m_graph;
    uint64_t m_submitted = 0;
};

} // namespace chrono_compute::device
