// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/execution/sinks.h"

#include <functional>
#include <iterator>
#include <limits>
#include <unordered_set>
#include <utility>

#include <fmt/format.h>

#include "chrono_compute/device/execution/resource_initializer.h"
#include "chrono_compute/device/execution/services.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::device {

QueueSink::QueueSink(std::unique_ptr<backends::BackendQueue> backend,
                     ResourceInitializer& initializer, TrafficCounters& traffic)
    : m_initializer(initializer), m_traffic(traffic), m_backend(std::move(backend)),
      m_timeline(m_backend->Timeline()) {}

uint64_t QueueSink::Submit(RecordedWork work) {
    m_initializer.Precede(work);
    m_traffic.barriers += work.barriers;
    m_traffic.copiedBytes += work.copiedBytes;
    const uint64_t value = m_backend->Submit(std::move(work.commands), std::move(work.waits));
    m_log.Add(value, std::move(work.retained), std::move(work.completions));
    Retire(Completed());
    return value;
}

void QueueSink::Retire(uint64_t completed) {
    m_log.Retire(completed);
    m_initializer.Retire();
}

uint64_t QueueSink::Submitted() const {
    return m_log.Submitted();
}

uint64_t QueueSink::Completed() const {
    return m_timeline.Completed();
}

backends::BackendTimeline& QueueSink::Timeline() const {
    return m_timeline;
}

void QueueSink::RequireExecution(std::string_view) const {}

CaptureSink::CaptureSink() : m_graph(std::make_shared<CapturedGraph>()) {}

uint64_t CaptureSink::Submit(RecordedWork work) {
    if (!m_graph) {
        throw util::Error("a capture's queue records nothing once its graph is made");
    }

    CapturedGraph& graph = *m_graph;
    const bool followsEarlierWork = !graph.commands.empty();
    if (followsEarlierWork) {
        graph.commands.emplace_back(BarrierCommand{graph.stages, work.stages});
        ++graph.barriers;
    }
    graph.commands.insert(graph.commands.end(), std::make_move_iterator(work.commands.begin()),
                          std::make_move_iterator(work.commands.end()));
    graph.retained.insert(graph.retained.end(), std::make_move_iterator(work.retained.begin()),
                          std::make_move_iterator(work.retained.end()));
    graph.stages |= work.stages;
    graph.barriers += work.barriers;
    graph.copiedBytes += work.copiedBytes;
    return ++m_submitted;
}

void CaptureSink::Retire(uint64_t) {}

uint64_t CaptureSink::Submitted() const {
    return m_submitted;
}

uint64_t CaptureSink::Completed() const {
    return 0;
}

backends::BackendTimeline& CaptureSink::Timeline() const {
    throw util::UnsupportedError("work recorded in a capture runs only when its graph is launched");
}

void CaptureSink::RequireExecution(std::string_view call) const {
    throw util::UnsupportedError(
        fmt::format("{} needs work that runs, so it can't be recorded in a capture", call));
}

std::shared_ptr<CapturedGraph> CaptureSink::Finish() {
    std::shared_ptr<CapturedGraph> graph = std::exchange(m_graph, nullptr);
    std::unordered_set<const Resource*> touched;
    for (const std::shared_ptr<const Resource>& resource : graph->retained) {
        if (touched.insert(resource.get()).second) {
            graph->accesses.push_back(
                {*resource, 0, std::numeric_limits<uint64_t>::max(), AccessMode::Write});
        }
    }
    return graph;
}

void SubmissionLog::Add(uint64_t value, Retained retained, HostCompletions completions) {
    if (value != m_submitted + 1) {
        throw util::Error(
            fmt::format("a backend queue numbered submission {} after {}", value, m_submitted));
    }
    m_submitted = value;
    m_unfinished.push_back({value, std::move(retained), std::move(completions)});
}

void SubmissionLog::Retire(uint64_t completed) {
    while (!m_unfinished.empty() && m_unfinished.front().value <= completed) {
        for (const std::function<void()>& completion : m_unfinished.front().completions) {
            completion();
        }
        m_unfinished.pop_front();
    }
}

uint64_t SubmissionLog::Submitted() const {
    return m_submitted;
}

} // namespace chrono_compute::device
