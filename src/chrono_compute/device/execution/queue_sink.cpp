// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/execution/queue_sink.h"

#include <functional>
#include <utility>

namespace chrono_compute::device {

QueueSink::QueueSink(std::unique_ptr<backends::BackendQueue> backend)
    : m_backend(std::move(backend)), m_timeline(m_backend->Timeline()) {}

uint64_t QueueSink::Submit(RecordedWork work) {
    m_submitted = m_backend->Submit(std::move(work.commands), std::move(work.waits));
    m_unfinished.push_back({m_submitted, std::move(work.retained), std::move(work.completions)});
    Retire(Completed());
    return m_submitted;
}

void QueueSink::Retire(uint64_t completed) {
    while (!m_unfinished.empty() && m_unfinished.front().value <= completed) {
        for (const std::function<void()>& completion : m_unfinished.front().completions) {
            completion();
        }
        m_unfinished.pop_front();
    }
}

uint64_t QueueSink::Submitted() const {
    return m_submitted;
}

uint64_t QueueSink::Completed() const {
    return m_timeline.Completed();
}

backends::BackendTimeline& QueueSink::Timeline() const {
    return m_timeline;
}

} // namespace chrono_compute::device
