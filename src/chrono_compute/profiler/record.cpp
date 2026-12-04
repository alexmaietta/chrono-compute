// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/profiler/record.h"

#include <chrono>

#include "chrono_compute/profiler/state.h"

namespace chrono_compute::profiler {
namespace {

std::atomic<bool> g_recording{false};

}

void SetEnabled(bool enabled) {
    g_recording.store(enabled, std::memory_order_relaxed);
}

bool IsEnabled() {
    return g_recording.load(std::memory_order_relaxed);
}

uint64_t GetTime() {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count());
}

void SetThreadName(std::string_view name) {
    const uint32_t track = detail::ThreadTrack();
    const SinkList& sinks = detail::CurrentSinks();
    {
        detail::State& state = detail::GetState();
        const std::lock_guard<std::mutex> lock(state.mutex);
        state.tracks[track].track.name = name;
    }
    sinks.ForEach([&](Sink& sink) { sink.NameThread(name); });
}

void RecordCounter(ZoneId id, double value) {
    detail::CurrentSinks().ForEach([&](Sink& sink) { sink.Counter(id, value); });
    if (IsEnabled()) {
        detail::Record record(detail::RecordKind::Sample, id, detail::ThreadTrack(), GetTime());
        record.value = value;
        detail::Push(record);
    }
}

void RecordCounter(std::string_view name, double value) {
    RecordCounter(ZoneId::Named(name), value);
}

void Mark(ZoneId id) {
    detail::CurrentSinks().ForEach([&](Sink& sink) { sink.Mark(id); });
    if (IsEnabled()) {
        detail::Push(
            detail::Record(detail::RecordKind::Marker, id, detail::ThreadTrack(), GetTime()));
    }
}

void Mark(std::string_view name) {
    Mark(ZoneId::Named(name));
}

ScopedZone::ScopedZone(ZoneId zone) : m_zone(zone), m_sinks(&detail::CurrentSinks()) {
    m_sinks->ForEach([&](Sink& sink) { sink.Begin(zone); });
    m_recording = IsEnabled();
    if (m_recording) {
        m_startNs = GetTime();
        ++detail::ThreadDepth();
    }
}

ScopedZone::~ScopedZone() {
    m_sinks->ForEachReversed([&](Sink& sink) { sink.End(m_zone); });
    if (!m_recording) {
        return;
    }
    const uint32_t depth = --detail::ThreadDepth();
    detail::Record record(detail::RecordKind::Zone, m_zone, detail::ThreadTrack(), m_startNs);
    record.depth = depth;
    record.endNs = GetTime();
    detail::Push(record);
}

} // namespace chrono_compute::profiler
