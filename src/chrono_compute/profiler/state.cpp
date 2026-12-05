// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/profiler/state.h"

#include <algorithm>

#if defined(_WIN32)
#include <windows.h>
#elif defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include <fmt/format.h>

#include "chrono_compute/util/library.h"

namespace chrono_compute::profiler::detail {
namespace {

const util::SoleCopy kSoleCopy("profiler"); // NOLINT(cert-err58-cpp)

thread_local uint32_t t_depth = 0;
thread_local uint32_t t_domain = 0;
thread_local DomainState* t_domainState = nullptr;
thread_local bool t_bufferClosed = false;

DomainState& ThreadDomain() {
    if (t_domainState == nullptr) {
        State& state = GetState();
        const std::lock_guard<std::mutex> lock(state.mutex);
        t_domainState = &state.domains[t_domain];
    }
    return *t_domainState;
}

class LocalBuffer {
  public:
    LocalBuffer() {
        m_buffer.records.reserve(1024);
        State& state = GetState();
        const std::lock_guard<std::mutex> lock(state.mutex);
        state.buffers.push_back(&m_buffer);
    }

    ~LocalBuffer() {
        t_bufferClosed = true;
        State& state = GetState();
        const std::lock_guard<std::mutex> lock(state.mutex);
        state.buffers.erase(std::remove(state.buffers.begin(), state.buffers.end(), &m_buffer),
                            state.buffers.end());
        const std::lock_guard<SpinLock> own(m_buffer.mutex);
        state.orphans.insert(state.orphans.end(), m_buffer.records.begin(), m_buffer.records.end());
    }

    LocalBuffer(const LocalBuffer&) = delete;
    LocalBuffer& operator=(const LocalBuffer&) = delete;

    void Push(const Record& record) {
        const std::lock_guard<SpinLock> lock(m_buffer.mutex);
        m_buffer.records.push_back(record);
    }

  private:
    ThreadBuffer m_buffer;
};

void Place(State& state, const Record& record) {
    if (record.domain >= state.domains.size()) {
        return;
    }
    Frame* frame = FindFrame(state.domains[record.domain], record.frame);
    if (frame == nullptr) {
        return;
    }
    switch (record.kind) {
        case RecordKind::Zone:
            frame->zones.push_back(
                {record.id, record.track, record.depth, record.startNs, record.endNs});
            return;
        case RecordKind::Sample:
            frame->samples.push_back({record.id, record.track, record.startNs, record.value});
            return;
        case RecordKind::Marker:
            frame->markers.push_back({record.id, record.track, record.startNs});
            return;
    }
}

uint64_t RecordTime(const Record& record) {
    return record.kind == RecordKind::Zone ? record.endNs : record.startNs;
}

} // namespace

State::State() {
    domains.emplace_back().name = "main";
}

Names& GetNames() {
    static Names& names = *new Names();
    return names;
}

State& GetState() {
    static State& state = *new State();
    return state;
}

uint32_t& ThreadDomainIndex() {
    return t_domain;
}

uint32_t& ThreadDepth() {
    return t_depth;
}

void SetThreadDomainState(DomainState* domain) {
    t_domainState = domain;
}

uint32_t OsThread() {
#if defined(_WIN32)
    return uint32_t(GetCurrentThreadId());
#elif defined(__linux__)
    return uint32_t(syscall(SYS_gettid));
#else
    return 0;
#endif
}

uint32_t ThreadTrack() {
    thread_local const uint32_t kTrack = [] {
        State& state = GetState();
        const std::lock_guard<std::mutex> lock(state.mutex);
        const auto index = uint32_t(state.tracks.size());
        state.tracks.push_back({{fmt::format("Thread {}", index), false}, OsThread()});
        return index;
    }();
    return kTrack;
}

void Push(Record record) {
    if (t_bufferClosed) {
        return;
    }
    thread_local LocalBuffer buffer;
    DomainState& domain = ThreadDomain();
    record.domain = t_domain;
    record.frame = domain.index.load(std::memory_order_relaxed);
    buffer.Push(record);
}

Frame* FindFrame(DomainState& domain, uint64_t frame) {
    if (frame == domain.current.index) {
        return &domain.current;
    }
    const auto kept = std::find_if(domain.frames.begin(), domain.frames.end(),
                                   [frame](const Frame& entry) { return entry.index == frame; });
    return kept != domain.frames.end() ? &*kept : nullptr;
}

void Drain(State& state) {
    std::vector<Record> records = std::move(state.orphans);
    state.orphans.clear();
    for (ThreadBuffer* buffer : state.buffers) {
        const std::lock_guard<SpinLock> lock(buffer->mutex);
        records.insert(records.end(), buffer->records.begin(), buffer->records.end());
        buffer->records.clear();
    }
    std::stable_sort(records.begin(), records.end(), [](const Record& a, const Record& b) {
        return RecordTime(a) < RecordTime(b);
    });
    for (const Record& record : records) {
        Place(state, record);
    }
}

void DropOldFrames(State& state) {
    for (DomainState& domain : state.domains) {
        while (domain.frames.size() > state.history) {
            domain.frames.pop_front();
        }
    }
}

} // namespace chrono_compute::profiler::detail
