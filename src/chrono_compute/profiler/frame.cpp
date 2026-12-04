// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/profiler/frame.h"

#include <algorithm>
#include <utility>

#include "chrono_compute/profiler/record.h"
#include "chrono_compute/profiler/state.h"

namespace chrono_compute::profiler {

void BeginFrame(Domain domain) {
    detail::State& state = detail::GetState();
    const uint64_t now = GetTime();
    const std::lock_guard<std::mutex> lock(state.mutex);
    detail::Drain(state);
    detail::DomainState& entry = state.domains.at(domain.Index());
    if (entry.current.startNs != 0) {
        entry.current.endNs = now;
        Frame following;
        following.index = entry.current.index + 1;
        following.domain = domain.Index();
        entry.frames.push_back(std::exchange(entry.current, std::move(following)));
        entry.index.store(entry.current.index, std::memory_order_relaxed);
        detail::DropOldFrames(state);
    }
    entry.current.domain = domain.Index();
    entry.current.startNs = now;
}

uint64_t GetCurrentFrame(Domain domain) {
    detail::State& state = detail::GetState();
    const std::lock_guard<std::mutex> lock(state.mutex);
    return state.domains.at(domain.Index()).current.index;
}

std::vector<Frame> GetFrames(Domain domain) {
    detail::State& state = detail::GetState();
    const std::lock_guard<std::mutex> lock(state.mutex);
    detail::Drain(state);
    const detail::DomainState& entry = state.domains.at(domain.Index());
    return {entry.frames.begin(), entry.frames.end()};
}

std::vector<Frame> GetAllFrames() {
    detail::State& state = detail::GetState();
    const std::lock_guard<std::mutex> lock(state.mutex);
    detail::Drain(state);
    std::vector<Frame> frames;
    for (const detail::DomainState& entry : state.domains) {
        frames.insert(frames.end(), entry.frames.begin(), entry.frames.end());
    }
    std::stable_sort(frames.begin(), frames.end(),
                     [](const Frame& a, const Frame& b) { return a.startNs < b.startNs; });
    return frames;
}

void SetHistory(size_t frames) {
    detail::State& state = detail::GetState();
    const std::lock_guard<std::mutex> lock(state.mutex);
    state.history = std::max<size_t>(frames, 1);
    detail::DropOldFrames(state);
}

void Clear() {
    detail::State& state = detail::GetState();
    const std::lock_guard<std::mutex> lock(state.mutex);
    detail::Drain(state);
    for (detail::DomainState& entry : state.domains) {
        entry.frames.clear();
        entry.current.zones.clear();
        entry.current.samples.clear();
        entry.current.markers.clear();
    }
}

} // namespace chrono_compute::profiler
