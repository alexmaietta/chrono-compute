// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/profiler/track.h"

#include <fmt/format.h>

#include "chrono_compute/profiler/state.h"

namespace chrono_compute::profiler {

std::vector<Track> GetTracks() {
    detail::State& state = detail::GetState();
    const std::lock_guard<std::mutex> lock(state.mutex);
    std::vector<Track> tracks;
    tracks.reserve(state.tracks.size());
    for (const detail::TrackEntry& entry : state.tracks) {
        tracks.push_back(entry.track);
    }
    return tracks;
}

uint32_t AddGpuTrack(std::string_view name) {
    detail::State& state = detail::GetState();
    const std::lock_guard<std::mutex> lock(state.mutex);
    state.tracks.push_back({{std::string(name), true}, 0});
    return uint32_t(state.tracks.size() - 1);
}

void SetTrackOffset(uint32_t track, int64_t offsetNs) {
    detail::State& state = detail::GetState();
    const std::lock_guard<std::mutex> lock(state.mutex);
    state.offsets[track] = offsetNs;
}

void AddZone(uint64_t frame, const Zone& zone, Domain domain) {
    detail::State& state = detail::GetState();
    const std::lock_guard<std::mutex> lock(state.mutex);
    if (domain.Index() >= state.domains.size()) {
        return;
    }
    Zone shifted = zone;
    if (const auto offset = state.offsets.find(zone.track); offset != state.offsets.end()) {
        shifted.startNs = uint64_t(int64_t(zone.startNs) + offset->second);
        shifted.endNs = uint64_t(int64_t(zone.endNs) + offset->second);
    }
    if (Frame* kept = detail::FindFrame(state.domains[domain.Index()], frame)) {
        kept->zones.push_back(shifted);
    }
}

Track detail::DescribeTrack(const std::vector<Track>& tracks, uint32_t index) {
    if (index < tracks.size()) {
        return tracks[index];
    }
    return {fmt::format("Track {}", index), false};
}

} // namespace chrono_compute::profiler
