// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <variant>
#include <vector>

#include "chrono_compute/runtime/profiler/Profiler.h"

namespace chrono_compute {

struct ProfileSwitches {
    static ProfileSwitches& Get()
    {
        static ProfileSwitches switches;
        return switches;
    }

    bool OpensKernelZones() const
    {
        constexpr std::memory_order relaxed = std::memory_order_relaxed;
        const bool is_observed = profiling.load(relaxed) || sinks.load(relaxed);
        return is_observed && kernel_zones.load(relaxed);
    }

    std::atomic<bool> profiling{false};
    std::atomic<bool> sinks{false};
    std::atomic<bool> kernel_zones{false};
};

struct TrackState {
    TrackState(uint32_t track_index, const ProfileTrack& track)
        : index(track_index),
          description(track)
    {
    }

    const uint32_t index;
    ProfileTrack description;
    std::atomic<uint32_t> open_count{0};
};

TrackState& AddTrack(const ProfileTrack& track);
TrackState& GetThreadTrack();

using ProfileEvent = std::variant<ProfileZone, ProfileSample, ProfileMark>;

void RecordEvent(const ProfileDomain& domain, const ProfileEvent& event);

using ProfileCollector = void (*)();

void AddProfileCollector(ProfileCollector collector);

using ProfileSinks = std::vector<std::shared_ptr<ProfileSink>>;

std::shared_ptr<const ProfileSinks> GetSinks();
void CallSinks(
    const std::shared_ptr<const ProfileSinks>& sinks,
    const std::function<void(ProfileSink&)>& call
) noexcept;

}  // namespace chrono_compute
