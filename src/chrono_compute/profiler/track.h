// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "chrono_compute/profiler/frame.h"
#include "chrono_compute/profiler_export.h"

namespace chrono_compute::profiler {

struct Track {
    std::string name;
    bool gpu = false;
};

CHRONO_COMPUTE_PROFILER_API std::vector<Track> GetTracks();

CHRONO_COMPUTE_PROFILER_API uint32_t AddGpuTrack(std::string_view name);

CHRONO_COMPUTE_PROFILER_API void SetTrackOffset(uint32_t track, int64_t offsetNs);

CHRONO_COMPUTE_PROFILER_API void AddZone(uint64_t frame, const Zone& zone,
                                         Domain domain = Domain::Main());

} // namespace chrono_compute::profiler
