// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "chrono_compute/profiler/zone.h"
#include "chrono_compute/profiler_export.h"

namespace chrono_compute::profiler {

struct Zone {
    ZoneId id;
    uint32_t track = 0;
    uint32_t depth = 0;
    uint64_t startNs = 0;
    uint64_t endNs = 0;
};

struct Sample {
    ZoneId id;
    uint32_t track = 0;
    uint64_t timeNs = 0;
    double value = 0;
};

struct Marker {
    ZoneId id;
    uint32_t track = 0;
    uint64_t timeNs = 0;
};

struct Frame {
    uint64_t index = 0;
    uint64_t startNs = 0;
    uint64_t endNs = 0;
    std::vector<Zone> zones;
    std::vector<Sample> samples;
    std::vector<Marker> markers;
    uint32_t domain = 0;
};

CHRONO_COMPUTE_PROFILER_API void BeginFrame(Domain domain = Domain::Current());

CHRONO_COMPUTE_PROFILER_API uint64_t GetCurrentFrame(Domain domain = Domain::Current());

CHRONO_COMPUTE_PROFILER_API std::vector<Frame> GetFrames(Domain domain = Domain::Current());

CHRONO_COMPUTE_PROFILER_API std::vector<Frame> GetAllFrames();

CHRONO_COMPUTE_PROFILER_API void SetHistory(size_t frames);

CHRONO_COMPUTE_PROFILER_API void Clear();

} // namespace chrono_compute::profiler
