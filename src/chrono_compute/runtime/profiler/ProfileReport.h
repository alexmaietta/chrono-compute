// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "chrono_compute/runtime/profiler/Profiler.h"

namespace chrono_compute {

struct ReportZone {
    std::string name;
    double ms = 0;
    double calls = 0;
    double percent = 0;
    double min_ms = 0;
    double max_ms = 0;
    std::vector<ReportZone> children;
};

struct ReportTrack {
    std::string name;
    bool is_gpu = false;
    double ms = 0;
    std::vector<ReportZone> zones;
};

struct ReportCounter {
    std::string name;
    size_t samples = 0;
    double mean = 0;
    double min = 0;
    double max = 0;
    double last = 0;
};

enum class ReportOrder { Recorded, Slowest };

struct ReportFilter {
    int max_depth = 8;
    double min_ms = 0;
    ReportOrder order = ReportOrder::Recorded;
};

struct ProfileReport {
    static ProfileReport Summarize(const std::vector<ProfileFrame>& frames);

    std::string FormatText(const ReportFilter& filter = {}) const;
    std::string FormatJson() const;

    size_t frames = 0;
    double frame_ms = 0;
    size_t marks = 0;
    std::vector<ReportTrack> tracks;
    std::vector<ReportCounter> counters;
};

}  // namespace chrono_compute
