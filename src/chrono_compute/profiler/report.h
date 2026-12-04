// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "chrono_compute/profiler/frame.h"
#include "chrono_compute/profiler_export.h"

namespace chrono_compute::profiler {

struct ReportNode {
    std::string name;
    double ms = 0;
    double calls = 0;
    double percent = 0;
    double minMs = 0;
    double maxMs = 0;
    std::vector<ReportNode> children;
};

struct ReportTrack {
    std::string name;
    bool gpu = false;
    double ms = 0;
    std::vector<ReportNode> zones;
};

struct ReportCounter {
    std::string name;
    size_t samples = 0;
    double mean = 0;
    double min = 0;
    double max = 0;
    double last = 0;
};

struct Report {
    size_t frames = 0;
    double frameMs = 0;
    std::vector<ReportTrack> tracks;
    std::vector<ReportCounter> counters;
    size_t markers = 0;
};

enum class ZoneOrder : int { Recorded, Slowest };

struct ReportFilter {
    uint32_t depth = 8;
    double minMs = 0;
    ZoneOrder order = ZoneOrder::Recorded;
};

CHRONO_COMPUTE_PROFILER_API Report Summarize(const std::vector<Frame>& frames);

CHRONO_COMPUTE_PROFILER_API std::string FormatReport(const Report& report,
                                                     const ReportFilter& filter = {});

CHRONO_COMPUTE_PROFILER_API std::string FormatReportJson(const Report& report);

} // namespace chrono_compute::profiler
