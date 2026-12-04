// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/profiler/capi.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "chrono_compute/profiler/profiler.h"
#include "chrono_compute/util/capi_call.h"

namespace chrono_compute::profiler {
namespace {

thread_local std::vector<std::unique_ptr<ScopedZone>> t_zones;

}
} // namespace chrono_compute::profiler

using namespace chrono_compute;

extern "C" {

void chrono_compute_profiler_set_enabled(int enabled) {
    profiler::SetEnabled(enabled != 0);
}

int chrono_compute_profiler_enabled(void) {
    return profiler::IsEnabled() ? 1 : 0;
}

chrono_compute_zone chrono_compute_zone_named(const char* name) {
    return profiler::ZoneId::Named(name != nullptr ? name : "").Index();
}

void chrono_compute_zone_begin(chrono_compute_zone zone) {
    if (const std::optional<profiler::ZoneId> id = profiler::ZoneId::FromIndex(zone)) {
        profiler::t_zones.push_back(std::make_unique<profiler::ScopedZone>(*id));
    }
}

void chrono_compute_zone_end(void) {
    if (!profiler::t_zones.empty()) {
        profiler::t_zones.pop_back();
    }
}

void chrono_compute_counter(chrono_compute_zone zone, double value) {
    if (const std::optional<profiler::ZoneId> id = profiler::ZoneId::FromIndex(zone)) {
        profiler::RecordCounter(*id, value);
    }
}

void chrono_compute_mark(chrono_compute_zone zone) {
    if (const std::optional<profiler::ZoneId> id = profiler::ZoneId::FromIndex(zone)) {
        profiler::Mark(*id);
    }
}

chrono_compute_domain chrono_compute_domain_named(const char* name) {
    return profiler::Domain::Named(name != nullptr ? name : "").Index();
}

void chrono_compute_set_thread_domain(chrono_compute_domain domain) {
    if (const std::optional<profiler::Domain> found = profiler::Domain::FromIndex(domain)) {
        profiler::SetThreadDomain(*found);
    }
}

void chrono_compute_set_thread_name(const char* name) {
    profiler::SetThreadName(name != nullptr ? name : "");
}

void chrono_compute_begin_frame(chrono_compute_domain domain) {
    if (const std::optional<profiler::Domain> found = profiler::Domain::FromIndex(domain)) {
        profiler::BeginFrame(*found);
    }
}

size_t chrono_compute_profiler_report(chrono_compute_report_format format, char* buffer,
                                      size_t capacity) {
    std::string text;
    const chrono_compute_status status = capi::Call(capi::kStatusCodes, [&] {
        const std::vector<profiler::Frame> frames = profiler::GetAllFrames();
        switch (format) {
            case CHRONO_COMPUTE_REPORT_TEXT:
                text = profiler::FormatReport(profiler::Summarize(frames));
                break;
            case CHRONO_COMPUTE_REPORT_JSON:
                text = profiler::FormatReportJson(profiler::Summarize(frames));
                break;
            case CHRONO_COMPUTE_REPORT_TRACE:
                text = profiler::FormatTrace(frames);
                break;
            default:
                throw std::invalid_argument("unknown report format");
        }
    });
    if (status != CHRONO_COMPUTE_OK) {
        return 0;
    }
    if (buffer != nullptr && capacity > 0) {
        const size_t copied = std::min(capacity - 1, text.size());
        std::memcpy(buffer, text.data(), copied);
        buffer[copied] = '\0';
    }
    return text.size() + 1;
}
}
