// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>
#include <string_view>

#include "chrono_compute/profiler/zone.h"
#include "chrono_compute/profiler_export.h"

namespace chrono_compute::profiler {

CHRONO_COMPUTE_PROFILER_API void SetEnabled(bool enabled);

CHRONO_COMPUTE_PROFILER_API bool IsEnabled();

CHRONO_COMPUTE_PROFILER_API uint64_t GetTime();

CHRONO_COMPUTE_PROFILER_API void SetThreadName(std::string_view name);

CHRONO_COMPUTE_PROFILER_API void RecordCounter(ZoneId id, double value);

CHRONO_COMPUTE_PROFILER_API void RecordCounter(std::string_view name, double value);

CHRONO_COMPUTE_PROFILER_API void Mark(ZoneId id);

CHRONO_COMPUTE_PROFILER_API void Mark(std::string_view name);

struct SinkList;

class CHRONO_COMPUTE_PROFILER_API ScopedZone {
  public:
    explicit ScopedZone(ZoneId zone);
    ~ScopedZone();
    ScopedZone(const ScopedZone&) = delete;
    ScopedZone& operator=(const ScopedZone&) = delete;

  private:
    ZoneId m_zone;
    uint64_t m_startNs = 0;
    bool m_recording = false;
    const SinkList* m_sinks = nullptr;
};

} // namespace chrono_compute::profiler

#define CHRONO_COMPUTE_PROFILER_CONCAT_(a, b) a##b
#define CHRONO_COMPUTE_PROFILER_CONCAT(a, b) CHRONO_COMPUTE_PROFILER_CONCAT_(a, b)

#define CHRONO_COMPUTE_ZONE(name)                                                                  \
    static const ::chrono_compute::profiler::ZoneId CHRONO_COMPUTE_PROFILER_CONCAT(                \
        chronoZoneId, __LINE__) = ::chrono_compute::profiler::ZoneId::Named(name);                 \
    const ::chrono_compute::profiler::ScopedZone CHRONO_COMPUTE_PROFILER_CONCAT(                   \
        chronoZone, __LINE__)(CHRONO_COMPUTE_PROFILER_CONCAT(chronoZoneId, __LINE__))

#define CHRONO_COMPUTE_COUNTER(name, value)                                                        \
    do {                                                                                           \
        static const ::chrono_compute::profiler::ZoneId chronoCounterId =                          \
            ::chrono_compute::profiler::ZoneId::Named(name);                                       \
        ::chrono_compute::profiler::RecordCounter(chronoCounterId, double(value));                 \
    } while (false)

#define CHRONO_COMPUTE_MARK(name)                                                                  \
    do {                                                                                           \
        static const ::chrono_compute::profiler::ZoneId chronoMarkId =                             \
            ::chrono_compute::profiler::ZoneId::Named(name);                                       \
        ::chrono_compute::profiler::Mark(chronoMarkId);                                            \
    } while (false)
