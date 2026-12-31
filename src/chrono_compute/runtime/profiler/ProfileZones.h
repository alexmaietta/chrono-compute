// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <memory>
#include <optional>
#include <vector>

#include "chrono_compute/runtime/profiler/Profiler.h"

namespace chrono_compute {

struct TrackState;

struct OpenZone {
    OpenZone(TrackState& zone_track, const ProfileName& name);

    TrackState& track;
    ProfileDomain domain;
    ProfileZone zone;
};

class ScopedZone {
  public:
    explicit ScopedZone(const ProfileName& name);
    ~ScopedZone();

    ScopedZone(const ScopedZone&) = delete;
    ScopedZone& operator=(const ScopedZone&) = delete;

  private:
    const ProfileName m_name;
    std::shared_ptr<const std::vector<std::shared_ptr<ProfileSink>>> m_sinks;
    std::optional<OpenZone> m_recorded;
};

}  // namespace chrono_compute

#define CHRONO_COMPUTE_PROFILE_JOIN_TOKENS(a, b) a##b
#define CHRONO_COMPUTE_PROFILE_JOIN(a, b) CHRONO_COMPUTE_PROFILE_JOIN_TOKENS(a, b)
#define CHRONO_COMPUTE_PROFILE_NAME(variable, name)                                                \
    static const ::chrono_compute::ProfileName variable("" name)

#ifdef CHRONO_COMPUTE_PROFILE_DISABLED

#define CHRONO_COMPUTE_PROFILE_ZONE(name) static_cast<void>("" name)
#define CHRONO_COMPUTE_PROFILE_COUNTER(name, value)                                                \
    static_cast<void>(sizeof("" name) + sizeof((value)))
#define CHRONO_COMPUTE_PROFILE_MARK(name) static_cast<void>("" name)
#define CHRONO_COMPUTE_PROFILE_FRAME() static_cast<void>(0)

#else

#define CHRONO_COMPUTE_PROFILE_ZONE(name)                                                          \
    CHRONO_COMPUTE_PROFILE_NAME(CHRONO_COMPUTE_PROFILE_JOIN(cc_zone_name_, __LINE__), name);       \
    const ::chrono_compute::ScopedZone CHRONO_COMPUTE_PROFILE_JOIN(cc_zone_, __LINE__)(            \
        CHRONO_COMPUTE_PROFILE_JOIN(cc_zone_name_, __LINE__)                                       \
    )

#define CHRONO_COMPUTE_PROFILE_COUNTER(name, value)                                                \
    do                                                                                             \
    {                                                                                              \
        CHRONO_COMPUTE_PROFILE_NAME(cc_counter_name, name);                                        \
        ::chrono_compute::RecordCounter(cc_counter_name, static_cast<double>(value));              \
    } while (false)

#define CHRONO_COMPUTE_PROFILE_MARK(name)                                                          \
    do                                                                                             \
    {                                                                                              \
        CHRONO_COMPUTE_PROFILE_NAME(cc_mark_name, name);                                           \
        ::chrono_compute::RecordMark(cc_mark_name);                                                \
    } while (false)

#define CHRONO_COMPUTE_PROFILE_FRAME() ::chrono_compute::ProfileDomain::Current().BeginFrame()

#endif
