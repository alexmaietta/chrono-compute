// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/profiler/ProfileZones.h"

#include "chrono_compute/runtime/profiler/ProfilerState.h"

namespace chrono_compute {

OpenZone::OpenZone(TrackState& zone_track, const ProfileName& name)
    : track(zone_track),
      domain(ProfileDomain::Current()),
      zone{name}
{
    zone.track = track.index;
    zone.depth = track.open_count++;
    zone.start_ns = GetProfileTime();
}

ScopedZone::ScopedZone(const ProfileName& name)
    : m_name(name),
      m_sinks(GetSinks())
{
    CallSinks(m_sinks, [this](ProfileSink& sink) { sink.BeginZone(m_name); });
    if (IsProfiling())
        m_recorded.emplace(GetThreadTrack(), m_name);
}

ScopedZone::~ScopedZone()
{
    if (m_recorded)
    {
        m_recorded->zone.end_ns = GetProfileTime();
        m_recorded->track.open_count--;
        RecordEvent(m_recorded->domain, m_recorded->zone);
    }
    CallSinks(m_sinks, [this](ProfileSink& sink) { sink.EndZone(m_name); });
}

}  // namespace chrono_compute
