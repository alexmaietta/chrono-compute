// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/device/GpuZone.h"

#include <algorithm>
#include <utility>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/Logger.h"
#include "chrono_compute/runtime/device/DeviceState.h"
#include "chrono_compute/runtime/profiler/ProfilerState.h"

namespace chrono_compute {

namespace {

struct LiveRecorders {
    static LiveRecorders& Get()
    {
        static LiveRecorders& live = *new LiveRecorders();
        return live;
    }

    std::mutex mutex;
    std::vector<GpuZoneRecorder*> recorders;
};

void CollectGpuZones()
{
    LiveRecorders& live = LiveRecorders::Get();
    const std::lock_guard<std::mutex> lock(live.mutex);
    for (GpuZoneRecorder* recorder : live.recorders)
        recorder->Collect();
}

bool IsFinished(const GpuZone& zone, const GpuClock& clock)
{
    return zone.stream->HasReached(zone.end_mark) && clock.HasReached(*zone.anchor);
}

}  // namespace

GpuClock::GpuClock(IDevice& device, DeviceHealth& health)
    : m_device(device),
      m_health(health),
      m_queue(device.CreateQueue({QueueKind::Compute, 0, QueueAccess::Shared})),
      m_fence(device.CreateFence())
{
    m_health.Watch(m_fence);
}

GpuClock::~GpuClock()
{
    m_health.Wait(*m_fence, m_submitted);
}

std::shared_ptr<GpuAnchor> GpuClock::GetAnchor()
{
    constexpr uint64_t interval_ns = 100'000'000;
    constexpr uint64_t window_ns = 1'000'000'000;

    const uint64_t now_ns = GetProfileTime();
    const auto is_expired = [&](const GpuAnchor& anchor) {
        return now_ns - anchor.recorded_ns > window_ns && HasReached(anchor);
    };
    while (!m_anchors.empty() && is_expired(*m_anchors.front()))
        m_anchors.pop_front();

    const bool is_recent =
        !m_anchors.empty() && now_ns - m_anchors.back()->recorded_ns < interval_ns;
    if (is_recent)
        return m_anchors.back();

    auto anchor = std::make_shared<GpuAnchor>();
    anchor->timestamp = m_device.CreateTimestamp();
    anchor->commands = m_device.CreateCommandList(QueueKind::Compute, CommandListUsage::Once);
    anchor->commands->WriteTimestamp(*anchor->timestamp);
    anchor->mark = m_submitted + 1;
    anchor->recorded_ns = GetProfileTime();
    m_health.Run([&] { m_queue->Submit(*anchor->commands, *m_fence, anchor->mark); });
    m_submitted = anchor->mark;

    m_anchors.push_back(anchor);
    return anchor;
}

bool GpuClock::HasReached(const GpuAnchor& anchor) const
{
    return m_fence->GetCompletedValue() >= anchor.mark;
}

uint64_t GpuClock::ReadTime(const ITimestamp& timestamp, GpuAnchor& anchor) const
{
    if (!anchor.time_ns)
        anchor.time_ns = EstimateTime(anchor);

    const uint64_t anchor_gpu_ns = anchor.timestamp->ReadNanoseconds();
    const int64_t offset_ns = static_cast<int64_t>(timestamp.ReadNanoseconds() - anchor_gpu_ns);
    return *anchor.time_ns + offset_ns;
}

void GpuClock::Synchronize() const
{
    m_health.Wait(*m_fence, m_submitted);
}

uint64_t GpuClock::EstimateTime(const GpuAnchor& anchor) const
{
    const uint64_t anchor_gpu_ns = anchor.timestamp->ReadNanoseconds();
    uint64_t earliest_possible_ns = anchor.recorded_ns;
    for (const std::shared_ptr<GpuAnchor>& earlier : m_anchors)
    {
        if (earlier->recorded_ns >= anchor.recorded_ns)
            break;

        const uint64_t gap_ns = anchor_gpu_ns - earlier->timestamp->ReadNanoseconds();
        earliest_possible_ns = std::max(earliest_possible_ns, earlier->recorded_ns + gap_ns);
    }
    return earliest_possible_ns;
}

GpuZone::GpuZone(
    const OpenZone& open_zone,
    std::shared_ptr<StreamState> zone_stream,
    std::shared_ptr<ITimestamp> start_timestamp,
    std::shared_ptr<ITimestamp> end_timestamp,
    std::shared_ptr<GpuAnchor> zone_anchor
)
    : open(open_zone),
      stream(std::move(zone_stream)),
      start(std::move(start_timestamp)),
      end(std::move(end_timestamp)),
      anchor(std::move(zone_anchor))
{
}

GpuZone::~GpuZone()
{
    if (start)
        stream->Retire(std::move(start));
    if (end)
        stream->Retire(std::move(end));
}

GpuZoneRecorder::GpuZoneRecorder(
    std::string device_alias,
    std::shared_ptr<IDevice> device,
    std::shared_ptr<DeviceHealth> health
)
    : m_alias(std::move(device_alias)),
      m_device(std::move(device)),
      m_health(std::move(health))
{
    static std::once_flag registration;
    std::call_once(registration, [] { AddProfileCollector(CollectGpuZones); });

    LiveRecorders& live = LiveRecorders::Get();
    const std::lock_guard<std::mutex> lock(live.mutex);
    live.recorders.push_back(this);
}

GpuZoneRecorder::~GpuZoneRecorder()
{
    {
        LiveRecorders& live = LiveRecorders::Get();
        const std::lock_guard<std::mutex> lock(live.mutex);
        std::vector<GpuZoneRecorder*>& recorders = live.recorders;
        recorders.erase(std::find(recorders.begin(), recorders.end(), this));
    }

    try
    {
        FinishPending();
    }
    catch (const Error& error)
    {
        LogWarning("Device '{}' lost the GPU times of its last zones, {}", m_alias, error.what());
    }
}

std::unique_ptr<GpuZone> GpuZoneRecorder::Open(
    const ProfileName& name,
    const std::shared_ptr<StreamState>& stream
)
{
    std::unique_lock<std::mutex> lock(m_mutex);
    TrackState& track = ResolveTrack(stream);
    if (!m_clock)
        m_clock.emplace(*m_device, *m_health);
    std::shared_ptr<GpuAnchor> anchor = m_clock->GetAnchor();
    std::shared_ptr<ITimestamp> start = TakeTimestamp();
    std::shared_ptr<ITimestamp> end = TakeTimestamp();
    lock.unlock();

    stream->WriteTimestamp(*start);
    const OpenZone open(track, name);
    return std::make_unique<GpuZone>(
        open, stream, std::move(start), std::move(end), std::move(anchor)
    );
}

void GpuZoneRecorder::Close(std::unique_ptr<GpuZone> zone)
{
    OpenZone& open = zone->open;
    open.track.open_count--;

    const std::optional<uint64_t> frame = open.domain.GetCurrentFrame();
    if (!frame || zone->stream->IsCapturing())
        return;

    zone->end_mark = zone->stream->WriteTimestamp(*zone->end);
    zone->frame = *frame;

    const std::lock_guard<std::mutex> lock(m_mutex);
    m_pending[open.track.index].push_back(std::move(zone));
}

void GpuZoneRecorder::Collect()
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    PublishFinished();
}

void GpuZoneRecorder::Finish()
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    if (m_clock)
        m_clock->Synchronize();
}

TrackState& GpuZoneRecorder::ResolveTrack(const std::shared_ptr<StreamState>& stream)
{
    for (auto entry = m_tracks.begin(); entry != m_tracks.end();)
        entry = entry->first.expired() ? m_tracks.erase(entry) : std::next(entry);

    TrackState*& track = m_tracks[stream];
    if (!track)
    {
        const std::string name = m_alias + " stream " + std::to_string(m_stream_count++);
        track = &AddTrack({name, true});
    }
    return *track;
}

std::shared_ptr<ITimestamp> GpuZoneRecorder::TakeTimestamp()
{
    if (m_unused.empty())
        PublishFinished();
    if (m_unused.empty())
        return m_device->CreateTimestamp();

    std::shared_ptr<ITimestamp> timestamp = std::move(m_unused.back());
    m_unused.pop_back();
    return timestamp;
}

void GpuZoneRecorder::FinishPending()
{
    for (const auto& [track, zones] : m_pending)
    {
        for (const std::unique_ptr<GpuZone>& zone : zones)
            zone->stream->Synchronize();
    }
    if (m_clock)
        m_clock->Synchronize();
    PublishFinished();
}

void GpuZoneRecorder::PublishFinished()
{
    if (!m_clock)
        return;

    const GpuClock& clock = *m_clock;
    try
    {
        for (auto entry = m_pending.begin(); entry != m_pending.end();)
        {
            std::deque<std::unique_ptr<GpuZone>>& zones = entry->second;
            while (!zones.empty() && IsFinished(*zones.front(), clock))
            {
                Publish(*zones.front(), clock);
                zones.pop_front();
            }
            entry = zones.empty() ? m_pending.erase(entry) : std::next(entry);
        }
    }
    catch (const Error&)
    {
        m_pending.clear();
        throw;
    }
}

void GpuZoneRecorder::Publish(GpuZone& zone, const GpuClock& clock)
{
    ProfileZone& timed = zone.open.zone;
    timed.start_ns = clock.ReadTime(*zone.start, *zone.anchor);
    timed.end_ns = clock.ReadTime(*zone.end, *zone.anchor);
    zone.open.domain.AddZone(zone.frame, timed);

    m_unused.push_back(std::move(zone.start));
    m_unused.push_back(std::move(zone.end));
}

ScopedGpuZone::ScopedGpuZone(const ProfileName& name, const Stream& stream)
    : m_cpu_zone(name),
      m_stream(stream)
{
    if (IsProfiling() && !stream.IsCapturing())
        m_gpu_zone = stream.m_device.m_state->gpu_zones.Open(name, stream.m_state);

    stream.m_state->BeginLabel(name.GetText());
}

ScopedGpuZone::~ScopedGpuZone()
{
    m_stream.m_state->EndLabel();
    if (!m_gpu_zone)
        return;

    const ProfileName name = m_gpu_zone->open.zone.name;
    try
    {
        m_stream.m_device.m_state->gpu_zones.Close(std::move(m_gpu_zone));
    }
    catch (const Error& error)
    {
        LogWarning("The GPU time of zone {} was lost, {}", name.GetText(), error.what());
    }
}

}  // namespace chrono_compute
