// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/profiler/ProfileTrace.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <set>

#include <nlohmann/json.hpp>

namespace chrono_compute {

namespace {

struct Lane {
    int process;
    size_t thread;
};

class TraceWriter {
  public:
    explicit TraceWriter(uint64_t origin_ns);

    void AddFrame(const ProfileFrame& frame);
    std::string Write() const;

  private:
    static constexpr int frames_process = 1;
    static constexpr int cpu_process = 2;
    static constexpr int gpu_process = 3;

    Lane UseDomain(const ProfileDomain& domain);
    Lane UseTrack(uint32_t index);

    void AddName(const char* kind, const Lane& lane, const std::string& name);
    void AddSpan(const std::string& name, const Lane& lane, uint64_t start_ns, uint64_t end_ns);
    void AddSample(const ProfileSample& sample);
    void AddMark(const ProfileMark& mark);

    const uint64_t m_origin_ns;
    const std::vector<ProfileTrack> m_tracks;
    std::set<uint32_t> m_used_tracks;
    std::vector<ProfileDomain> m_domains;
    nlohmann::ordered_json m_events = nlohmann::ordered_json::array();
};

double ConvertToMicroseconds(int64_t ns)
{
    constexpr double ns_per_us = 1e3;
    return static_cast<double>(ns) / ns_per_us;
}

uint64_t FindEarliestTime(const std::vector<ProfileFrame>& frames)
{
    uint64_t earliest_ns = std::numeric_limits<uint64_t>::max();
    for (const ProfileFrame& frame : frames)
    {
        earliest_ns = std::min(earliest_ns, frame.start_ns);
        for (const ProfileZone& zone : frame.zones)
            earliest_ns = std::min(earliest_ns, zone.start_ns);
    }
    return earliest_ns;
}

TraceWriter::TraceWriter(uint64_t origin_ns)
    : m_origin_ns(origin_ns),
      m_tracks(GetProfileTracks())
{
    AddName("process_name", {frames_process, 0}, "Frames");
    AddName("process_name", {cpu_process, 0}, "CPU");
    AddName("process_name", {gpu_process, 0}, "GPU");
}

void TraceWriter::AddFrame(const ProfileFrame& frame)
{
    const std::string name = "Frame " + std::to_string(frame.index);
    AddSpan(name, UseDomain(frame.domain), frame.start_ns, frame.end_ns);

    for (const ProfileZone& zone : frame.zones)
        AddSpan(zone.name.GetText(), UseTrack(zone.track), zone.start_ns, zone.end_ns);
    for (const ProfileSample& sample : frame.samples)
        AddSample(sample);
    for (const ProfileMark& mark : frame.marks)
        AddMark(mark);
}

std::string TraceWriter::Write() const
{
    const nlohmann::ordered_json trace = {{"displayTimeUnit", "ms"}, {"traceEvents", m_events}};
    return trace.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace) + "\n";
}

Lane TraceWriter::UseDomain(const ProfileDomain& domain)
{
    const auto found = std::find(m_domains.begin(), m_domains.end(), domain);
    const Lane lane = {frames_process, static_cast<size_t>(found - m_domains.begin())};
    if (found == m_domains.end())
    {
        m_domains.push_back(domain);
        AddName("thread_name", lane, domain.GetName());
    }
    return lane;
}

Lane TraceWriter::UseTrack(uint32_t index)
{
    const ProfileTrack& track = m_tracks.at(index);
    const Lane lane = {track.is_gpu ? gpu_process : cpu_process, index};
    const bool is_new = m_used_tracks.insert(index).second;
    if (is_new)
        AddName("thread_name", lane, track.name);
    return lane;
}

void TraceWriter::AddName(const char* kind, const Lane& lane, const std::string& name)
{
    m_events.push_back(
        {{"name", kind},
         {"ph", "M"},
         {"pid", lane.process},
         {"tid", lane.thread},
         {"args", {{"name", name}}}}
    );
}

void TraceWriter::AddSpan(
    const std::string& name,
    const Lane& lane,
    uint64_t start_ns,
    uint64_t end_ns
)
{
    const double start = ConvertToMicroseconds(start_ns - m_origin_ns);
    const double duration = ConvertToMicroseconds(end_ns - start_ns);
    m_events.push_back(
        {{"name", name},
         {"ph", "X"},
         {"pid", lane.process},
         {"tid", lane.thread},
         {"ts", start},
         {"dur", duration}}
    );
}

void TraceWriter::AddSample(const ProfileSample& sample)
{
    const Lane lane = UseTrack(sample.track);
    const double time = ConvertToMicroseconds(sample.time_ns - m_origin_ns);
    m_events.push_back(
        {{"name", sample.name.GetText()},
         {"ph", "C"},
         {"pid", lane.process},
         {"tid", lane.thread},
         {"ts", time},
         {"args", {{"value", sample.value}}}}
    );
}

void TraceWriter::AddMark(const ProfileMark& mark)
{
    const Lane lane = UseTrack(mark.track);
    const double time = ConvertToMicroseconds(mark.time_ns - m_origin_ns);
    m_events.push_back(
        {{"name", mark.name.GetText()},
         {"ph", "i"},
         {"pid", lane.process},
         {"tid", lane.thread},
         {"s", "t"},
         {"ts", time}}
    );
}

}  // namespace

std::string FormatChromeTrace(const std::vector<ProfileFrame>& frames)
{
    TraceWriter trace(FindEarliestTime(frames));
    for (const ProfileFrame& frame : frames)
        trace.AddFrame(frame);
    return trace.Write();
}

}  // namespace chrono_compute
