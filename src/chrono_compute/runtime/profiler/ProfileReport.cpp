// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/profiler/ProfileReport.h"

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <map>
#include <sstream>
#include <utility>

#include <nlohmann/json.hpp>

namespace chrono_compute {

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_ONLY_SERIALIZE(
    ReportZone,
    name,
    ms,
    calls,
    percent,
    min_ms,
    max_ms,
    children
)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_ONLY_SERIALIZE(
    ReportCounter,
    name,
    samples,
    mean,
    min,
    max,
    last
)

static void to_json(nlohmann::ordered_json& json, const ReportTrack& track)
{
    json = {{"name", track.name}, {"gpu", track.is_gpu}, {"ms", track.ms}, {"zones", track.zones}};
}

namespace {

constexpr int name_width = 56;
constexpr int column_width = 12;

double GetMilliseconds(uint64_t start_ns, uint64_t end_ns)
{
    constexpr double ns_per_ms = 1e6;
    const int64_t elapsed_ns = static_cast<int64_t>(end_ns - start_ns);
    return static_cast<double>(elapsed_ns) / ns_per_ms;
}

ReportZone& ResolveZone(std::vector<ReportZone>& siblings, const std::string& name)
{
    const auto has_name = [&](const ReportZone& zone) { return zone.name == name; };
    const auto found = std::find_if(siblings.begin(), siblings.end(), has_name);
    if (found != siblings.end())
        return *found;

    ReportZone& added = siblings.emplace_back();
    added.name = name;
    return added;
}

void AddCall(ReportZone& summary, double ms)
{
    const bool is_first = summary.calls == 0;
    summary.min_ms = is_first ? ms : std::min(summary.min_ms, ms);
    summary.max_ms = is_first ? ms : std::max(summary.max_ms, ms);
    summary.ms += ms;
    summary.calls += 1;
}

void AddFrame(std::vector<const ProfileZone*> zones, ReportTrack& track)
{
    struct Enclosing {
        bool Contains(const ProfileZone& other) const
        {
            return zone->depth < other.depth && other.start_ns <= zone->end_ns;
        }

        const ProfileZone* zone;
        ReportZone* summary;
    };

    const auto starts_earlier = [](const ProfileZone* a, const ProfileZone* b) {
        return std::make_pair(a->start_ns, a->depth) < std::make_pair(b->start_ns, b->depth);
    };
    std::stable_sort(zones.begin(), zones.end(), starts_earlier);

    std::vector<Enclosing> path;
    for (const ProfileZone* zone : zones)
    {
        while (!path.empty() && !path.back().Contains(*zone))
            path.pop_back();

        const double ms = GetMilliseconds(zone->start_ns, zone->end_ns);
        if (path.empty())
            track.ms += ms;

        std::vector<ReportZone>& siblings =
            path.empty() ? track.zones : path.back().summary->children;
        ReportZone& summary = ResolveZone(siblings, zone->name.GetText());
        AddCall(summary, ms);
        path.push_back({zone, &summary});
    }
}

void AverageZones(std::vector<ReportZone>& zones, double frame_count, double frame_ms)
{
    for (ReportZone& zone : zones)
    {
        zone.ms /= frame_count;
        zone.calls /= frame_count;
        zone.percent = frame_ms > 0 ? 100.0 * zone.ms / frame_ms : 0.0;
        AverageZones(zone.children, frame_count, frame_ms);
    }
}

std::vector<ReportTrack> SummarizeTracks(const std::vector<ProfileFrame>& frames, double frame_ms)
{
    std::map<uint32_t, ReportTrack> summaries;
    for (const ProfileFrame& frame : frames)
    {
        std::map<uint32_t, std::vector<const ProfileZone*>> zones_by_track;
        for (const ProfileZone& zone : frame.zones)
            zones_by_track[zone.track].push_back(&zone);
        for (const auto& [index, zones] : zones_by_track)
            AddFrame(zones, summaries[index]);
    }

    const std::vector<ProfileTrack> known_tracks = GetProfileTracks();
    const double frame_count = static_cast<double>(frames.size());
    std::vector<ReportTrack> tracks;
    for (auto& [index, track] : summaries)
    {
        const ProfileTrack& known = known_tracks.at(index);
        track.name = known.name;
        track.is_gpu = known.is_gpu;
        track.ms /= frame_count;
        AverageZones(track.zones, frame_count, frame_ms);
        tracks.push_back(std::move(track));
    }
    return tracks;
}

ReportCounter SummarizeCounter(
    const std::string& name,
    const std::vector<const ProfileSample*>& samples
)
{
    ReportCounter counter;
    counter.name = name;
    counter.samples = samples.size();
    counter.min = samples.front()->value;
    counter.max = samples.front()->value;

    double total = 0;
    const ProfileSample* last = samples.front();
    for (const ProfileSample* sample : samples)
    {
        counter.min = std::min(counter.min, sample->value);
        counter.max = std::max(counter.max, sample->value);
        total += sample->value;
        if (sample->time_ns >= last->time_ns)
            last = sample;
    }
    counter.mean = total / static_cast<double>(samples.size());
    counter.last = last->value;
    return counter;
}

std::vector<ReportCounter> SummarizeCounters(const std::vector<ProfileFrame>& frames)
{
    std::map<std::string, std::vector<const ProfileSample*>> samples_by_name;
    for (const ProfileFrame& frame : frames)
    {
        for (const ProfileSample& sample : frame.samples)
            samples_by_name[sample.name.GetText()].push_back(&sample);
    }

    std::vector<ReportCounter> counters;
    for (const auto& [name, samples] : samples_by_name)
        counters.push_back(SummarizeCounter(name, samples));
    return counters;
}

void WriteFixed(std::ostream& text, double value, int precision)
{
    text << std::right << std::fixed << std::setprecision(precision) << std::setw(column_width)
         << value;
}

void WriteGeneral(std::ostream& text, double value)
{
    constexpr int significant_digits = 6;
    text << std::right << std::defaultfloat << std::setprecision(significant_digits)
         << std::setw(column_width) << value;
}

void WriteZones(
    std::ostream& text,
    const std::vector<ReportZone>& zones,
    const ReportFilter& filter,
    int depth
)
{
    if (depth > filter.max_depth)
        return;

    std::vector<const ReportZone*> shown;
    for (const ReportZone& zone : zones)
    {
        if (zone.ms >= filter.min_ms)
            shown.push_back(&zone);
    }
    if (filter.order == ReportOrder::Slowest)
    {
        const auto is_slower = [](const ReportZone* a, const ReportZone* b) {
            return a->ms > b->ms;
        };
        std::stable_sort(shown.begin(), shown.end(), is_slower);
    }

    const std::string indent(2 * static_cast<size_t>(depth), ' ');
    for (const ReportZone* zone : shown)
    {
        text << std::left << std::setw(name_width) << indent + zone->name;
        WriteFixed(text, zone->ms, 3);
        WriteFixed(text, zone->calls, 1);
        WriteFixed(text, zone->percent, 2);
        text << "%\n";
        WriteZones(text, zone->children, filter, depth + 1);
    }
}

void WriteCounters(std::ostream& text, const std::vector<ReportCounter>& counters)
{
    constexpr int counter_width = 40;
    text << "\n" << std::left << std::setw(counter_width) << "Counters" << std::right;
    for (const char* heading : {"Mean", "Min", "Max", "Last"})
        text << std::setw(column_width) << heading;
    text << "\n";

    for (const ReportCounter& counter : counters)
    {
        text << "  " << std::left << std::setw(counter_width - 2) << counter.name;
        for (const double value : {counter.mean, counter.min, counter.max, counter.last})
            WriteGeneral(text, value);
        text << "\n";
    }
}

}  // namespace

ProfileReport ProfileReport::Summarize(const std::vector<ProfileFrame>& frames)
{
    ProfileReport report;
    if (frames.empty())
        return report;

    for (const ProfileFrame& frame : frames)
    {
        report.frame_ms += GetMilliseconds(frame.start_ns, frame.end_ns);
        report.marks += frame.marks.size();
    }
    report.frames = frames.size();
    report.frame_ms /= static_cast<double>(frames.size());
    report.tracks = SummarizeTracks(frames, report.frame_ms);
    report.counters = SummarizeCounters(frames);
    return report;
}

std::string ProfileReport::FormatText(const ReportFilter& filter) const
{
    std::ostringstream text;
    text << std::left << std::setw(name_width) << "" << std::right;
    for (const char* heading : {"Time (ms)", "Calls", "Percent"})
        text << std::setw(column_width) << heading;
    text << "\n";

    text << std::left << std::setw(name_width) << "Frame";
    WriteFixed(text, frame_ms, 3);
    text << "   (" << frames << " frames)\n";

    for (const ReportTrack& track : tracks)
    {
        const std::string title = track.name + (track.is_gpu ? " (GPU)" : " (CPU)");
        text << "\n" << std::left << std::setw(name_width) << title;
        WriteFixed(text, track.ms, 3);
        text << "\n";
        WriteZones(text, track.zones, filter, 1);
    }

    if (!counters.empty())
        WriteCounters(text, counters);
    if (marks > 0)
        text << "\n"
             << std::left << std::setw(name_width) << "Marks" << std::right
             << std::setw(column_width) << marks << "\n";
    return text.str();
}

std::string ProfileReport::FormatJson() const
{
    const nlohmann::ordered_json json = {
        {"frames", frames},
        {"frame_ms", frame_ms},
        {"marks", marks},
        {"tracks", tracks},
        {"counters", counters}
    };
    return json.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace) + "\n";
}

}  // namespace chrono_compute
