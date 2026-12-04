// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/profiler/report.h"

#include <algorithm>
#include <map>
#include <utility>

#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include "chrono_compute/profiler/state.h"
#include "chrono_compute/profiler/track.h"

namespace chrono_compute::profiler {
namespace {

constexpr int kNameWidth = 56;
constexpr int kValueWidth = 12;
constexpr int kPercentWidth = 9;
constexpr int kCounterNameWidth = 40;
constexpr int kIndent = 2;

double DurationMs(uint64_t startNs, uint64_t endNs) {
    return double(endNs - startNs) * 1e-6;
}

void Gather(std::vector<ReportNode>& roots, std::vector<const Zone*> zones) {
    std::sort(zones.begin(), zones.end(), [](const Zone* a, const Zone* b) {
        return a->startNs != b->startNs ? a->startNs < b->startNs : a->depth < b->depth;
    });

    std::vector<ReportNode*> path;
    for (const Zone* zone : zones) {
        path.resize(std::min<size_t>(zone->depth, path.size()));
        std::vector<ReportNode>& siblings = path.empty() ? roots : path.back()->children;
        const std::string_view name = zone->id.Name();
        auto node = std::find_if(siblings.begin(), siblings.end(),
                                 [name](const ReportNode& entry) { return entry.name == name; });
        if (node == siblings.end()) {
            siblings.emplace_back().name = name;
            node = siblings.end() - 1;
        }

        const double ms = DurationMs(zone->startNs, zone->endNs);
        node->minMs = node->calls == 0 ? ms : std::min(node->minMs, ms);
        node->maxMs = std::max(node->maxMs, ms);
        node->ms += ms;
        node->calls += 1;
        path.push_back(&*node);
    }
}

void Average(std::vector<ReportNode>& nodes, double frames, double frameMs) {
    for (ReportNode& node : nodes) {
        node.ms /= frames;
        node.calls /= frames;
        node.percent = frameMs > 0 ? 100 * node.ms / frameMs : 0;
        Average(node.children, frames, frameMs);
    }
}

void AddLines(std::string& text, const std::vector<ReportNode>& nodes, const ReportFilter& filter,
              uint32_t depth) {
    std::vector<const ReportNode*> order;
    order.reserve(nodes.size());
    for (const ReportNode& node : nodes) {
        order.push_back(&node);
    }
    if (filter.order == ZoneOrder::Slowest) {
        std::stable_sort(order.begin(), order.end(),
                         [](const ReportNode* a, const ReportNode* b) { return a->ms > b->ms; });
    }

    for (const ReportNode* node : order) {
        if (node->ms < filter.minMs) {
            continue;
        }
        const std::string label = std::string(size_t(kIndent) * (depth + 1), ' ') + node->name;
        text += fmt::format("{:<{}} {:{}.3f} {:{}.2f}%\n", label, kNameWidth, node->ms, kValueWidth,
                            node->percent, kPercentWidth);
        if (depth + 1 < filter.depth) {
            AddLines(text, node->children, filter, depth + 1);
        }
    }
}

nlohmann::json ZonesJson(const std::vector<ReportNode>& nodes) {
    nlohmann::json zones = nlohmann::json::array();
    for (const ReportNode& node : nodes) {
        zones.push_back({{"name", node.name},
                         {"ms", node.ms},
                         {"calls", node.calls},
                         {"percent", node.percent},
                         {"minMs", node.minMs},
                         {"maxMs", node.maxMs},
                         {"children", ZonesJson(node.children)}});
    }
    return zones;
}

} // namespace

Report Summarize(const std::vector<Frame>& frames) {
    Report report;
    if (frames.empty()) {
        return report;
    }

    std::map<uint32_t, std::vector<ReportNode>> roots;
    std::map<uint32_t, double> outermostMs;
    std::map<std::string, ReportCounter> counters;
    std::map<std::string, uint64_t> lastAt;
    for (const Frame& frame : frames) {
        report.frameMs += DurationMs(frame.startNs, frame.endNs);
        std::map<uint32_t, std::vector<const Zone*>> byTrack;
        for (const Zone& zone : frame.zones) {
            byTrack[zone.track].push_back(&zone);
            if (zone.depth == 0) {
                outermostMs[zone.track] += DurationMs(zone.startNs, zone.endNs);
            }
        }
        for (auto& [track, zones] : byTrack) {
            Gather(roots[track], std::move(zones));
        }
        for (const Sample& sample : frame.samples) {
            const std::string name(sample.id.Name());
            ReportCounter& counter = counters[name];
            counter.name = name;
            counter.min = counter.samples == 0 ? sample.value : std::min(counter.min, sample.value);
            counter.max = counter.samples == 0 ? sample.value : std::max(counter.max, sample.value);
            counter.mean += sample.value;
            ++counter.samples;
            if (sample.timeNs >= lastAt[name]) {
                lastAt[name] = sample.timeNs;
                counter.last = sample.value;
            }
        }
        report.markers += frame.markers.size();
    }

    const std::vector<Track> tracks = GetTracks();
    const auto count = double(frames.size());
    report.frames = frames.size();
    report.frameMs /= count;
    for (auto& [index, zones] : roots) {
        Average(zones, count, report.frameMs);
        const Track described = detail::DescribeTrack(tracks, index);
        ReportTrack track;
        track.name = described.name;
        track.gpu = described.gpu;
        track.ms = outermostMs[index] / count;
        track.zones = std::move(zones);
        report.tracks.push_back(std::move(track));
    }
    for (auto& [name, counter] : counters) {
        counter.mean /= double(counter.samples);
        report.counters.push_back(counter);
    }
    return report;
}

std::string FormatReport(const Report& report, const ReportFilter& filter) {
    std::string text = fmt::format("{:<{}} {:>{}} {:>{}}\n", "", kNameWidth, "Duration (ms)",
                                   kValueWidth, "Percent", kPercentWidth + 1);
    text += fmt::format("{:<{}} {:{}.3f}   ({} frames)\n", "Frame", kNameWidth, report.frameMs,
                        kValueWidth, report.frames);
    for (const ReportTrack& track : report.tracks) {
        const std::string title = fmt::format("{} ({})", track.name, track.gpu ? "GPU" : "CPU");
        text += fmt::format("\n{:<{}} {:{}.3f}\n", title, kNameWidth, track.ms, kValueWidth);
        AddLines(text, track.zones, filter, 0);
    }
    if (!report.counters.empty()) {
        text += fmt::format("\n{:<{}} {:>{}} {:>{}} {:>{}} {:>{}}\n", "Counters", kCounterNameWidth,
                            "Mean", kValueWidth, "Min", kValueWidth, "Max", kValueWidth, "Last",
                            kValueWidth);
        for (const ReportCounter& counter : report.counters) {
            text += fmt::format("{:{}}{:<{}} {:{}.6g} {:{}.6g} {:{}.6g} {:{}.6g}\n", "", kIndent,
                                counter.name, kCounterNameWidth - kIndent, counter.mean,
                                kValueWidth, counter.min, kValueWidth, counter.max, kValueWidth,
                                counter.last, kValueWidth);
        }
    }
    if (report.markers > 0) {
        text +=
            fmt::format("\n{:<{}} {:>{}}\n", "Markers", kNameWidth, report.markers, kValueWidth);
    }
    return text;
}

std::string FormatReportJson(const Report& report) {
    nlohmann::json tracks = nlohmann::json::array();
    for (const ReportTrack& track : report.tracks) {
        tracks.push_back({{"name", track.name},
                          {"gpu", track.gpu},
                          {"ms", track.ms},
                          {"zones", ZonesJson(track.zones)}});
    }
    nlohmann::json counters = nlohmann::json::array();
    for (const ReportCounter& counter : report.counters) {
        counters.push_back({{"name", counter.name},
                            {"samples", counter.samples},
                            {"mean", counter.mean},
                            {"min", counter.min},
                            {"max", counter.max},
                            {"last", counter.last}});
    }
    const nlohmann::json json = {{"frames", report.frames},
                                 {"frameMs", report.frameMs},
                                 {"tracks", std::move(tracks)},
                                 {"counters", std::move(counters)},
                                 {"markers", report.markers}};
    return json.dump() + "\n";
}

} // namespace chrono_compute::profiler
