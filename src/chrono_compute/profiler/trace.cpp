// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/profiler/trace.h"

#include <algorithm>
#include <map>

#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include "chrono_compute/profiler/state.h"
#include "chrono_compute/profiler/track.h"

namespace chrono_compute::profiler {
namespace {

constexpr int kCpu = 1;
constexpr int kGpu = 2;
constexpr const char* kFrames = "frames";

nlohmann::json MetaEvent(const char* kind, int pid, const nlohmann::json& tid,
                         const std::string& name) {
    nlohmann::json event = {{"name", kind}, {"ph", "M"}, {"pid", pid}, {"args", {{"name", name}}}};
    if (!tid.is_null()) {
        event["tid"] = tid;
    }
    return event;
}

std::string FramesThread(uint32_t domain) {
    return domain == 0 ? std::string(kFrames) : fmt::format("{}_{}", kFrames, domain);
}

} // namespace

std::string FormatTrace(const std::vector<Frame>& frames) {
    const std::vector<Track> tracks = GetTracks();
    const auto gpu = [&tracks](uint32_t track) { return detail::DescribeTrack(tracks, track).gpu; };
    uint64_t origin = frames.empty() ? 0 : frames.front().startNs;
    for (const Frame& frame : frames) {
        origin = std::min(origin, frame.startNs);
    }
    const auto us = [origin](uint64_t ns) { return double(int64_t(ns - origin)) * 1e-3; };

    nlohmann::json events = nlohmann::json::array();
    events.push_back(MetaEvent("process_name", kCpu, nullptr, "CPU"));
    events.push_back(MetaEvent("process_name", kGpu, nullptr, "GPU"));
    events.push_back(MetaEvent("thread_name", kCpu, kFrames, "Frames"));
    std::map<uint32_t, bool> used;
    std::map<uint32_t, uint32_t> domains;
    for (const Frame& frame : frames) {
        domains[frame.domain] = frame.domain;
        events.push_back({{"name", fmt::format("Frame {}", frame.index)},
                          {"ph", "X"},
                          {"pid", kCpu},
                          {"tid", FramesThread(frame.domain)},
                          {"ts", us(frame.startNs)},
                          {"dur", double(frame.endNs - frame.startNs) * 1e-3}});
        for (const Zone& zone : frame.zones) {
            used[zone.track] = gpu(zone.track);
            events.push_back({{"name", zone.id.Name()},
                              {"ph", "X"},
                              {"pid", gpu(zone.track) ? kGpu : kCpu},
                              {"tid", zone.track},
                              {"ts", us(zone.startNs)},
                              {"dur", double(zone.endNs - zone.startNs) * 1e-3}});
        }
        for (const Sample& sample : frame.samples) {
            events.push_back({{"name", sample.id.Name()},
                              {"ph", "C"},
                              {"pid", kCpu},
                              {"ts", us(sample.timeNs)},
                              {"args", {{"value", sample.value}}}});
        }
        for (const Marker& marker : frame.markers) {
            used[marker.track] = false;
            events.push_back({{"name", marker.id.Name()},
                              {"ph", "i"},
                              {"s", "t"},
                              {"pid", kCpu},
                              {"tid", marker.track},
                              {"ts", us(marker.timeNs)}});
        }
    }
    for (const auto& [domain, index] : domains) {
        if (domain != 0) {
            const std::string label = fmt::format(
                "Frames ({})", Domain::FromIndex(index).value_or(Domain::Main()).Name());
            events.push_back(MetaEvent("thread_name", kCpu, FramesThread(domain), label));
        }
    }
    for (const auto& [track, onGpu] : used) {
        events.push_back(MetaEvent("thread_name", onGpu ? kGpu : kCpu, track,
                                   detail::DescribeTrack(tracks, track).name));
    }

    const nlohmann::json trace = {{"traceEvents", std::move(events)}, {"displayTimeUnit", "ms"}};
    return trace.dump() + "\n";
}

} // namespace chrono_compute::profiler
