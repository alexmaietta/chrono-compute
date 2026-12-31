// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "chrono_compute/runtime/profiler/ProfileTrace.h"
#include "support/ProfileRecording.h"

using namespace chrono_compute;

using nlohmann::json;

namespace {

ProfileFrame MakeFrame()
{
    return ProfileFrame{ProfileDomain("trace domain"), 0, 1000, 9000, {}, {}, {}};
}

uint32_t AddThreadTrack(const std::string& name)
{
    const ProfileRecording recording;
    SetThreadName(name);
    RecordMark(ProfileName("track"));
    return recording.Finish().marks.at(0).track;
}

json MakeName(const char* kind, int process, uint32_t thread, const char* name)
{
    return {
        {"name", kind}, {"ph", "M"}, {"pid", process}, {"tid", thread}, {"args", {{"name", name}}}
    };
}

json FindEvent(const std::vector<ProfileFrame>& frames, const std::string& name)
{
    const json trace = json::parse(FormatChromeTrace(frames));
    for (const json& event : trace.at("traceEvents"))
    {
        if (event.at("name") == name)
            return event;
    }
    return nullptr;
}

}  // namespace

TEST(PROFILER_trace, holds_every_event_and_names_its_lane)
{
    ProfileZone zone{ProfileName("kernel")};
    zone.track = AddGpuTrack("trace queue");
    zone.start_ns = 2000;
    zone.end_ns = 3500;

    ProfileSample sample{ProfileName("load")};
    sample.track = AddThreadTrack("trace thread");
    sample.time_ns = 4000;
    sample.value = 7;

    ProfileMark mark{ProfileName("reset")};
    mark.track = sample.track;
    mark.time_ns = 5000;

    ProfileFrame frame = MakeFrame();
    frame.zones = {zone};
    frame.samples = {sample};
    frame.marks = {mark};

    const uint32_t gpu = zone.track;
    const uint32_t cpu = sample.track;
    const json expected = {
        MakeName("process_name", 1, 0, "Frames"),
        MakeName("process_name", 2, 0, "CPU"),
        MakeName("process_name", 3, 0, "GPU"),
        MakeName("thread_name", 1, 0, "trace domain"),
        {{"name", "Frame 0"}, {"ph", "X"}, {"pid", 1}, {"tid", 0}, {"ts", 0}, {"dur", 8}},
        MakeName("thread_name", 3, gpu, "trace queue"),
        {{"name", "kernel"}, {"ph", "X"}, {"pid", 3}, {"tid", gpu}, {"ts", 1}, {"dur", 1.5}},
        MakeName("thread_name", 2, cpu, "trace thread"),
        {{"name", "load"},
         {"ph", "C"},
         {"pid", 2},
         {"tid", cpu},
         {"ts", 3},
         {"args", {{"value", 7}}}},
        {{"name", "reset"}, {"ph", "i"}, {"pid", 2}, {"tid", cpu}, {"s", "t"}, {"ts", 4}}
    };

    const json trace = json::parse(FormatChromeTrace({frame}));
    EXPECT_EQ(trace.at("displayTimeUnit"), "ms");
    EXPECT_EQ(trace.at("traceEvents"), expected);
}

TEST(PROFILER_trace, starts_at_the_earliest_zone)
{
    ProfileZone zone{ProfileName("started before its frame")};
    zone.track = AddGpuTrack("early queue");
    zone.start_ns = 500;
    zone.end_ns = 1500;
    ProfileFrame frame = MakeFrame();
    frame.zones = {zone};

    const json early = FindEvent({frame}, "started before its frame");
    EXPECT_EQ(early.at("ts"), 0);
    EXPECT_EQ(early.at("dur"), 1);
    EXPECT_EQ(FindEvent({frame}, "Frame 0").at("ts"), 0.5);
}

TEST(PROFILER_trace, stays_valid_json_for_bad_names_and_values)
{
    ProfileSample sample{ProfileName("caf\xc3\xa9 \xff\xc3")};
    sample.track = AddGpuTrack("json queue");
    sample.time_ns = 1000;
    sample.value = std::numeric_limits<double>::quiet_NaN();
    ProfileFrame frame = MakeFrame();
    frame.samples = {sample};

    const json event = FindEvent({frame}, "caf\u00e9 \ufffd\ufffd");
    EXPECT_EQ(event.at("args"), json({{"value", nullptr}}));
}

TEST(PROFILER_trace, no_frames_make_a_valid_trace)
{
    EXPECT_EQ(FindEvent({}, "process_name"), MakeName("process_name", 1, 0, "Frames"));
}
