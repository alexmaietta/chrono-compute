// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "chrono_compute/runtime/profiler/ProfileReport.h"

using namespace chrono_compute;

using testing::AllOf;
using testing::HasSubstr;
using testing::IsEmpty;
using testing::Not;
using testing::SizeIs;

namespace {

constexpr uint64_t ns_per_ms = 1'000'000;

uint32_t GetTrack()
{
    static const uint32_t track = AddGpuTrack("report queue");
    return track;
}

ProfileFrame MakeFrame(uint64_t start_ms, uint64_t end_ms)
{
    return ProfileFrame{
        ProfileDomain::Main(), 0, start_ms * ns_per_ms, end_ms * ns_per_ms, {}, {}, {}
    };
}

ProfileZone MakeZone(const char* name, uint32_t depth, uint64_t start_ms, uint64_t end_ms)
{
    ProfileZone zone{ProfileName(name)};
    zone.track = GetTrack();
    zone.depth = depth;
    zone.start_ns = start_ms * ns_per_ms;
    zone.end_ns = end_ms * ns_per_ms;
    return zone;
}

ProfileSample MakeSample(uint64_t time_ns, double value)
{
    ProfileSample sample{ProfileName("queue depth")};
    sample.track = GetTrack();
    sample.time_ns = time_ns;
    sample.value = value;
    return sample;
}

ProfileReport SummarizeTwoFrames()
{
    const ProfileMark mark{ProfileName("checkpoint"), GetTrack()};
    ProfileFrame first = MakeFrame(0, 10);
    first.zones = {
        MakeZone("inner", 1, 1, 2), MakeZone("inner", 1, 2, 3), MakeZone("outer", 0, 0, 4)
    };
    first.samples = {MakeSample(9, 1), MakeSample(5, 3)};
    first.marks = {mark, mark};

    ProfileFrame second = MakeFrame(10, 20);
    second.zones = {MakeZone("outer", 0, 10, 12)};
    second.samples = {MakeSample(15, 2), MakeSample(11, 5)};
    second.marks = {mark};
    return ProfileReport::Summarize({first, second});
}

}  // namespace

TEST(PROFILER_report, averages_nested_zones_per_frame)
{
    const ProfileReport report = SummarizeTwoFrames();
    EXPECT_EQ(report.frames, 2u);
    EXPECT_DOUBLE_EQ(report.frame_ms, 10);

    ASSERT_THAT(report.tracks, SizeIs(1));
    const ReportTrack& track = report.tracks[0];
    EXPECT_EQ(track.name, "report queue");
    EXPECT_TRUE(track.is_gpu);
    EXPECT_DOUBLE_EQ(track.ms, 3);

    ASSERT_THAT(track.zones, SizeIs(1));
    const ReportZone& outer = track.zones[0];
    EXPECT_EQ(outer.name, "outer");
    EXPECT_DOUBLE_EQ(outer.ms, 3);
    EXPECT_DOUBLE_EQ(outer.calls, 1);
    EXPECT_DOUBLE_EQ(outer.percent, 30);
    EXPECT_DOUBLE_EQ(outer.min_ms, 2);
    EXPECT_DOUBLE_EQ(outer.max_ms, 4);

    ASSERT_THAT(outer.children, SizeIs(1));
    EXPECT_EQ(outer.children[0].name, "inner");
    EXPECT_DOUBLE_EQ(outer.children[0].ms, 1);
}

TEST(PROFILER_report, zones_without_their_parent_are_siblings)
{
    ProfileFrame frame = MakeFrame(0, 10);
    frame.zones = {
        MakeZone("startup", 0, 0, 1), MakeZone("collide", 1, 2, 3), MakeZone("solve", 1, 4, 6)
    };
    const ProfileReport report = ProfileReport::Summarize({frame});

    ASSERT_THAT(report.tracks, SizeIs(1));
    EXPECT_THAT(report.tracks[0].zones, SizeIs(3));
    EXPECT_DOUBLE_EQ(report.tracks[0].ms, 4);
}

TEST(PROFILER_report, summarizes_counters_by_time)
{
    const ProfileReport report = SummarizeTwoFrames();
    EXPECT_EQ(report.marks, 3u);

    ASSERT_THAT(report.counters, SizeIs(1));
    const ReportCounter& counter = report.counters[0];
    EXPECT_EQ(counter.name, "queue depth");
    EXPECT_EQ(counter.samples, 4u);
    EXPECT_DOUBLE_EQ(counter.mean, 2.75);
    EXPECT_DOUBLE_EQ(counter.min, 1);
    EXPECT_DOUBLE_EQ(counter.max, 5);
    EXPECT_DOUBLE_EQ(counter.last, 2);
}

TEST(PROFILER_report, no_frames_make_an_empty_report)
{
    const ProfileReport report = ProfileReport::Summarize({});

    EXPECT_EQ(report.frames, 0u);
    EXPECT_THAT(report.tracks, IsEmpty());
    EXPECT_THAT(report.counters, IsEmpty());
}

TEST(PROFILER_report, text_lists_tracks_counters_and_marks)
{
    EXPECT_THAT(
        SummarizeTwoFrames().FormatText(),
        AllOf(
            HasSubstr("10.000   (2 frames)\n"),
            HasSubstr("\nreport queue (GPU) "),
            HasSubstr("\n  outer "),
            HasSubstr(" 3.000         1.0       30.00%\n"),
            HasSubstr("\n    inner "),
            HasSubstr("\n  queue depth "),
            HasSubstr(" 2.75           1           5           2\n"),
            HasSubstr("\nMarks                                                              3\n")
        )
    );
}

TEST(PROFILER_report, text_filters_by_depth_and_time)
{
    const ProfileReport report = SummarizeTwoFrames();
    ReportFilter shallow;
    shallow.max_depth = 1;
    ReportFilter slow;
    slow.min_ms = 3.5;

    EXPECT_THAT(report.FormatText(shallow), AllOf(HasSubstr("outer"), Not(HasSubstr("inner"))));
    EXPECT_THAT(report.FormatText(slow), Not(HasSubstr("outer")));
}

TEST(PROFILER_report, text_orders_siblings)
{
    ProfileFrame frame = MakeFrame(0, 10);
    frame.zones = {MakeZone("fast", 0, 0, 1), MakeZone("slow", 0, 2, 5)};
    const ProfileReport report = ProfileReport::Summarize({frame});
    ReportFilter slowest;
    slowest.order = ReportOrder::Slowest;

    const std::string recorded = report.FormatText();
    const std::string sorted = report.FormatText(slowest);

    EXPECT_LT(recorded.find("fast"), recorded.find("slow")) << recorded;
    EXPECT_LT(sorted.find("slow"), sorted.find("fast")) << sorted;
}

TEST(PROFILER_report, json_holds_the_whole_report)
{
    ProfileFrame frame = MakeFrame(0, 10);
    frame.zones = {MakeZone("a \"b\"\n", 0, 0, 4)};
    frame.samples = {MakeSample(1, 0.5)};

    const nlohmann::json expected = {
        {"frames", 1},
        {"frame_ms", 10},
        {"marks", 0},
        {"tracks",
         {{{"name", "report queue"},
           {"gpu", true},
           {"ms", 4},
           {"zones",
            {{{"name", "a \"b\"\n"},
              {"ms", 4},
              {"calls", 1},
              {"percent", 40},
              {"min_ms", 4},
              {"max_ms", 4},
              {"children", nlohmann::json::array()}}}}}}},
        {"counters",
         {{{"name", "queue depth"},
           {"samples", 1},
           {"mean", 0.5},
           {"min", 0.5},
           {"max", 0.5},
           {"last", 0.5}}}}
    };
    EXPECT_EQ(nlohmann::json::parse(ProfileReport::Summarize({frame}).FormatJson()), expected);
}
