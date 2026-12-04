// SPDX-License-Identifier: BSD-3-Clause
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "chrono_compute/profiler/report.h"
#include "chrono_compute/profiler/track.h"

namespace chrono_compute::profiler {
namespace {

constexpr uint64_t kMs = 1'000'000;
constexpr uint32_t kUnknownTrack = 1u << 20;

std::vector<Frame> MakeTwoFrames(uint32_t track) {
    const ZoneId outer = ZoneId::Named("outer");
    const ZoneId inner = ZoneId::Named("inner");
    const ZoneId depth = ZoneId::Named("queue depth");
    const ZoneId checkpoint = ZoneId::Named("checkpoint");

    Frame first;
    first.startNs = 0;
    first.endNs = 10 * kMs;
    first.zones = {{outer, track, 0, 0, 4 * kMs},
                   {inner, track, 1, 1 * kMs, 1 * kMs + kMs / 2},
                   {inner, track, 1, 2 * kMs, 2 * kMs + kMs / 2}};
    first.samples = {{depth, track, 9, 1.0}, {depth, track, 5, 3.0}};
    first.markers = {{checkpoint, track, 6}, {checkpoint, track, 7}};

    Frame second;
    second.index = 1;
    second.startNs = 10 * kMs;
    second.endNs = 20 * kMs;
    second.zones = {{outer, track, 0, 10 * kMs, 12 * kMs}};
    second.samples = {{depth, track, 15, 2.0}, {depth, track, 11, 5.0}};
    second.markers = {{checkpoint, track, 16}};
    return {first, second};
}

TEST(SummarizeTest, AveragesNestedZonesPerFrame) {
    const uint32_t track = AddGpuTrack("report test queue");
    const Report report = Summarize(MakeTwoFrames(track));

    EXPECT_EQ(report.frames, 2u);
    EXPECT_DOUBLE_EQ(report.frameMs, 10);
    ASSERT_EQ(report.tracks.size(), 1u);
    const ReportTrack& summarized = report.tracks[0];
    EXPECT_EQ(summarized.name, "report test queue");
    EXPECT_TRUE(summarized.gpu);
    EXPECT_DOUBLE_EQ(summarized.ms, 3);

    ASSERT_EQ(summarized.zones.size(), 1u);
    const ReportNode& outer = summarized.zones[0];
    EXPECT_EQ(outer.name, "outer");
    EXPECT_DOUBLE_EQ(outer.ms, 3);
    EXPECT_DOUBLE_EQ(outer.calls, 1);
    EXPECT_DOUBLE_EQ(outer.percent, 30);
    EXPECT_DOUBLE_EQ(outer.minMs, 2);
    EXPECT_DOUBLE_EQ(outer.maxMs, 4);

    ASSERT_EQ(outer.children.size(), 1u);
    const ReportNode& inner = outer.children[0];
    EXPECT_EQ(inner.name, "inner");
    EXPECT_DOUBLE_EQ(inner.ms, 0.5);
    EXPECT_DOUBLE_EQ(inner.calls, 1);
    EXPECT_DOUBLE_EQ(inner.percent, 5);
}

TEST(SummarizeTest, SummarizesCountersByTimeAndCountsMarkers) {
    const Report report = Summarize(MakeTwoFrames(0));

    ASSERT_EQ(report.counters.size(), 1u);
    const ReportCounter& counter = report.counters[0];
    EXPECT_EQ(counter.name, "queue depth");
    EXPECT_EQ(counter.samples, 4u);
    EXPECT_DOUBLE_EQ(counter.mean, 2.75);
    EXPECT_DOUBLE_EQ(counter.min, 1);
    EXPECT_DOUBLE_EQ(counter.max, 5);
    EXPECT_DOUBLE_EQ(counter.last, 2);
    EXPECT_EQ(report.markers, 3u);
}

TEST(SummarizeTest, NamesTracksItDoesntKnow) {
    const Report report = Summarize(MakeTwoFrames(kUnknownTrack));

    ASSERT_EQ(report.tracks.size(), 1u);
    EXPECT_EQ(report.tracks[0].name, "Track 1048576");
    EXPECT_FALSE(report.tracks[0].gpu);
}

TEST(SummarizeTest, SummarizesNoFramesAsAnEmptyReport) {
    const Report report = Summarize({});

    EXPECT_EQ(report.frames, 0u);
    EXPECT_TRUE(report.tracks.empty());
    EXPECT_TRUE(report.counters.empty());
}

TEST(FormatReportTest, ListsTracksZonesCountersAndMarkers) {
    const uint32_t track = AddGpuTrack("report test text queue");
    const std::string text = FormatReport(Summarize(MakeTwoFrames(track)));

    EXPECT_NE(text.find("report test text queue (GPU)"), std::string::npos) << text;
    EXPECT_NE(text.find("    inner"), std::string::npos) << text;
    EXPECT_NE(text.find("queue depth"), std::string::npos) << text;
    EXPECT_NE(text.find("Markers"), std::string::npos) << text;
}

TEST(FormatReportTest, FiltersByDepthAndTime) {
    const Report report = Summarize(MakeTwoFrames(0));
    ReportFilter shallow;
    shallow.depth = 1;
    ReportFilter slowOnly;
    slowOnly.minMs = 3.5;

    const std::string shallowText = FormatReport(report, shallow);
    const std::string slowText = FormatReport(report, slowOnly);

    EXPECT_NE(shallowText.find("outer"), std::string::npos) << shallowText;
    EXPECT_EQ(shallowText.find("inner"), std::string::npos) << shallowText;
    EXPECT_EQ(slowText.find("outer"), std::string::npos) << slowText;
}

TEST(FormatReportTest, OrdersSiblingsAsRecordedOrSlowestFirst) {
    Frame frame;
    frame.endNs = 10 * kMs;
    frame.zones = {{ZoneId::Named("report test fast"), 0, 0, 0, 1 * kMs},
                   {ZoneId::Named("report test slow"), 0, 0, 2 * kMs, 5 * kMs}};
    const Report report = Summarize({frame});
    ReportFilter slowest;
    slowest.order = ZoneOrder::Slowest;

    const std::string recorded = FormatReport(report);
    const std::string sorted = FormatReport(report, slowest);

    EXPECT_LT(recorded.find("report test fast"), recorded.find("report test slow")) << recorded;
    EXPECT_LT(sorted.find("report test slow"), sorted.find("report test fast")) << sorted;
}

TEST(FormatReportJsonTest, WritesTheReportAsOneJsonLine) {
    std::vector<Frame> frames = MakeTwoFrames(kUnknownTrack);
    frames[1].zones[0].id = ZoneId::Named("quoted \"outer\"\n");

    const std::string text = FormatReportJson(Summarize(frames));
    const nlohmann::json json = nlohmann::json::parse(text);

    EXPECT_EQ(text.back(), '\n');
    EXPECT_EQ(json["frames"], 2);
    EXPECT_EQ(json["frameMs"], 10.0);
    EXPECT_EQ(json["markers"], 3);
    EXPECT_EQ(json["tracks"][0]["name"], "Track 1048576");
    EXPECT_EQ(json["tracks"][0]["zones"][0]["children"][0]["name"], "inner");
    EXPECT_EQ(json["tracks"][0]["zones"][1]["name"], "quoted \"outer\"\n");
    EXPECT_EQ(json["counters"][0]["mean"], 2.75);
}

} // namespace
} // namespace chrono_compute::profiler
