// SPDX-License-Identifier: BSD-3-Clause
#include <cstdlib>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/profiler/frame.h"
#include "chrono_compute/profiler/record.h"
#include "chrono_compute/profiler/track.h"
#include "unit/profiler/recording.h"

namespace chrono_compute::profiler {
namespace {

constexpr int kZonesAfterExit = 4096;

TEST(ScopedZoneTest, NestsZonesWithinTheirFrame) {
    test::Recording recording("record test nesting");
    {
        CHRONO_COMPUTE_ZONE("outer");
        CHRONO_COMPUTE_ZONE("inner");
    }
    const Frame frame = recording.Finish();

    ASSERT_EQ(frame.zones.size(), 2u);
    const Zone& inner = frame.zones[0];
    const Zone& outer = frame.zones[1];
    EXPECT_EQ(inner.id.Name(), "inner");
    EXPECT_EQ(outer.id.Name(), "outer");
    EXPECT_EQ(outer.depth, 0u);
    EXPECT_EQ(inner.depth, 1u);
    EXPECT_LE(frame.startNs, outer.startNs);
    EXPECT_LE(outer.startNs, inner.startNs);
    EXPECT_LE(inner.endNs, outer.endNs);
    EXPECT_LE(outer.endNs, frame.endNs);
    EXPECT_EQ(frame.domain, recording.GetDomain().Index());
}

TEST(ScopedZoneTest, RecordsNothingWhileDisabled) {
    test::Recording recording("record test disabled");
    SetEnabled(false);
    {
        CHRONO_COMPUTE_ZONE("ignored zone");
        CHRONO_COMPUTE_COUNTER("ignored counter", 1);
        CHRONO_COMPUTE_MARK("ignored mark");
    }
    const Frame frame = recording.Finish();

    EXPECT_FALSE(IsEnabled());
    EXPECT_TRUE(frame.zones.empty());
    EXPECT_TRUE(frame.samples.empty());
    EXPECT_TRUE(frame.markers.empty());
}

TEST(ScopedZoneTest, GivesEachThreadItsOwnNamedTrack) {
    test::Recording recording("record test threads");
    const Domain domain = recording.GetDomain();
    const auto work = [domain](const char* name) {
        SetThreadDomain(domain);
        SetThreadName(name);
        CHRONO_COMPUTE_ZONE("threaded");
    };

    std::thread(work, "record test first").join();
    std::thread(work, "record test second").join();
    const Frame frame = recording.Finish();

    ASSERT_EQ(frame.zones.size(), 2u);
    ASSERT_NE(frame.zones[0].track, frame.zones[1].track);
    const std::vector<Track> tracks = GetTracks();
    EXPECT_EQ(tracks.at(frame.zones[0].track).name, "record test first");
    EXPECT_EQ(tracks.at(frame.zones[1].track).name, "record test second");
    EXPECT_FALSE(tracks.at(frame.zones[0].track).gpu);
}

TEST(RecordCounterTest, RecordsSamplesAndMarksInOrder) {
    test::Recording recording("record test samples");
    CHRONO_COMPUTE_COUNTER("depth", 3);
    RecordCounter(ZoneId::Named("depth"), 1.5);
    RecordCounter("depth", 5);
    CHRONO_COMPUTE_MARK("checkpoint");
    Mark(ZoneId::Named("checkpoint"));
    Mark("checkpoint");
    const Frame frame = recording.Finish();

    ASSERT_EQ(frame.samples.size(), 3u);
    EXPECT_EQ(frame.samples[0].value, 3);
    EXPECT_EQ(frame.samples[1].value, 1.5);
    EXPECT_EQ(frame.samples[2].value, 5);
    EXPECT_EQ(frame.samples[2].id.Name(), "depth");
    EXPECT_LE(frame.samples[0].timeNs, frame.samples[2].timeNs);
    ASSERT_EQ(frame.markers.size(), 3u);
    EXPECT_EQ(frame.markers[0].id.Name(), "checkpoint");
}

TEST(RecordTest, TimeMovesForward) {
    const uint64_t before = GetTime();

    EXPECT_LE(before, GetTime());
}

TEST(RecordDeathTest, RecordingDuringExitIsHarmless) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(
        {
            std::atexit([] {
                for (int zone = 0; zone < kZonesAfterExit; ++zone) {
                    CHRONO_COMPUTE_ZONE("after exit");
                }
            });
            SetEnabled(true);
            {
                CHRONO_COMPUTE_ZONE("before exit");
            }
            std::exit(0);
        },
        testing::ExitedWithCode(0), "");
}

} // namespace
} // namespace chrono_compute::profiler
