// SPDX-License-Identifier: BSD-3-Clause
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/profiler/track.h"
#include "unit/profiler/recording.h"

namespace chrono_compute::profiler {
namespace {

TEST(TrackTest, ListsGpuTracksByName) {
    const uint32_t track = AddGpuTrack("track test queue");
    const std::vector<Track> tracks = GetTracks();

    ASSERT_LT(track, tracks.size());
    EXPECT_EQ(tracks[track].name, "track test queue");
    EXPECT_TRUE(tracks[track].gpu);
}

TEST(TrackTest, ShiftsAddedZonesByTheirTrackOffset) {
    test::Recording recording("track test offset");
    const uint32_t track = AddGpuTrack("track test shifted queue");
    SetTrackOffset(track, -100);

    AddZone(GetCurrentFrame(recording.GetDomain()), {ZoneId::Named("kernel"), track, 0, 1000, 3000},
            recording.GetDomain());
    const Frame frame = recording.Finish();

    ASSERT_EQ(frame.zones.size(), 1u);
    EXPECT_EQ(frame.zones[0].startNs, 900u);
    EXPECT_EQ(frame.zones[0].endNs, 2900u);
}

TEST(TrackTest, DropsZonesForFramesThatArentKept) {
    test::Recording recording("track test dropped");
    const uint64_t future = GetCurrentFrame(recording.GetDomain()) + 1;

    AddZone(future, {ZoneId::Named("late kernel"), 0, 0, 1, 2}, recording.GetDomain());

    EXPECT_TRUE(recording.Finish().zones.empty());
}

TEST(TrackTest, AddsZonesToTheMainDomainByDefault) {
    BeginFrame(Domain::Main());
    const uint64_t frame = GetCurrentFrame(Domain::Main());

    AddZone(frame, {ZoneId::Named("track test main kernel"), 0, 0, 1, 2});
    BeginFrame(Domain::Main());

    const std::vector<Frame> frames = GetFrames(Domain::Main());
    ASSERT_FALSE(frames.empty());
    ASSERT_EQ(frames.back().zones.size(), 1u);
    EXPECT_EQ(frames.back().zones[0].id.Name(), "track test main kernel");
}

} // namespace
} // namespace chrono_compute::profiler
