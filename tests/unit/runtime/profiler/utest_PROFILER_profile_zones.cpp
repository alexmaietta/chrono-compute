// SPDX-License-Identifier: BSD-3-Clause

#include <array>
#include <cstddef>
#include <cstdlib>
#include <memory>
#include <optional>
#include <thread>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "chrono_compute/runtime/profiler/ProfileZones.h"
#include "support/ProfileRecording.h"

using namespace chrono_compute;

using testing::IsEmpty;
using testing::SizeIs;

namespace {

void RecordUntilExit()
{
    std::atexit([] { CHRONO_COMPUTE_PROFILE_ZONE("after exit"); });
    const ProfileRecording recording;
    {
        CHRONO_COMPUTE_PROFILE_ZONE("before exit");
    }
    std::exit(EXIT_SUCCESS);
}

}  // namespace

TEST(PROFILER_zones, nest_within_their_frame)
{
    const ProfileRecording recording;
    {
        CHRONO_COMPUTE_PROFILE_ZONE("outer");
        CHRONO_COMPUTE_PROFILE_ZONE("inner");
    }
    const ProfileFrame frame = recording.Finish();

    ASSERT_THAT(frame.zones, SizeIs(2));
    const ProfileZone& inner = frame.zones[0];
    const ProfileZone& outer = frame.zones[1];
    EXPECT_EQ(inner.name.GetText(), "inner");
    EXPECT_EQ(outer.name.GetText(), "outer");
    EXPECT_EQ(inner.depth, 1u);
    EXPECT_EQ(outer.depth, 0u);
    EXPECT_LE(frame.start_ns, outer.start_ns);
    EXPECT_LE(outer.start_ns, inner.start_ns);
    EXPECT_LE(inner.end_ns, outer.end_ns);
    EXPECT_LE(outer.end_ns, frame.end_ns);
}

TEST(PROFILER_zones, record_nothing_while_off)
{
    const ProfileRecording recording;
    SetProfiling(false);
    {
        CHRONO_COMPUTE_PROFILE_ZONE("ignored");
        CHRONO_COMPUTE_PROFILE_COUNTER("ignored", 1);
        CHRONO_COMPUTE_PROFILE_MARK("ignored");
    }
    const ProfileFrame frame = recording.Finish();

    EXPECT_FALSE(IsProfiling());
    EXPECT_THAT(frame.zones, IsEmpty());
    EXPECT_THAT(frame.samples, IsEmpty());
    EXPECT_THAT(frame.marks, IsEmpty());
}

TEST(PROFILER_zones, keep_the_track_and_domain_they_opened_in)
{
    const ProfileRecording recording;
    std::optional<ScopedZone> zone;
    zone.emplace(ProfileName("moved"));
    std::thread([&zone] { zone.reset(); }).join();
    {
        CHRONO_COMPUTE_PROFILE_ZONE("next");
    }
    const ProfileFrame frame = recording.Finish();

    ASSERT_THAT(frame.zones, SizeIs(2));
    EXPECT_EQ(frame.zones[0].track, frame.zones[1].track);
    EXPECT_EQ(frame.zones[0].depth, 0u);
    EXPECT_EQ(frame.zones[1].depth, 0u);
}

TEST(PROFILER_zones, threads_lose_nothing_while_frames_and_sinks_change)
{
    constexpr int zone_count = 1000;
    constexpr int frame_count = 50;
    const ProfileRecording recording;
    const auto work = [&] {
        ProfileDomain::SetCurrent(recording.GetDomain());
        for (int i = 0; i < zone_count; ++i)
        {
            CHRONO_COMPUTE_PROFILE_ZONE("concurrent");
        }
    };

    std::array<std::thread, 4> threads;
    for (std::thread& thread : threads)
        thread = std::thread(work);
    for (int i = 0; i < frame_count; ++i)
    {
        const auto sink = std::make_shared<ProfileSink>();
        AddProfileSink(sink);
        recording.GetDomain().BeginFrame();
        RemoveProfileSink(sink);
    }
    for (std::thread& thread : threads)
        thread.join();
    recording.Finish();

    size_t recorded_count = 0;
    for (const ProfileFrame& frame : recording.GetDomain().GetFrames())
        recorded_count += frame.zones.size();
    EXPECT_EQ(recorded_count, threads.size() * zone_count);
}

TEST(PROFILER_zones, recording_during_exit_is_harmless)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(RecordUntilExit(), testing::ExitedWithCode(EXIT_SUCCESS), "");
}
