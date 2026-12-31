// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <thread>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "chrono_compute/runtime/profiler/ProfileZones.h"
#include "support/ProfileRecording.h"

using namespace chrono_compute;

using testing::ElementsAre;
using testing::IsEmpty;
using testing::SizeIs;

namespace {

class PROFILER_frames : public testing::Test {
  protected:
    ~PROFILER_frames() override
    {
        SetProfileHistory(default_profile_history);
    }

    void BeginFrames(int count) const
    {
        for (int i = 0; i < count; ++i)
            domain.BeginFrame();
    }

    std::vector<uint64_t> GetIndices() const
    {
        std::vector<uint64_t> indices;
        for (const ProfileFrame& frame : domain.GetFrames())
            indices.push_back(frame.index);
        return indices;
    }

    const ProfileRecording recording;
    const ProfileDomain domain = CreateProfileDomain();
};

}  // namespace

TEST_F(PROFILER_frames, second_begin_completes_the_first_frame)
{
    EXPECT_FALSE(domain.GetCurrentFrame().has_value());
    domain.BeginFrame();
    EXPECT_THAT(domain.GetFrames(), IsEmpty());
    EXPECT_EQ(domain.GetCurrentFrame(), 0u);

    domain.BeginFrame();
    const std::vector<ProfileFrame> frames = domain.GetFrames();

    ASSERT_THAT(frames, SizeIs(1));
    EXPECT_EQ(frames[0].index, 0u);
    EXPECT_EQ(frames[0].domain, domain);
    EXPECT_LE(frames[0].start_ns, frames[0].end_ns);
    EXPECT_EQ(domain.GetCurrentFrame(), 1u);
}

TEST_F(PROFILER_frames, history_keeps_the_newest_and_at_least_one)
{
    SetProfileHistory(2);
    BeginFrames(5);
    EXPECT_THAT(GetIndices(), ElementsAre(2u, 3u));

    SetProfileHistory(0);
    EXPECT_THAT(GetIndices(), ElementsAre(3u));
}

TEST_F(PROFILER_frames, none_begin_while_recording_is_off)
{
    domain.BeginFrame();
    SetProfiling(false);
    BeginFrames(3);
    EXPECT_THAT(GetIndices(), ElementsAre(0u));
    EXPECT_FALSE(domain.GetCurrentFrame().has_value());

    SetProfiling(true);
    BeginFrames(2);
    EXPECT_THAT(GetIndices(), ElementsAre(0u, 1u));
}

TEST_F(PROFILER_frames, events_before_the_first_frame_are_dropped)
{
    ProfileDomain::SetCurrent(domain);
    CHRONO_COMPUTE_PROFILE_MARK("early");
    CHRONO_COMPUTE_PROFILE_FRAME();
    CHRONO_COMPUTE_PROFILE_MARK("kept");
    CHRONO_COMPUTE_PROFILE_FRAME();

    const std::vector<ProfileFrame> frames = domain.GetFrames();

    ASSERT_THAT(frames, SizeIs(1));
    ASSERT_THAT(frames[0].marks, SizeIs(1));
    EXPECT_EQ(frames[0].marks[0].name.GetText(), "kept");
}

TEST_F(PROFILER_frames, all_domains_are_ordered_by_start)
{
    const ProfileDomain other = CreateProfileDomain();
    domain.BeginFrame();
    other.BeginFrame();
    other.BeginFrame();
    domain.BeginFrame();

    std::vector<ProfileDomain> order;
    for (const ProfileFrame& frame : GetProfileFrames())
    {
        if (frame.domain == domain || frame.domain == other)
            order.push_back(frame.domain);
    }

    EXPECT_THAT(order, ElementsAre(domain, other));
}

TEST_F(PROFILER_frames, clear_drops_events_and_keeps_counting)
{
    CHRONO_COMPUTE_PROFILE_MARK("dropped");
    recording.GetDomain().BeginFrame();
    CHRONO_COMPUTE_PROFILE_MARK("dropped");

    ClearProfile();
    EXPECT_THAT(recording.GetDomain().GetFrames(), IsEmpty());

    const ProfileFrame frame = recording.Finish();
    EXPECT_EQ(frame.index, 1u);
    EXPECT_THAT(frame.marks, IsEmpty());
}

TEST_F(PROFILER_frames, added_zones_reach_their_frame)
{
    ProfileZone zone{ProfileName("late zone")};
    zone.track = AddGpuTrack("frames queue");
    SetProfileHistory(2);
    BeginFrames(4);
    for (const uint64_t frame : {0, 1, 3, 4})
        domain.AddZone(frame, zone);

    const std::vector<ProfileFrame> kept = domain.GetFrames();
    ASSERT_THAT(kept, SizeIs(2));
    ASSERT_THAT(kept[0].zones, SizeIs(1));
    EXPECT_EQ(kept[0].zones[0].name, zone.name);
    EXPECT_THAT(kept[1].zones, IsEmpty());

    BeginFrames(2);
    const std::vector<ProfileFrame> later = domain.GetFrames();
    EXPECT_THAT(later[0].zones, SizeIs(1));
    EXPECT_THAT(later[1].zones, IsEmpty());
}

TEST(PROFILER_domains, equal_name_shares_one_domain)
{
    const ProfileDomain domain("shared domain");

    EXPECT_EQ(domain.GetName(), "shared domain");
    EXPECT_EQ(ProfileDomain("shared domain"), domain);
    EXPECT_EQ(ProfileDomain("main"), ProfileDomain::Main());
}

TEST(PROFILER_domains, current_domain_belongs_to_the_thread)
{
    const ProfileDomain worker = CreateProfileDomain();
    std::thread([&worker] {
        EXPECT_EQ(ProfileDomain::Current(), ProfileDomain::Main());
        ProfileDomain::SetCurrent(worker);
        EXPECT_EQ(ProfileDomain::Current(), worker);
    }).join();

    EXPECT_EQ(ProfileDomain::Current(), ProfileDomain::Main());
}

TEST(PROFILER_events, counters_and_marks_keep_their_order)
{
    const ProfileRecording recording;
    CHRONO_COMPUTE_PROFILE_COUNTER("depth", 3);
    RecordCounter(ProfileName("depth"), 1.5);
    CHRONO_COMPUTE_PROFILE_MARK("checkpoint");
    const ProfileFrame frame = recording.Finish();

    ASSERT_THAT(frame.samples, SizeIs(2));
    EXPECT_EQ(frame.samples[0].name, frame.samples[1].name);
    EXPECT_EQ(frame.samples[0].value, 3);
    EXPECT_EQ(frame.samples[1].value, 1.5);
    EXPECT_LE(frame.samples[0].time_ns, frame.samples[1].time_ns);
    ASSERT_THAT(frame.marks, SizeIs(1));
    EXPECT_EQ(frame.marks[0].name.GetText(), "checkpoint");
}

TEST(PROFILER_events, threads_have_named_tracks)
{
    const ProfileRecording recording;
    const auto work = [&recording](const char* name) {
        ProfileDomain::SetCurrent(recording.GetDomain());
        SetThreadName(name);
        CHRONO_COMPUTE_PROFILE_MARK("threaded");
    };
    std::thread(work, "first worker").join();
    std::thread(work, "second worker").join();
    const ProfileFrame frame = recording.Finish();

    ASSERT_THAT(frame.marks, SizeIs(2));
    const std::vector<ProfileTrack> tracks = GetProfileTracks();
    EXPECT_EQ(tracks.at(frame.marks[0].track).name, "first worker");
    EXPECT_EQ(tracks.at(frame.marks[1].track).name, "second worker");
    EXPECT_FALSE(tracks.at(frame.marks[0].track).is_gpu);
}
