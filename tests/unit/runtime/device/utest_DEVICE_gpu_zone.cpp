// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/device/GpuZone.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "support/DeviceTest.h"
#include "support/ProfileRecording.h"

using namespace chrono_compute;

using testing::ElementsAre;
using testing::IsEmpty;
using testing::SizeIs;

namespace {

class DEVICE_gpu_zone : public DeviceTest {
  protected:
    ~DEVICE_gpu_zone() override
    {
        SetKernelZones(false);
    }

    void WriteOutput()
    {
        output.Fill(1.0f, stream);
    }

    ProfileFrame Finish() const
    {
        stream.Synchronize();
        return recording.Finish();
    }

    static constexpr int32_t size = 64;
    const Stream stream{GetDevice()};
    Array<float> output = Zeros<float>({size}, stream);
    const ProfileRecording recording;
};

std::vector<ProfileZone> SelectZones(const ProfileFrame& frame, bool is_gpu)
{
    const std::vector<ProfileTrack> tracks = GetProfileTracks();
    std::vector<ProfileZone> zones;
    for (const ProfileZone& zone : frame.zones)
    {
        if (tracks.at(zone.track).is_gpu == is_gpu)
            zones.push_back(zone);
    }
    return zones;
}

std::vector<ProfileZone> GetGpuZones(const ProfileFrame& frame)
{
    return SelectZones(frame, true);
}

std::vector<std::string> GetNames(const std::vector<ProfileZone>& zones)
{
    std::vector<std::string> names;
    for (const ProfileZone& zone : zones)
        names.push_back(zone.name.GetText());
    return names;
}

}  // namespace

TEST_F(DEVICE_gpu_zone, nests_and_aligns_with_the_cpu)
{
    {
        CHRONO_COMPUTE_PROFILE_GPU_ZONE("outer", stream);
        CHRONO_COMPUTE_PROFILE_GPU_ZONE("inner", stream);
        WriteOutput();
    }
    const ProfileFrame frame = Finish();

    EXPECT_THAT(GetNames(SelectZones(frame, false)), ElementsAre("inner", "outer"));
    const std::vector<ProfileZone> zones = GetGpuZones(frame);
    ASSERT_THAT(GetNames(zones), ElementsAre("inner", "outer"));
    const ProfileZone& inner = zones[0];
    const ProfileZone& outer = zones[1];
    EXPECT_EQ(inner.track, outer.track);
    EXPECT_EQ(inner.depth, 1u);
    EXPECT_EQ(outer.depth, 0u);
    EXPECT_LE(outer.start_ns, inner.start_ns);
    EXPECT_LE(inner.start_ns, inner.end_ns);
    EXPECT_LE(inner.end_ns, outer.end_ns);

    constexpr uint64_t tolerance_ns = 1'000'000'000;
    EXPECT_GE(outer.start_ns + tolerance_ns, frame.start_ns);
    EXPECT_LE(outer.end_ns, frame.end_ns + tolerance_ns);
}

TEST_F(DEVICE_gpu_zone, gives_each_stream_its_own_track)
{
    const Stream other(GetDevice());
    for (const Stream& used : {stream, other, stream})
    {
        CHRONO_COMPUTE_PROFILE_GPU_ZONE("work", used);
    }
    other.Synchronize();

    const std::vector<ProfileZone> zones = GetGpuZones(Finish());
    ASSERT_THAT(zones, SizeIs(3));
    const std::set<uint32_t> tracks = {zones[0].track, zones[1].track, zones[2].track};
    EXPECT_THAT(tracks, SizeIs(2));
    EXPECT_EQ(GetProfileTracks().at(zones[0].track).name.rfind(GetDevice().GetAlias(), 0), 0u);
}

TEST_F(DEVICE_gpu_zone, reaches_the_frame_it_belongs_to_after_that_frame_ends)
{
    {
        CHRONO_COMPUTE_PROFILE_GPU_ZONE("warm up", stream);
    }
    Finish();

    {
        CHRONO_COMPUTE_PROFILE_GPU_ZONE("late", stream);
    }
    recording.GetDomain().BeginFrame();
    EXPECT_THAT(GetGpuZones(recording.GetDomain().GetFrames().back()), IsEmpty());

    stream.Synchronize();
    const std::vector<ProfileFrame> frames = recording.GetDomain().GetFrames();
    ASSERT_THAT(frames, SizeIs(2));
    EXPECT_THAT(GetNames(GetGpuZones(frames[0])), ElementsAre("warm up"));
    EXPECT_THAT(GetNames(GetGpuZones(frames[1])), ElementsAre("late"));
}

TEST_F(DEVICE_gpu_zone, opens_one_per_kernel_only_on_request)
{
    WriteOutput();
    SetKernelZones(true);
    {
        CHRONO_COMPUTE_PROFILE_GPU_ZONE("step", stream);
        WriteOutput();
    }

    const std::vector<ProfileZone> zones = GetGpuZones(Finish());
    ASSERT_THAT(GetNames(zones), ElementsAre("FillComponents", "step"));
    EXPECT_EQ(zones[0].depth, 1u);
}

TEST_F(DEVICE_gpu_zone, stays_on_the_cpu_while_captured)
{
    SetKernelZones(true);
    ScopedCapture capture(stream);
    {
        CHRONO_COMPUTE_PROFILE_GPU_ZONE("captured", stream);
        WriteOutput();
    }
    const Graph graph = capture.End();

    for (int i = 0; i < 2; ++i)
    {
        CHRONO_COMPUTE_PROFILE_GPU_ZONE("replay", stream);
        CaptureLaunch(graph, stream);
    }
    const ProfileFrame frame = Finish();

    EXPECT_THAT(GetNames(GetGpuZones(frame)), ElementsAre("replay", "replay"));
    EXPECT_THAT(
        GetNames(SelectZones(frame, false)),
        ElementsAre("FillComponents", "captured", "replay", "replay")
    );
    EXPECT_EQ(output.List(stream), std::vector<float>(size, 1.0f));
}

TEST_F(DEVICE_gpu_zone, drops_its_gpu_time_when_a_capture_begins_inside_it)
{
    std::optional<ScopedGpuZone> zone;
    zone.emplace(ProfileName("straddling"), stream);

    ScopedCapture capture(stream);
    zone.reset();
    capture.End();
    {
        CHRONO_COMPUTE_PROFILE_GPU_ZONE("after", stream);
    }

    const std::vector<ProfileZone> zones = GetGpuZones(Finish());
    ASSERT_THAT(GetNames(zones), ElementsAre("after"));
    EXPECT_EQ(zones[0].depth, 0u);
}

TEST_F(DEVICE_gpu_zone, survives_its_device)
{
    std::optional<Device> other;
    for (const Device& candidate : GetDevices())
    {
        if (candidate != GetDevice())
            other = candidate;
    }
    if (!other)
        GTEST_SKIP() << "Needs a second device";

    {
        const Stream other_stream(*other);
        other.reset();
        CHRONO_COMPUTE_PROFILE_GPU_ZONE("before", other_stream);
    }
    {
        CHRONO_COMPUTE_PROFILE_GPU_ZONE("after", stream);
    }

    EXPECT_THAT(GetNames(GetGpuZones(Finish())), ElementsAre("before", "after"));
}

TEST_F(DEVICE_gpu_zone, keeps_its_stream_complete_while_open_without_profiling)
{
    SetProfiling(false);
    CHRONO_COMPUTE_PROFILE_GPU_ZONE("idle", stream);
    WriteOutput();

    stream.Synchronize();

    EXPECT_TRUE(stream.IsComplete());
}

TEST_F(DEVICE_gpu_zone, stays_balanced_across_submits_and_captures)
{
    std::optional<ScopedGpuZone> outer;
    outer.emplace(ProfileName("outer"), stream);
    stream.Synchronize();

    std::optional<ScopedGpuZone> straddling;
    ScopedCapture capture(stream);
    {
        CHRONO_COMPUTE_PROFILE_GPU_ZONE("captured", stream);
        WriteOutput();
    }
    straddling.emplace(ProfileName("straddling"), stream);
    const Graph graph = capture.End();
    straddling.reset();
    outer.reset();

    CaptureLaunch(graph, stream);
    CaptureLaunch(graph, stream);

    EXPECT_EQ(output.List(stream), std::vector<float>(size, 1.0f));
}
