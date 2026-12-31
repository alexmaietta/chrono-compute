// SPDX-License-Identifier: BSD-3-Clause

#define CHRONO_COMPUTE_PROFILE_DISABLED

#include <gtest/gtest.h>

#include "chrono_compute/runtime/profiler/ProfileZones.h"
#include "support/ProfileRecording.h"

using namespace chrono_compute;

TEST(PROFILER_disabled, macros_compile_to_nothing)
{
    const ProfileRecording recording;
    int call_count = 0;
    const auto count_call = [&call_count] { return ++call_count; };
    {
        CHRONO_COMPUTE_PROFILE_ZONE("zone");
        CHRONO_COMPUTE_PROFILE_COUNTER("counter", count_call());
        CHRONO_COMPUTE_PROFILE_MARK("mark");
        CHRONO_COMPUTE_PROFILE_FRAME();
    }
    EXPECT_EQ(call_count, 0);
    EXPECT_EQ(recording.GetDomain().GetCurrentFrame(), 0u);

    const ProfileFrame frame = recording.Finish();
    EXPECT_TRUE(frame.zones.empty());
    EXPECT_TRUE(frame.samples.empty());
    EXPECT_TRUE(frame.marks.empty());
}
