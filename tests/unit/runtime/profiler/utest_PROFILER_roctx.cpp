// SPDX-License-Identifier: BSD-3-Clause

#include <gtest/gtest.h>

#include "chrono_compute/runtime/core/Library.h"
#include "chrono_compute/runtime/profiler/ProfileZones.h"
#include "chrono_compute/runtime/profiler/Roctx.h"

using namespace chrono_compute;

TEST(PROFILER_roctx, attaches_once_a_tool_has_loaded_the_library)
{
    EXPECT_FALSE(AttachRoctx());

    const Library tool(CHRONO_COMPUTE_TEST_ROCTX_TOOL);
    ASSERT_TRUE(AttachRoctx());
    ASSERT_TRUE(AttachRoctx());
    SetThreadName("worker");
    {
        CHRONO_COMPUTE_PROFILE_ZONE("step");
        CHRONO_COMPUTE_PROFILE_COUNTER("contacts", 12);
        CHRONO_COMPUTE_PROFILE_MARK("reset");
    }

    const auto read_log = tool.GetFunction<const char*()>("ReadRoctxLog");
    EXPECT_STREQ(
        read_log(), "thread worker\n"
                    "push step\n"
                    "mark contacts 12\n"
                    "mark reset\n"
                    "pop\n"
    );
}
