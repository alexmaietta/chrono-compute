// SPDX-License-Identifier: BSD-3-Clause

#include <cstdlib>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "chrono_compute/runtime/core/Library.h"
#include "chrono_compute/runtime/profiler/Nvtx.h"
#include "chrono_compute/runtime/profiler/ProfileZones.h"
#include "support/LogRecording.h"

using namespace chrono_compute;

using testing::ElementsAre;
using testing::HasSubstr;

namespace {

constexpr const char* tool_variable = "NVTX_INJECTION64_PATH";

void SetToolPath(const char* path)
{
#if defined(_WIN32)
    _putenv_s(tool_variable, path);
#else
    setenv(tool_variable, path, 1);
#endif
}

}  // namespace

TEST(PROFILER_nvtx, attaches_only_a_working_tool)
{
    const LogRecording log;
    for (const char* path : {"", "chrono_compute_missing_tool", CHRONO_COMPUTE_TEST_LIBRARY})
    {
        SetToolPath(path);
        EXPECT_FALSE(AttachNvtx()) << path;
    }
    EXPECT_THAT(
        log.GetMessages(),
        ElementsAre(HasSubstr("chrono_compute_missing_tool"), HasSubstr("InitializeInjectionNvtx2"))
    );

    SetToolPath(CHRONO_COMPUTE_TEST_NVTX_TOOL);
    ASSERT_TRUE(AttachNvtx());
    ASSERT_TRUE(AttachNvtx());
    SetThreadName("worker");
    {
        CHRONO_COMPUTE_PROFILE_ZONE("step");
        CHRONO_COMPUTE_PROFILE_COUNTER("contacts", 12);
        CHRONO_COMPUTE_PROFILE_MARK("reset");
    }

    const Library tool(CHRONO_COMPUTE_TEST_NVTX_TOOL);
    const auto read_log = tool.GetFunction<const char*()>("ReadNvtxLog");
    EXPECT_STREQ(
        read_log(), "domain chrono_compute\n"
                    "thread worker\n"
                    "push step\n"
                    "mark contacts 12\n"
                    "mark reset\n"
                    "pop\n"
    );
}
