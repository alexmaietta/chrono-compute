// SPDX-License-Identifier: BSD-3-Clause
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/profiler/capi.h"
#include "chrono_compute/profiler/frame.h"
#include "chrono_compute/util/capi.h"
#include "unit/profiler/recording.h"

extern "C" int chrono_compute_c_check_profiler(void);

namespace chrono_compute::profiler {
namespace {

constexpr uint32_t kUnusedIndex = 1u << 30;
constexpr size_t kSmallBuffer = 8;

TEST(ProfilerCApiTest, RecordsZonesCountersAndMarksIntoFrames) {
    const Domain named = test::CreateDomain("capi test");
    const std::string name(named.Name());
    const chrono_compute_domain domain = chrono_compute_domain_named(name.c_str());
    const chrono_compute_zone zone = chrono_compute_zone_named("capi zone");
    chrono_compute_set_thread_domain(domain);
    chrono_compute_profiler_set_enabled(1);
    chrono_compute_begin_frame(domain);

    chrono_compute_zone_begin(zone);
    chrono_compute_counter(zone, 5.0);
    chrono_compute_mark(zone);
    chrono_compute_zone_end();
    chrono_compute_begin_frame(domain);

    EXPECT_EQ(chrono_compute_profiler_enabled(), 1);
    chrono_compute_profiler_set_enabled(0);
    chrono_compute_set_thread_domain(Domain::Main().Index());
    const Frame frame = GetFrames(named).back();
    ASSERT_EQ(frame.zones.size(), 1u);
    EXPECT_EQ(frame.zones[0].id.Name(), "capi zone");
    ASSERT_EQ(frame.samples.size(), 1u);
    EXPECT_EQ(frame.samples[0].value, 5.0);
    EXPECT_EQ(frame.markers.size(), 1u);
}

TEST(ProfilerCApiTest, IgnoresUnknownIdsAndUnmatchedEnds) {
    const Domain named = test::CreateDomain("capi test unknown");
    const std::string name(named.Name());
    const chrono_compute_domain domain = chrono_compute_domain_named(name.c_str());
    chrono_compute_set_thread_domain(domain);
    chrono_compute_profiler_set_enabled(1);
    chrono_compute_begin_frame(domain);

    chrono_compute_zone_end();
    chrono_compute_zone_begin(kUnusedIndex);
    chrono_compute_counter(kUnusedIndex, 1.0);
    chrono_compute_mark(kUnusedIndex);
    chrono_compute_set_thread_domain(kUnusedIndex);
    chrono_compute_begin_frame(kUnusedIndex);
    chrono_compute_begin_frame(domain);

    chrono_compute_profiler_set_enabled(0);
    chrono_compute_set_thread_domain(Domain::Main().Index());
    const Frame frame = GetFrames(named).back();
    EXPECT_TRUE(frame.zones.empty());
    EXPECT_TRUE(frame.samples.empty());
    EXPECT_TRUE(frame.markers.empty());
}

TEST(ProfilerCApiTest, CopiesReportsIntoBuffersOfAnySize) {
    for (const chrono_compute_report_format format :
         {CHRONO_COMPUTE_REPORT_TEXT, CHRONO_COMPUTE_REPORT_JSON, CHRONO_COMPUTE_REPORT_TRACE}) {
        const size_t needed = chrono_compute_profiler_report(format, nullptr, 0);
        ASSERT_GT(needed, 1u);

        std::string full(needed, '\0');
        char small[kSmallBuffer] = {};
        EXPECT_EQ(chrono_compute_profiler_report(format, full.data(), full.size()), needed);
        EXPECT_EQ(chrono_compute_profiler_report(format, small, kSmallBuffer), needed);
        EXPECT_EQ(full.back(), '\0');
        EXPECT_EQ(std::string(small), full.substr(0, kSmallBuffer - 1));
    }
}

TEST(ProfilerCApiTest, ReportsAnUnknownFormatAsAnError) {
    const auto unknown =
        chrono_compute_report_format(9); // NOLINT(clang-analyzer-optin.core.EnumCastOutOfRange)

    EXPECT_EQ(chrono_compute_profiler_report(unknown, nullptr, 0), 0u);
    EXPECT_STREQ(chrono_compute_last_error(), "unknown report format");
}

TEST(ProfilerCApiTest, CompilesAndRunsFromC) {
    EXPECT_EQ(chrono_compute_c_check_profiler(), 1);
}

} // namespace
} // namespace chrono_compute::profiler
