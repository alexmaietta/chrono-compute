// SPDX-License-Identifier: BSD-3-Clause
#include <string>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "chrono_compute/profiler/trace.h"
#include "chrono_compute/profiler/track.h"

namespace chrono_compute::profiler {
namespace {

constexpr uint32_t kUnknownTrack = 1u << 20;

nlohmann::json FindEvent(const nlohmann::json& trace, const std::string& phase,
                         const std::string& name) {
    for (const nlohmann::json& event : trace["traceEvents"]) {
        if (event["ph"] == phase && event["name"] == name) {
            return event;
        }
    }
    return nullptr;
}

nlohmann::json FindThreadName(const nlohmann::json& trace, const std::string& name) {
    for (const nlohmann::json& event : trace["traceEvents"]) {
        if (event["name"] == "thread_name" && event["args"]["name"] == name) {
            return event;
        }
    }
    return nullptr;
}

TEST(FormatTraceTest, WritesChromeTraceEventsInMicrosecondsFromTheFirstFrame) {
    const uint32_t gpu = AddGpuTrack("trace test queue");
    const Domain domain = Domain::Named("trace test domain");
    Frame frame;
    frame.domain = domain.Index();
    frame.startNs = 1000;
    frame.endNs = 9000;
    frame.zones = {{ZoneId::Named("trace \"kernel\"\n"), gpu, 0, 2000, 3000}};
    frame.samples = {{ZoneId::Named("trace counter"), kUnknownTrack, 4000, 7}};
    frame.markers = {{ZoneId::Named("trace mark"), kUnknownTrack, 5000}};

    const std::string text = FormatTrace({frame});
    const nlohmann::json trace = nlohmann::json::parse(text);

    EXPECT_EQ(text.back(), '\n');
    EXPECT_EQ(trace["displayTimeUnit"], "ms");

    const nlohmann::json framed = FindEvent(trace, "X", "Frame 0");
    EXPECT_EQ(framed["ts"], 0.0);
    EXPECT_EQ(framed["dur"], 8.0);

    const nlohmann::json kernel = FindEvent(trace, "X", "trace \"kernel\"\n");
    EXPECT_EQ(kernel["pid"], 2);
    EXPECT_EQ(kernel["tid"], gpu);
    EXPECT_EQ(kernel["ts"], 1.0);
    EXPECT_EQ(kernel["dur"], 1.0);

    EXPECT_EQ(FindEvent(trace, "C", "trace counter")["args"]["value"], 7.0);
    EXPECT_EQ(FindEvent(trace, "i", "trace mark")["ts"], 4.0);

    EXPECT_EQ(FindThreadName(trace, "trace test queue")["pid"], 2);
    EXPECT_EQ(FindThreadName(trace, "Track 1048576")["pid"], 1);
    EXPECT_EQ(FindThreadName(trace, "Frames (trace test domain)")["tid"], framed["tid"]);
}

} // namespace
} // namespace chrono_compute::profiler
