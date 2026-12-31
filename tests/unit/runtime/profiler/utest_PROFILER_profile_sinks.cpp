// SPDX-License-Identifier: BSD-3-Clause

#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/profiler/ProfileZones.h"
#include "support/LogRecording.h"

using namespace chrono_compute;

using testing::ElementsAre;
using testing::HasSubstr;

namespace {

class EventSink : public ProfileSink {
  public:
    void BeginZone(const ProfileName& name) override
    {
        events.push_back("begin " + name.GetText());
    }

    void EndZone(const ProfileName& name) override
    {
        events.push_back("end " + name.GetText());
    }

    void RecordCounter(const ProfileName& name, double value) override
    {
        events.push_back("counter " + name.GetText() + " " + testing::PrintToString(value));
    }

    void RecordMark(const ProfileName& name) override
    {
        events.push_back("mark " + name.GetText());
    }

    void NameThread(const std::string& name) override
    {
        events.push_back("thread " + name);
    }

    std::vector<std::string> events;
};

class ThrowingSink : public ProfileSink {
  public:
    void EndZone(const ProfileName&) override
    {
        throw std::runtime_error("the tool is gone");
    }
};

class ReentrantSink : public ProfileSink {
  public:
    void BeginZone(const ProfileName&) override
    {
        zone_count++;
        CHRONO_COMPUTE_PROFILE_ZONE("inside a sink");
    }

    int zone_count = 0;
};

}  // namespace

TEST(PROFILER_sinks, receive_events_while_recording_is_off)
{
    const auto sink = std::make_shared<EventSink>();
    AddProfileSink(sink);
    {
        CHRONO_COMPUTE_PROFILE_ZONE("zone");
        CHRONO_COMPUTE_PROFILE_COUNTER("count", 7);
        CHRONO_COMPUTE_PROFILE_MARK("mark");
    }
    std::thread([] { SetThreadName("worker"); }).join();
    RemoveProfileSink(sink);

    EXPECT_FALSE(IsProfiling());
    EXPECT_THAT(
        sink->events,
        ElementsAre("begin zone", "counter count 7", "mark mark", "end zone", "thread worker")
    );
}

TEST(PROFILER_sinks, removal_still_ends_open_zones)
{
    const auto sink = std::make_shared<EventSink>();
    AddProfileSink(sink);
    {
        CHRONO_COMPUTE_PROFILE_ZONE("open");
        RemoveProfileSink(sink);
        CHRONO_COMPUTE_PROFILE_ZONE("unseen");
    }

    EXPECT_THAT(sink->events, ElementsAre("begin open", "end open"));
    EXPECT_EQ(sink.use_count(), 1);
}

TEST(PROFILER_sinks, a_throwing_sink_is_removed_and_logged)
{
    const LogRecording log;
    const auto throwing = std::make_shared<ThrowingSink>();
    const auto healthy = std::make_shared<EventSink>();
    AddProfileSink(throwing);
    AddProfileSink(healthy);
    for (int i = 0; i < 2; ++i)
    {
        CHRONO_COMPUTE_PROFILE_ZONE("zone");
    }
    RemoveProfileSink(healthy);

    EXPECT_THAT(log.GetMessages(), ElementsAre(HasSubstr("removed, the tool is gone")));
    EXPECT_EQ(throwing.use_count(), 1);
    EXPECT_THAT(healthy->events, ElementsAre("begin zone", "end zone", "begin zone", "end zone"));
}

TEST(PROFILER_sinks, a_sink_can_call_the_profiler)
{
    const auto sink = std::make_shared<ReentrantSink>();
    AddProfileSink(sink);
    {
        CHRONO_COMPUTE_PROFILE_ZONE("outside");
    }
    RemoveProfileSink(sink);

    EXPECT_EQ(sink->zone_count, 1);
}

TEST(PROFILER_sinks, empty_sink_throws)
{
    EXPECT_THROW(AddProfileSink(nullptr), ArgumentError);
}
