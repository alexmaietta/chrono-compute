// SPDX-License-Identifier: BSD-3-Clause
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/profiler/record.h"
#include "chrono_compute/profiler/sink.h"

namespace chrono_compute::profiler {
namespace {

class EventSink : public Sink {
  public:
    void Begin(ZoneId zone) override {
        Add("begin " + std::string(zone.Name()));
    }

    void End(ZoneId zone) override {
        Add("end " + std::string(zone.Name()));
    }

    void Counter(ZoneId zone, double value) override {
        Add("counter " + std::string(zone.Name()) + " " + std::to_string(int(value)));
    }

    void Mark(ZoneId zone) override {
        Add("mark " + std::string(zone.Name()));
    }

    void NameThread(std::string_view name) override {
        Add("thread " + std::string(name));
    }

    std::vector<std::string> Events() {
        const std::lock_guard<std::mutex> lock(m_mutex);
        return m_events;
    }

  private:
    void Add(std::string event) {
        const std::lock_guard<std::mutex> lock(m_mutex);
        m_events.push_back(std::move(event));
    }

    std::mutex m_mutex;
    std::vector<std::string> m_events;
};

TEST(SinkTest, ReceivesEveryEventEvenWhileRecordingIsOff) {
    SetEnabled(false);
    const auto sink = std::make_shared<EventSink>();
    AddSink(sink);
    AddSink(nullptr);
    {
        CHRONO_COMPUTE_ZONE("sunk");
        CHRONO_COMPUTE_COUNTER("sunk counter", 7);
        CHRONO_COMPUTE_MARK("sunk mark");
    }
    std::thread([] { SetThreadName("sink worker"); }).join();
    RemoveSink(sink);

    EXPECT_EQ(sink->Events(),
              (std::vector<std::string>{"begin sunk", "counter sunk counter 7", "mark sunk mark",
                                        "end sunk", "thread sink worker"}));
}

TEST(SinkTest, RemovalReleasesTheSinkEvenInsideAnOpenZone) {
    const auto sink = std::make_shared<EventSink>();
    AddSink(sink);
    {
        CHRONO_COMPUTE_ZONE("open during removal");
        RemoveSink(sink);
        EXPECT_EQ(sink.use_count(), 1);
    }

    EXPECT_EQ(sink->Events(), (std::vector<std::string>{"begin open during removal"}));
}

} // namespace
} // namespace chrono_compute::profiler
