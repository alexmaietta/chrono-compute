// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Event.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

using DEVICE_event = DeviceTest;

TEST_F(DEVICE_event, is_complete_before_it_is_recorded)
{
    const Event event(GetDevice());

    EXPECT_TRUE(event.IsComplete());
    event.Synchronize();
}

TEST_F(DEVICE_event, completes_with_the_work_recorded_before_it)
{
    const Stream stream(GetDevice());
    Zeros<int32_t>({1 << 16}, stream);
    const Event event = stream.RecordEvent();

    event.Synchronize();

    EXPECT_TRUE(event.IsComplete());
}

TEST_F(DEVICE_event, times_the_work_between_two_events)
{
    const Stream stream(GetDevice());
    const Event start(GetDevice(), {true});
    const Event end(GetDevice(), {true});

    stream.RecordEvent(start);
    Zeros<int32_t>({1 << 20}, stream);
    stream.RecordEvent(end);

    EXPECT_GE(GetEventElapsedTime(start, end), 0.0);
}

TEST_F(DEVICE_event, refuses_to_time_events_without_timing)
{
    const Stream stream(GetDevice());
    const Event timed(GetDevice(), {true});
    const Event untimed = stream.RecordEvent();
    stream.RecordEvent(timed);

    EXPECT_THROW(GetEventElapsedTime(untimed, timed), ArgumentError);
    EXPECT_THROW(GetEventElapsedTime(timed, Event(GetDevice(), {true})), ArgumentError);
}
