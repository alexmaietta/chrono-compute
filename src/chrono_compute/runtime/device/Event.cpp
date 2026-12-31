// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/device/Event.h"

#include <mutex>
#include <utility>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/DeviceState.h"

namespace chrono_compute {

namespace {

uint64_t ReadTime(const Event& event, const EventState& state)
{
    if (!state.timestamp || !state.GetMark())
        throw ArgumentError("Timing needs recorded events created with timing enabled");

    event.Synchronize();
    return state.timestamp->ReadNanoseconds();
}

}  // namespace

EventState::EventState(Device event_device)
    : device(std::move(event_device))
{
}

std::optional<EventMark> EventState::GetMark() const
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    return m_mark;
}

void EventState::SetMark(EventMark recorded)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    m_mark = std::move(recorded);
}

Event::Event(const Device& device, EventOptions options)
    : m_state(std::make_shared<EventState>(device))
{
    if (options.enable_timing)
        m_state->timestamp = device.GetBackend().CreateTimestamp();
}

const Device& Event::GetDevice() const
{
    return m_state->device;
}

bool Event::IsComplete() const
{
    const std::optional<EventMark> mark = m_state->GetMark();
    return !mark || mark->stream->HasReached(mark->value);
}

void Event::Synchronize() const
{
    const std::optional<EventMark> mark = m_state->GetMark();
    if (mark)
        mark->stream->WaitFor(mark->value);
}

double GetEventElapsedTime(const Event& start, const Event& end)
{
    RequireSameDevice(start.GetDevice(), end.GetDevice());

    const double start_time = static_cast<double>(ReadTime(start, *start.m_state));
    const double end_time = static_cast<double>(ReadTime(end, *end.m_state));

    constexpr double nanoseconds_per_millisecond = 1e6;
    return (end_time - start_time) / nanoseconds_per_millisecond;
}

}  // namespace chrono_compute
