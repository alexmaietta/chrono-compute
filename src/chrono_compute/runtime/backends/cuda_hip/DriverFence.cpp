// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cuda_hip/DriverFence.h"

#include <algorithm>
#include <utility>

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

DriverFence::DriverFence(std::shared_ptr<const DriverContext> context)
    : m_context(std::move(context))
{
}

uint64_t DriverFence::GetCompletedValue() const
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    uint64_t completed = m_retired_value;
    for (const Mark& mark : m_pending)
    {
        if (!mark.event->IsComplete())
            break;
        completed = mark.value;
    }
    return completed;
}

bool DriverFence::WaitFor(uint64_t value, std::chrono::nanoseconds timeout) const
{
    const std::shared_ptr<const DriverEvent> event = FindPendingEvent(value);
    return !event || event->WaitFor(timeout);
}

void DriverFence::Signal(uint64_t)
{
    throw UnsupportedError("Only streams signal the fences of {}", m_context->GetTarget().alias);
}

SharedHandle DriverFence::Share() const
{
    throw UnsupportedError(
        "{} cannot share its fences with other APIs", m_context->GetTarget().alias
    );
}

void DriverFence::Signal(void* stream, uint64_t value)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    RetireCompleted();

    std::shared_ptr<DriverEvent> event = TakeEvent();
    event->Record(stream);
    m_pending.push_back({value, std::move(event)});
}

void DriverFence::MakeWait(void* stream, uint64_t value) const
{
    if (const std::shared_ptr<const DriverEvent> event = FindPendingEvent(value))
        event->MakeWait(stream);
}

std::shared_ptr<const DriverEvent> DriverFence::FindPendingEvent(uint64_t value) const
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    if (value <= m_retired_value)
        return nullptr;

    const auto found = std::find_if(m_pending.begin(), m_pending.end(), [&](const Mark& mark) {
        return mark.value >= value;
    });
    if (found == m_pending.end())
        throw ArgumentError("No submitted work signals the fence value {}", value);
    return found->event;
}

std::shared_ptr<DriverEvent> DriverFence::TakeEvent()
{
    if (m_unused.empty())
        return std::make_shared<DriverEvent>(m_context, DriverEventKind::Order);

    std::shared_ptr<DriverEvent> event = std::move(m_unused.back());
    m_unused.pop_back();
    return event;
}

void DriverFence::RetireCompleted()
{
    while (!m_pending.empty() && m_pending.front().event->IsComplete())
    {
        Mark& mark = m_pending.front();
        m_retired_value = mark.value;
        const bool has_waiters = mark.event.use_count() > 1;
        if (!has_waiters)
            m_unused.push_back(std::move(mark.event));
        m_pending.pop_front();
    }
}

}  // namespace chrono_compute
