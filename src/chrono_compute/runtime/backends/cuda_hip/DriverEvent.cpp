// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cuda_hip/DriverEvent.h"

#include <thread>
#include <utility>

namespace chrono_compute {

DriverEvent::DriverEvent(std::shared_ptr<const DriverContext> context, DriverEventKind kind)
    : m_context(std::move(context))
{
    constexpr unsigned with_time = 0;
    constexpr unsigned without_time = 2;
    const unsigned flags = kind == DriverEventKind::Time ? with_time : without_time;
    m_context->Call(m_context->GetApi().create_event, &m_event, flags);
}

DriverEvent::~DriverEvent()
{
    m_context->CallOrWarn(m_context->GetApi().destroy_event, m_event);
}

void DriverEvent::Record(void* stream)
{
    m_context->Call(m_context->GetApi().record_event, m_event, stream);
}

bool DriverEvent::TryRecordContext()
{
    const auto& record_context = m_context->GetApi().record_context;
    return record_context && m_context->Try(*record_context, m_context->GetHandle(), m_event) == 0;
}

void DriverEvent::MakeWait(void* stream) const
{
    m_context->Call(m_context->GetApi().wait_event, stream, m_event, 0u);
}

void DriverEvent::Synchronize() const
{
    m_context->Call(m_context->GetApi().synchronize_event, m_event);
}

bool DriverEvent::WaitFor(std::chrono::nanoseconds timeout) const
{
    using Clock = std::chrono::steady_clock;
    constexpr std::chrono::milliseconds spin_time(1);
    constexpr std::chrono::microseconds sleep_time(50);

    const Clock::time_point start = Clock::now();
    while (!IsComplete())
    {
        const Clock::duration waited = Clock::now() - start;
        if (waited >= timeout)
            return false;
        if (waited >= spin_time)
            std::this_thread::sleep_for(sleep_time);
    }
    return true;
}

bool DriverEvent::IsComplete() const
{
    constexpr int not_ready = 600;
    const DriverApi& api = m_context->GetApi();
    const int code = m_context->Try(api.query_event, m_event);
    if (code == not_ready)
        return false;

    api.Check(code, api.query_event.name);
    return true;
}

double DriverEvent::MeasureNanosecondsSince(const DriverEvent& start) const
{
    constexpr double nanoseconds_per_millisecond = 1.0e6;
    float milliseconds = 0.0f;
    m_context->Call(m_context->GetApi().get_elapsed_time, &milliseconds, start.m_event, m_event);
    return milliseconds * nanoseconds_per_millisecond;
}

}  // namespace chrono_compute
