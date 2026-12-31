// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cuda_hip/DriverTimestamp.h"

#include <cmath>
#include <utility>

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

DriverClock::DriverClock(std::shared_ptr<const DriverContext> context)
    : m_context(std::move(context)),
      m_stream(m_context->CreateStream(0)),
      m_fence(m_context)
{
}

std::shared_ptr<const DriverEpoch> DriverClock::GetEpoch()
{
    constexpr std::chrono::seconds longest_precise_span(1);
    const auto now = std::chrono::steady_clock::now();

    const std::lock_guard<std::mutex> lock(m_mutex);
    const bool is_precise = m_epoch && now - m_epoch->created < longest_precise_span;
    if (is_precise)
        return m_epoch;

    auto event = std::make_unique<DriverEvent>(m_context, DriverEventKind::Time);
    event->Record(m_stream.get());
    m_fence.Signal(m_stream.get(), ++m_epoch_count);
    m_fence.Wait(m_epoch_count);

    const double nanoseconds =
        m_epoch ? m_epoch->nanoseconds + event->MeasureNanosecondsSince(*m_epoch->event) : 0.0;
    m_epoch = std::make_shared<const DriverEpoch>(DriverEpoch{std::move(event), nanoseconds, now});
    return m_epoch;
}

DriverTimestamp::DriverTimestamp(
    const std::shared_ptr<const DriverContext>& context,
    std::shared_ptr<DriverClock> clock
)
    : m_clock(std::move(clock)),
      m_event(context, DriverEventKind::Time)
{
}

uint64_t DriverTimestamp::ReadNanoseconds() const
{
    if (!m_epoch)
        throw ArgumentError("Reading a timestamp needs submitted work that writes it");

    m_event.Synchronize();
    const double elapsed = m_event.MeasureNanosecondsSince(*m_epoch->event);
    return static_cast<uint64_t>(std::llround(m_epoch->nanoseconds + elapsed));
}

void DriverTimestamp::Record(void* stream)
{
    m_epoch = m_clock->GetEpoch();
    m_event.Record(stream);
}

}  // namespace chrono_compute
