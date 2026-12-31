// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/metal/MetalFence.h"

#include <chrono>
#include <utility>

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

namespace {

NS::SharedPtr<MTL::SharedEvent> CreateEvent(MTL::Device& device)
{
    const MetalPool pool;
    auto event = NS::TransferPtr(device.newSharedEvent());
    if (!event)
        throw DriverError("Creating a shared event failed");
    return event;
}

}  // namespace

MetalFence::MetalFence(std::shared_ptr<const MetalContext> context)
    : m_context(std::move(context)),
      m_event(CreateEvent(m_context->GetDevice()))
{
}

uint64_t MetalFence::GetCompletedValue() const
{
    return m_event->signaledValue();
}

bool MetalFence::WaitFor(uint64_t value, std::chrono::nanoseconds timeout) const
{
    using Milliseconds = std::chrono::duration<uint64_t, std::milli>;
    RequireSubmitted(value);

    const MetalPool pool;
    const bool is_reached =
        m_event->waitUntilSignaledValue(value, std::chrono::ceil<Milliseconds>(timeout).count());
    m_context->RequireNoFailure();
    return is_reached;
}

void MetalFence::Signal(uint64_t value)
{
    m_event->setSignaledValue(value);
    m_last_submitted = value;
}

SharedHandle MetalFence::Share() const
{
    throw UnsupportedError("{} cannot share its fences with other APIs", m_context->GetAlias());
}

void MetalFence::Signal(MTL4::CommandQueue& queue, uint64_t value)
{
    queue.signalEvent(m_event.get(), value);
    m_last_submitted = value;
}

void MetalFence::MakeWait(MTL4::CommandQueue& queue, uint64_t value) const
{
    RequireSubmitted(value);
    queue.wait(m_event.get(), value);
}

const NS::SharedPtr<MTL::SharedEvent>& MetalFence::GetEvent() const
{
    return m_event;
}

void MetalFence::RequireSubmitted(uint64_t value) const
{
    if (value > m_last_submitted)
        throw ArgumentError("No submitted work signals the fence value {}", value);
}

}  // namespace chrono_compute
