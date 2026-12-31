// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cuda_hip/DriverQueue.h"

#include <algorithm>
#include <utility>

#include "chrono_compute/runtime/backends/cuda_hip/DriverCommandList.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverFence.h"
#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

namespace {

QueueDesc ChooseSupportedDesc(const DriverContext& context, const QueueDesc& desc)
{
    if (desc.kind == QueueKind::Graphics)
        throw UnsupportedError("{} has no graphics queues", context.GetTarget().alias);

    int least = 0;
    int greatest = 0;
    context.Call(context.GetApi().get_priority_range, &least, &greatest);
    return {desc.kind, std::clamp(desc.priority, greatest, least), desc.access};
}

QueueDesc DescribeStream(const DriverContext& context, void* stream)
{
    int priority = 0;
    context.Call(context.GetApi().get_stream_priority, stream, &priority);
    return {QueueKind::Compute, priority, QueueAccess::Shared};
}

}  // namespace

DriverQueue::DriverQueue(std::shared_ptr<const DriverContext> context, const QueueDesc& desc)
    : m_context(std::move(context)),
      m_desc(ChooseSupportedDesc(*m_context, desc)),
      m_stream(m_context->CreateStream(m_desc.priority))
{
}

DriverQueue::DriverQueue(std::shared_ptr<const DriverContext> context, void* stream)
    : m_context(std::move(context)),
      m_desc(DescribeStream(*m_context, stream)),
      m_stream(m_context->ShareStream(stream))
{
}

QueueKind DriverQueue::GetKind() const
{
    return m_desc.kind;
}

int DriverQueue::GetPriority() const
{
    return m_desc.priority;
}

QueueAccess DriverQueue::GetAccess() const
{
    return m_desc.access;
}

void* DriverQueue::GetStream() const
{
    return m_stream.get();
}

void DriverQueue::Wait(const IFence& fence, uint64_t value)
{
    static_cast<const DriverFence&>(fence).MakeWait(m_stream.get(), value);
}

void DriverQueue::Submit(ICommandList& commands, IFence& fence, uint64_t signal_value)
{
    static_cast<DriverCommandList&>(commands).Submit(m_stream.get());
    static_cast<DriverFence&>(fence).Signal(m_stream.get(), signal_value);
}

}  // namespace chrono_compute
