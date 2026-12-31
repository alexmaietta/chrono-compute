// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cpu/CpuQueue.h"

#include <utility>

#include "chrono_compute/runtime/backends/cpu/CpuCommandList.h"
#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

CpuQueue::CpuQueue(std::shared_ptr<CpuPool> pool, const QueueDesc& desc)
    : m_pool(std::move(pool)),
      m_desc(desc)
{
    if (desc.kind == QueueKind::Graphics)
        throw UnsupportedError("The CPU has no graphics queues");
}

QueueKind CpuQueue::GetKind() const
{
    return m_desc.kind;
}

int CpuQueue::GetPriority() const
{
    return m_desc.priority;
}

QueueAccess CpuQueue::GetAccess() const
{
    return m_desc.access;
}

void CpuQueue::Wait(const IFence& fence, uint64_t value)
{
    fence.Wait(value);
}

void CpuQueue::Submit(ICommandList& commands, IFence& fence, uint64_t signal_value)
{
    static_cast<CpuCommandList&>(commands).Play(*m_pool);
    fence.Signal(signal_value);
}

}  // namespace chrono_compute
