// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cpu/CpuFence.h"

#include <algorithm>

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

uint64_t CpuFence::GetCompletedValue() const
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    return m_completed;
}

bool CpuFence::WaitFor(uint64_t value, std::chrono::nanoseconds timeout) const
{
    std::unique_lock<std::mutex> lock(m_mutex);
    return m_signaled.wait_for(lock, timeout, [&] { return m_completed >= value; });
}

void CpuFence::Signal(uint64_t value)
{
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        m_completed = std::max(m_completed, value);
    }
    m_signaled.notify_all();
}

SharedHandle CpuFence::Share() const
{
    throw UnsupportedError("The CPU cannot share its fences with other devices");
}

}  // namespace chrono_compute
