// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/device/DeviceHealth.h"

#include <algorithm>

namespace chrono_compute {

void DeviceHealth::Watch(const std::shared_ptr<const IFence>& fence)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    const auto is_gone_or_same = [&](const std::weak_ptr<const IFence>& watched) {
        return watched.expired() || watched.lock() == fence;
    };
    m_fences.erase(
        std::remove_if(m_fences.begin(), m_fences.end(), is_gone_or_same), m_fences.end()
    );
    m_fences.push_back(fence);
}

void DeviceHealth::Wait(const IFence& fence, uint64_t value)
{
    Run([&] { fence.Wait(value, [this] { return MeasureProgress(); }); });
}

bool DeviceHealth::IsLost() const
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    return m_loss.has_value();
}

void DeviceHealth::Lose(const std::string& reason)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_loss)
        m_loss = reason;
}

void DeviceHealth::RequireAlive() const
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    if (m_loss)
        throw DeviceLostError("{}", *m_loss);
}

uint64_t DeviceHealth::MeasureProgress() const
{
    RequireAlive();

    std::vector<std::shared_ptr<const IFence>> live;
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        for (const std::weak_ptr<const IFence>& watched : m_fences)
        {
            if (std::shared_ptr<const IFence> fence = watched.lock())
                live.push_back(std::move(fence));
        }
    }

    uint64_t progress = 0;
    for (const std::shared_ptr<const IFence>& fence : live)
        progress += fence->GetCompletedValue();
    return progress;
}

}  // namespace chrono_compute
