// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/sync/device_health.h"

#include <utility>

#include "chrono_compute/util/error.h"

namespace chrono_compute::device {

void DeviceHealth::Lose(std::string reason) {
    const std::lock_guard<std::mutex> lock(m_mutex);
    if (m_lost.load(std::memory_order_relaxed)) {
        return;
    }
    m_reason = std::move(reason);
    m_lost.store(true, std::memory_order_release);
}

void DeviceHealth::ThrowIfLost() const {
    if (IsLost()) {
        throw util::DeviceLostError(m_reason);
    }
}

bool DeviceHealth::IsLost() const {
    return m_lost.load(std::memory_order_acquire);
}

} // namespace chrono_compute::device
