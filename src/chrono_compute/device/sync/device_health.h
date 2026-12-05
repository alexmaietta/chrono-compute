// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <atomic>
#include <mutex>
#include <string>

namespace chrono_compute::device {

class DeviceHealth {
  public:
    void Lose(std::string reason);
    void ThrowIfLost() const;
    bool IsLost() const;

  private:
    std::mutex m_mutex;
    std::string m_reason;
    std::atomic<bool> m_lost{false};
};

} // namespace chrono_compute::device
