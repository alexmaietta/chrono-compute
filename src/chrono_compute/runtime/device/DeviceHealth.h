// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "chrono_compute/runtime/backends/IFence.h"
#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

class DeviceHealth {
  public:
    void Watch(const std::shared_ptr<const IFence>& fence);
    void Wait(const IFence& fence, uint64_t value);
    bool IsLost() const;

    template <typename Action>
    void Run(const Action& action)
    {
        RequireAlive();
        try
        {
            action();
        }
        catch (const DeviceLostError& error)
        {
            Lose(error.what());
            throw;
        }
    }

  private:
    void Lose(const std::string& reason);
    void RequireAlive() const;
    uint64_t MeasureProgress() const;

    mutable std::mutex m_mutex;
    std::optional<std::string> m_loss;
    std::vector<std::weak_ptr<const IFence>> m_fences;
};

}  // namespace chrono_compute
