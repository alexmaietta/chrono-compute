// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include "chrono_compute/runtime/device/MemoryReport.h"

namespace chrono_compute {

class MemoryLedger : public std::enable_shared_from_this<MemoryLedger> {
  public:
    void SetBudget(std::optional<size_t> budget);
    void RequireRoom(size_t size) const;
    std::shared_ptr<const void> Record(size_t size);
    std::shared_ptr<const void> Record(const std::string& label, size_t size);
    MemoryReport Report() const;

  private:
    void RequireRoomLocked(size_t size) const;
    void Release(MemoryUse& use, size_t size);

    mutable std::mutex m_mutex;
    std::optional<size_t> m_budget;
    size_t m_used = 0;
    size_t m_peak = 0;
    std::map<std::string, MemoryUse> m_uses;
};

}  // namespace chrono_compute
