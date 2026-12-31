// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "chrono_compute/runtime/backends/IDevice.h"

namespace chrono_compute {

struct MemoryReport {
    std::string device_alias;
    size_t total_memory = 0;
    size_t free_memory = 0;
    size_t used_memory = 0;
    size_t peak_memory = 0;
    std::optional<size_t> memory_budget;
    std::vector<MemoryUse> uses;
    std::optional<MemoryPools> pools;
    size_t internal_memory = 0;
    std::vector<MemoryUse> internal_uses;
    std::optional<size_t> driver_memory;
    std::vector<MemoryUse> driver_uses;

    std::string ToString() const;
};

class ScopedMemoryLabel {
  public:
    explicit ScopedMemoryLabel(std::string_view label);
    ~ScopedMemoryLabel();

    ScopedMemoryLabel(const ScopedMemoryLabel&) = delete;
    ScopedMemoryLabel& operator=(const ScopedMemoryLabel&) = delete;

  private:
    size_t m_outer_length;
};

}  // namespace chrono_compute
