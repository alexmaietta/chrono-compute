// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <optional>

#include "chrono_compute/runtime/array/Array.h"

namespace chrono_compute::utils {

class ItemCount {
  public:
    ItemCount(int32_t count);
    ItemCount(Array<int32_t> count);

    std::optional<int32_t> GetHostCount() const;
    const std::optional<Array<int32_t>>& GetDeviceCount() const;

  private:
    int32_t m_host_count = 0;
    std::optional<Array<int32_t>> m_device_count;
};

}  // namespace chrono_compute::utils
