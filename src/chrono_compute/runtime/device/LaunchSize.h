// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "chrono_compute/runtime/device/Buffer.h"

namespace chrono_compute {

struct LaunchCount {
    Buffer buffer;
    size_t offset = 0;
};

class LaunchSize {
  public:
    LaunchSize(int64_t item_count);

    LaunchSize(uint32_t width, uint32_t height, uint32_t depth)
        : m_dim({width, height, depth})
    {
    }

    LaunchSize(const std::array<uint32_t, 3>& dim)
        : m_dim(dim)
    {
    }

    LaunchSize(const LaunchSize& largest, LaunchCount count);

    operator const std::array<uint32_t, 3>&() const
    {
        return m_dim;
    }

    const std::optional<LaunchCount>& GetCount() const
    {
        return m_count;
    }

    bool IsEmpty() const
    {
        return m_dim[0] == 0 || m_dim[1] == 0 || m_dim[2] == 0;
    }

  private:
    std::array<uint32_t, 3> m_dim;
    std::optional<LaunchCount> m_count;
};

}  // namespace chrono_compute
