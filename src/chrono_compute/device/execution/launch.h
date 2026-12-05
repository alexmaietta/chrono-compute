// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>
#include <variant>

#include "chrono_compute/device/programs/entry_point.h"
#include "chrono_compute/device_export.h"

namespace chrono_compute::device {

struct Threads {
    // NOLINTNEXTLINE(google-explicit-constructor)
    constexpr Threads(uint64_t width = 1, uint64_t height = 1, uint64_t depth = 1)
        : x(width), y(height), z(depth) {}

    uint64_t x;
    uint64_t y;
    uint64_t z;
};

struct Groups {
    uint32_t x = 1;
    uint32_t y = 1;
    uint32_t z = 1;
};

using Extent = std::variant<Threads, Groups>;

CHRONO_COMPUTE_DEVICE_API Groups CountGroups(Size3 groupSize, const Extent& extent);

} // namespace chrono_compute::device
