// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>

namespace chrono_compute::device {

constexpr uint64_t kAllocationAlignment = 256;

constexpr uint64_t DivideRoundingUp(uint64_t value, uint64_t divisor) {
    return (value + divisor - 1) / divisor;
}

constexpr uint64_t RoundUp(uint64_t value, uint64_t multiple) {
    return DivideRoundingUp(value, multiple) * multiple;
}

} // namespace chrono_compute::device
