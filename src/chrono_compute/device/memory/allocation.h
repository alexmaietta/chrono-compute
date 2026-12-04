// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <cstdint>

#include "chrono_compute/util/span.h"

namespace chrono_compute::device {

struct Allocation {
    virtual ~Allocation();

    uint64_t address = 0;
    uint64_t bytes = 0;
    util::Span<std::byte> host;
};

} // namespace chrono_compute::device
