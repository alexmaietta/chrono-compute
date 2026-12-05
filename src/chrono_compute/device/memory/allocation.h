// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>

#include "chrono_compute/device/memory/resource.h"
#include "chrono_compute/util/span.h"

namespace chrono_compute::device {

struct Location;

struct Allocation : Resource {
    virtual Location Root() const;

    uint64_t address = 0;
    uint64_t bytes = 0;
    util::Span<std::byte> host;
    bool zeroed = false;
};

struct Location {
    std::reference_wrapper<const Allocation> allocation;
    uint64_t offset = 0;
};

inline Location Allocation::Root() const {
    return {*this, 0};
}

} // namespace chrono_compute::device
