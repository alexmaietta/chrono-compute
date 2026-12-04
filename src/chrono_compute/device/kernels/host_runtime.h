// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "chrono_compute/device_export.h"

namespace chrono_compute::device {

CHRONO_COMPUTE_DEVICE_API void HostGroupBarrier();

CHRONO_COMPUTE_DEVICE_API void* HostGroupMemory(uint32_t id, size_t bytes);

template <class Pointer> Pointer HostGroupArray(uint32_t id, uint32_t count) {
    using Element = std::remove_pointer_t<Pointer>;
    return static_cast<Pointer>(HostGroupMemory(id, size_t(count) * sizeof(Element)));
}

} // namespace chrono_compute::device
