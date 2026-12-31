// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <memory>

#include "chrono_compute/runtime/device/Buffer.h"
#include "chrono_compute/runtime/device/Device.h"

namespace chrono_compute::cpu {

Buffer WrapBuffer(
    const Device& device,
    void* ptr,
    size_t size,
    const std::shared_ptr<const void>& owner
);

}  // namespace chrono_compute::cpu
