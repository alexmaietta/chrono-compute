// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "chrono_compute/device/execution/kernel_cache.h"
#include "chrono_compute/device/execution/resource_initializer.h"
#include "chrono_compute/device/execution/traffic.h"
#include "chrono_compute/device/memory/allocator.h"

namespace chrono_compute::device {

struct DeviceServices {
    Allocator& allocator;
    KernelCache& kernels;
    TrafficCounters& traffic;
    ResourceInitializer& initializer;
};

} // namespace chrono_compute::device
