// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <atomic>
#include <cstdint>

#include "chrono_compute/device/execution/kernels.h"
#include "chrono_compute/device/execution/queue.h"
#include "chrono_compute/device/execution/resource_initializer.h"
#include "chrono_compute/device/memory/allocator.h"
#include "chrono_compute/device/sync/device_health.h"

namespace chrono_compute::device {

struct TrafficCounters {
    std::atomic<uint64_t> uploadedBytes{0};
    std::atomic<uint64_t> downloadedBytes{0};
    std::atomic<uint64_t> copiedBytes{0};
    std::atomic<uint64_t> barriers{0};

    TrafficStats Read() const {
        TrafficStats stats;
        stats.uploadedBytes = uploadedBytes;
        stats.downloadedBytes = downloadedBytes;
        stats.copiedBytes = copiedBytes;
        stats.barriers = barriers;
        return stats;
    }
};

struct DeviceServices {
    Allocator& allocator;
    KernelCache& kernels;
    TrafficCounters& traffic;
    ResourceInitializer& initializer;
    DeviceHealth& health;
};

} // namespace chrono_compute::device
