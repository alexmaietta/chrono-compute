// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <memory>
#include <vector>

#include "chrono_compute/device/adapter.h"
#include "chrono_compute/device/backends/backend.h"
#include "chrono_compute/device/programs/entry_point.h"
#include "chrono_compute/device/sync/device_health.h"
#include "chrono_compute/util/span.h"

namespace chrono_compute::device::backends {

struct BackendEntry {
    Backend backend = Backend::Cpu;
    KernelTarget kernelTarget = KernelTarget::Cpu;
    std::vector<AdapterInfo> (*listAdapters)() = nullptr;
    std::unique_ptr<BackendDevice> (*createDevice)(const AdapterInfo& adapter,
                                                   DeviceHealth& health) = nullptr;
};

util::Span<const BackendEntry> ListBackends();

const BackendEntry& FindBackend(Backend backend);

} // namespace chrono_compute::device::backends
