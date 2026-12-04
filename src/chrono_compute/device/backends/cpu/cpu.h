// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <memory>
#include <vector>

#include "chrono_compute/device/adapter.h"
#include "chrono_compute/device/backends/backend.h"
#include "chrono_compute/device/sync/device_health.h"

namespace chrono_compute::device::backends::cpu {

std::vector<AdapterInfo> ListAdapters();

std::unique_ptr<BackendDevice> CreateDevice(const AdapterInfo& adapter, DeviceHealth& health);

} // namespace chrono_compute::device::backends::cpu
