// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <memory>
#include <vector>

#include "chrono_compute/device/adapter.h"
#include "chrono_compute/device/backends/backend.h"

namespace chrono_compute::device::backends::cpu {

std::vector<AdapterInfo> ListAdapters();

std::unique_ptr<BackendDevice> CreateDevice(const AdapterInfo& adapter);

} // namespace chrono_compute::device::backends::cpu
