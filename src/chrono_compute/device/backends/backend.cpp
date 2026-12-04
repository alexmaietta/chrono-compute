// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/backends/backend.h"

namespace chrono_compute::device::backends {

BackendQueue::~BackendQueue() = default;

BackendKernel::~BackendKernel() = default;

BackendDevice::~BackendDevice() = default;

} // namespace chrono_compute::device::backends
