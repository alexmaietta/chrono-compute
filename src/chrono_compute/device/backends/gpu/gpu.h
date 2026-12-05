// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "chrono_compute/device/backends/backend.h"

namespace chrono_compute::device::backends::gpu {

const BackendProvider& GetCudaProvider();

const BackendProvider& GetHipProvider();

} // namespace chrono_compute::device::backends::gpu
