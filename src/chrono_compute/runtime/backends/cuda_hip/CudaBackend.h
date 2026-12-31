// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/backends/cuda_hip/DriverBackend.h"

namespace chrono_compute {

const DriverBackend& GetCudaBackend();

}  // namespace chrono_compute
