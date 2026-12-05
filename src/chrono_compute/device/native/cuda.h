// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>

#include "chrono_compute/device/device.h"
#include "chrono_compute/device/execution/extension.h"
#include "chrono_compute/device_export.h"

namespace chrono_compute::device::cuda {

class CHRONO_COMPUTE_DEVICE_API Adoption final : public device::Adoption {
  public:
    uint64_t context = 0;
};

CHRONO_COMPUTE_DEVICE_API uint64_t GetContext(const Device& device);

CHRONO_COMPUTE_DEVICE_API uint64_t GetStream(BackendRecording& recording);

} // namespace chrono_compute::device::cuda
