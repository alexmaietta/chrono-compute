// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "chrono_compute/device/kernels/shared.h"

namespace chrono_compute::device {

struct SampledHandle {
    uint64_t value CHRONO_COMPUTE_DEFAULT(0);
};
CHRONO_COMPUTE_CHECK_SIZE(SampledHandle, 8);

struct StorageHandle {
    uint64_t value CHRONO_COMPUTE_DEFAULT(0);
};
CHRONO_COMPUTE_CHECK_SIZE(StorageHandle, 8);

} // namespace chrono_compute::device
