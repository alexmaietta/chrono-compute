// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "chrono_compute/device/kernels/ptr.h"
#include "chrono_compute/device/kernels/shared.h"

namespace chrono_compute::tensor::kernels {

CHRONO_COMPUTE_CONSTANT uint kCopyAxes = 8;
CHRONO_COMPUTE_CONSTANT uint kCopyThreads = 256;

struct StridedCopyParams {
    chrono_compute::device::Ptr<uint8_t> source;
    chrono_compute::device::Ptr<uint8_t> destination;
    uint64_t sourceStrides[kCopyAxes];
    uint64_t destinationStrides[kCopyAxes];
    uint shape[kCopyAxes];
    uint axes;
    uint count;
    uint elementBytes;
    uint padding;
};

CHRONO_COMPUTE_CHECK_SIZE(StridedCopyParams, 192);

} // namespace chrono_compute::tensor::kernels
