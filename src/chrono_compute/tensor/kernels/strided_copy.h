// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "chrono_compute/device/kernels/ptr.h"
#include "chrono_compute/device/kernels/shared.h"

namespace chrono_compute::tensor::kernels {

CHRONO_COMPUTE_CONSTANT uint kCopyAxes = 8;
CHRONO_COMPUTE_CONSTANT uint kCopyThreads = 256;
CHRONO_COMPUTE_CONSTANT uint kCopyRun = 8;

struct StridedCopyParams {
    chrono_compute::device::Ptr<uint8_t> source;
    chrono_compute::device::Ptr<uint8_t> destination;
    int64_t sourceStrides[kCopyAxes];
    int64_t destinationStrides[kCopyAxes];
    uint64_t shape[kCopyAxes];
    uint64_t runs;
    uint64_t rowRuns;
    uint64_t threads;
    uint axes;
    uint padding;
};

CHRONO_COMPUTE_CHECK_SIZE(StridedCopyParams, 240);

} // namespace chrono_compute::tensor::kernels
