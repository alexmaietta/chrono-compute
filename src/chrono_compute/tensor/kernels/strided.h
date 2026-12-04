// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "chrono_compute/device/kernels/ptr.h"
#include "chrono_compute/device/kernels/shared.h"

namespace chrono_compute::tensor::kernels {

CHRONO_COMPUTE_CONSTANT uint kWalkAxes = 8;
CHRONO_COMPUTE_CONSTANT uint kWalkThreads = 256;
CHRONO_COMPUTE_CONSTANT uint kWalkRun = 8;

struct StridedWalk {
    chrono_compute::device::Ptr<uint8_t> source;
    chrono_compute::device::Ptr<uint8_t> destination;
    int64_t sourceStrides[kWalkAxes];
    int64_t destinationStrides[kWalkAxes];
    uint64_t shape[kWalkAxes];
    uint64_t runs;
    uint64_t rowRuns;
    uint64_t threads;
    uint axes;
    uint padding;
};

CHRONO_COMPUTE_CHECK_SIZE(StridedWalk, 240);

} // namespace chrono_compute::tensor::kernels
