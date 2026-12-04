// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "chrono_compute/device/kernels/group.h"

namespace test::kernels {

CHRONO_COMPUTE_CONSTANT uint kSumThreads = 64;
CHRONO_COMPUTE_CONSTANT uint kTileSide = 8;

struct GroupParams {
    chrono_compute::device::Ptr<float> values;
    chrono_compute::device::Ptr<float> results;
    uint count;
    uint padding;
};
CHRONO_COMPUTE_CHECK_SIZE(GroupParams, 24);

} // namespace test::kernels
