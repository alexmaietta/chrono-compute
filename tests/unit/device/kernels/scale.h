// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "chrono_compute/device/kernels/ptr.h"

namespace test::kernels {

struct ScaleParams {
    chrono_compute::device::Ptr<float> data;
    uint count;
    float factor;
};
CHRONO_COMPUTE_CHECK_SIZE(ScaleParams, 16);

} // namespace test::kernels
