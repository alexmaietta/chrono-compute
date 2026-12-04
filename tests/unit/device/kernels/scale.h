// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "chrono_compute/device/kernels/shared.h"

namespace test::kernels {

struct ScaleParams {
    uint64_t data;
    uint count;
    float factor;
};
CHRONO_COMPUTE_CHECK_SIZE(ScaleParams, 16);

} // namespace test::kernels
