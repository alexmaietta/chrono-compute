// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "chrono_compute/device/kernels/shared.h"

namespace install::kernels {

struct TwiceParams {
    uint64_t data;
    uint count;
    uint padding;
};
CHRONO_COMPUTE_CHECK_SIZE(TwiceParams, 16);

} // namespace install::kernels
