// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "chrono_compute/device/kernels/ptr.h"

namespace test::kernels {

struct AddParams {
    chrono_compute::device::Ptr<float> values;
    uint count;
    float addend;
};
CHRONO_COMPUTE_CHECK_SIZE(AddParams, 16);

struct Transfer {
    chrono_compute::device::Ptr<float> source;
    chrono_compute::device::Ptr<float> destination;
};

struct CopyParams {
    uint count;
    uint padding;
    Transfer transfer;
};
CHRONO_COMPUTE_CHECK_SIZE(CopyParams, 24);

} // namespace test::kernels
