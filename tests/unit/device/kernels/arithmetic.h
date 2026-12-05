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

CHRONO_COMPUTE_CONSTANT uint kTableAddends = 1020;

struct TableParams {
    chrono_compute::device::Ptr<float> values;
    uint count;
    uint padding;
    float addends[kTableAddends];
};
CHRONO_COMPUTE_CHECK_SIZE(TableParams, 4096);

} // namespace test::kernels
