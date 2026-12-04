// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "chrono_compute/device/kernels/ptr.h"

namespace test::kernels {

CHRONO_COMPUTE_CONSTANT uint kWaveThreads = 64;
CHRONO_COMPUTE_CONSTANT uint kWaveFacts = 9;

struct WaveParams {
    chrono_compute::device::Ptr<uint> facts;
    chrono_compute::device::Ptr<float> sums;
    uint count;
    uint padding;
};
CHRONO_COMPUTE_CHECK_SIZE(WaveParams, 24);

} // namespace test::kernels
