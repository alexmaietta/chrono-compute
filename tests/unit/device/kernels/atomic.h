// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "chrono_compute/device/kernels/ptr.h"

namespace test::kernels {

CHRONO_COMPUTE_CONSTANT uint kAtomicThreads = 64;
CHRONO_COMPUTE_CONSTANT uint kGroupBins = 4;

struct AtomicParams {
    chrono_compute::device::Ptr<uint> words;
    chrono_compute::device::Ptr<int> ints;
    chrono_compute::device::Ptr<float> floats;
    chrono_compute::device::Ptr<uint64_t> wide;
    uint count;
    uint slots;
};
CHRONO_COMPUTE_CHECK_SIZE(AtomicParams, 40);

} // namespace test::kernels
