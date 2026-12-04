// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/kernels/wave.slang"
#include "unit/device/kernels/wave.h"

namespace test::kernels {

using namespace chrono_compute::device;

CHRONO_COMPUTE_KERNEL(DescribeWaves, WaveParams, kWaveThreads) {
    CHRONO_COMPUTE_GUARD(p.count);
    const uint thread = CHRONO_COMPUTE_THREAD;
    const uint facts[kWaveFacts] = {WaveSize(),
                                    WaveLane(),
                                    WaveFirstLane() ? 1u : 0u,
                                    WaveBallot(true).x,
                                    WaveCountBits(true),
                                    WaveReadLane(thread, 0u),
                                    WaveBroadcastFirst(thread),
                                    WaveSum(thread),
                                    WaveExclusiveSum(thread)};
    for (uint fact = 0; fact < kWaveFacts; ++fact) {
        p.facts[thread * kWaveFacts + fact] = facts[fact];
    }
    p.sums[thread] = WaveSum(float(thread));
}

} // namespace test::kernels
