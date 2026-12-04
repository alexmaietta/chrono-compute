// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/kernels/atomic.slang"

namespace fixture {

using namespace chrono_compute::device;

struct FloatSumParams {
    float* total;
};

[shader("compute")][numthreads(64, 1, 1)] void SumFloats(uniform FloatSumParams p) {
    AtomicAdd(p.total[0], 1.0f);
}

} // namespace fixture
