// SPDX-License-Identifier: BSD-3-Clause
#include "unit/device/kernels/scale.h"

namespace test::kernels {

CHRONO_COMPUTE_KERNEL(Scale, ScaleParams, 64) {
    CHRONO_COMPUTE_GUARD(p.count);
    float* data = (float*)p.data;
    data[CHRONO_COMPUTE_THREAD] *= p.factor;
}

#ifndef CHRONO_COMPUTE_TARGET_WGSL
[shader("compute")][numthreads(64, 1, 1)] void Clear() {}
#endif

} // namespace test::kernels
