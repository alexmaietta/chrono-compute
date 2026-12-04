// SPDX-License-Identifier: BSD-3-Clause
#include "unit/device/kernels/scale.h"

namespace test::kernels {

CHRONO_COMPUTE_KERNEL(Scale, ScaleParams, 64) {
    CHRONO_COMPUTE_GUARD(p.count);
    p.data[CHRONO_COMPUTE_THREAD] *= p.factor;
}

[shader("compute")][numthreads(64, 1, 1)] void Clear() {}

} // namespace test::kernels
