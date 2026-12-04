// SPDX-License-Identifier: BSD-3-Clause
#include "unit/tensor/kernels/views.h"

namespace test::kernels {

CHRONO_COMPUTE_KERNEL(ScaleView, ScaleViewParams, kViewThreads) {
    ScaleElement(p, CHRONO_COMPUTE_THREAD);
}

} // namespace test::kernels
