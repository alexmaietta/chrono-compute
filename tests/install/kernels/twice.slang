// SPDX-License-Identifier: BSD-3-Clause
#include "kernels/twice.h"

namespace install::kernels {

CHRONO_COMPUTE_KERNEL(Twice, TwiceParams, 64) {
    CHRONO_COMPUTE_GUARD(p.count);
    uint* data = (uint*)p.data;
    data[CHRONO_COMPUTE_THREAD] *= 2;
}

} // namespace install::kernels
