// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/kernels/shared.h"

namespace test {

struct UndeclaredParams {
    uint count;
};

CHRONO_COMPUTE_KERNEL(Undeclared, UndeclaredParams, 64) {
    CHRONO_COMPUTE_GUARD(p.count);
}

} // namespace test
