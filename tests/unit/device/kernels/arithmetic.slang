// SPDX-License-Identifier: BSD-3-Clause
#include "unit/device/kernels/arithmetic.h"

namespace test::kernels {

CHRONO_COMPUTE_KERNEL(AddScalar, AddParams, 64) {
    CHRONO_COMPUTE_GUARD(p.count);
    p.values[CHRONO_COMPUTE_THREAD] += p.addend;
}

CHRONO_COMPUTE_KERNEL(AddTable, Ptr<TableParams>, 64) {
    CHRONO_COMPUTE_GUARD(p.count);
    p.values[CHRONO_COMPUTE_THREAD] += p.addends[CHRONO_COMPUTE_THREAD % kTableAddends];
}

CHRONO_COMPUTE_KERNEL(CopyValues, CopyParams, 64) {
    CHRONO_COMPUTE_GUARD(p.count);
    p.transfer.destination[CHRONO_COMPUTE_THREAD] = p.transfer.source[CHRONO_COMPUTE_THREAD];
}

} // namespace test::kernels
