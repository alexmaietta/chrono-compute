// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/array/AnyArray.h"

namespace chrono_compute::utils {

enum class ScanKind { Inclusive, Exclusive };

void ArrayScan(
    const AnyArray& in_array,
    const AnyArray& out_array,
    const Stream& stream,
    ScanKind kind = ScanKind::Inclusive
);

}  // namespace chrono_compute::utils
