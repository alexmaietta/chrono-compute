// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/array/AnyArray.h"

namespace chrono_compute::utils {

void ScatterAdd(
    const AnyArray& values,
    const AnyArray& indices,
    const AnyArray& out,
    const Stream& stream
);

}  // namespace chrono_compute::utils
