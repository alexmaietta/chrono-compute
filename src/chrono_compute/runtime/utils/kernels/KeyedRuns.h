// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/DevicePointer.h"
#include "chrono_compute/runtime/types/Prelude.h"
#include "chrono_compute/runtime/utils/kernels/ItemLimit.h"

namespace chrono_compute {

static const int32_t keyed_fold_size = 16;

struct KeyedRuns {
    DevicePointer<int32_t> starts;
    DevicePointer<int32_t> lengths;
    DevicePointer<int32_t> count;
    uint64_t partials;
    int32_t capacity;
    int32_t component_count;
};

}  // namespace chrono_compute
