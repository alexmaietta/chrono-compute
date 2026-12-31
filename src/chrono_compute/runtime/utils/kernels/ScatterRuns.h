// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/DevicePointer.h"

namespace chrono_compute::utils {

static const int32_t scatter_fold_size = 64;

struct ScatterRuns {
    DevicePointer<uint64_t> keys;
    DevicePointer<int32_t> run_offsets;
    uint64_t sums;
    int32_t item_count;
    int32_t component_count;
    int32_t thread_count;
    int32_t padding;
};

}  // namespace chrono_compute::utils
