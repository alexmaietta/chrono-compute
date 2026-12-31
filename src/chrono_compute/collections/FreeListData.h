// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/DevicePointer.h"
#include "chrono_compute/runtime/types/Prelude.h"

namespace chrono_compute {

struct FreeListData {
    DevicePointer<int32_t> stack;
    int32_t capacity;
    int32_t free_count;
    int32_t failed_acquire_count;
    int32_t failed_release_count;
};

}  // namespace chrono_compute
