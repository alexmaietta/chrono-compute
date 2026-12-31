// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/DevicePointer.h"
#include "chrono_compute/runtime/types/Prelude.h"

namespace chrono_compute {

struct ItemLimit {
    DevicePointer<int32_t> count;
    int32_t capacity;
    int32_t padding;
};

#ifdef __SLANG__
int CountItems(ItemLimit limit)
{
    return clamp(*limit.count, 0, limit.capacity);
}
#endif

}  // namespace chrono_compute
