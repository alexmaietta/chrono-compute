// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/device/kernels/StridedCopy.h"
#include "chrono_compute/runtime/utils/kernels/ItemLimit.h"

namespace chrono_compute {

struct GradientSum {
    ElementLayout target;
    ElementLayout source;
    ItemLimit items;
    int32_t elements_per_item;
    int32_t component_count;
    int32_t thread_count;
};

}  // namespace chrono_compute
