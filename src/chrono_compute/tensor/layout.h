// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>

#include "chrono_compute/tensor/axes.h"

namespace chrono_compute::tensor {

struct Layout {
    Axes shape;
    Axes strides;
    int64_t origin = 0;
};

} // namespace chrono_compute::tensor
