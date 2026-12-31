// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/array/GradArrayView.h"
#include "chrono_compute/runtime/types/Vector.h"

namespace module_test {

struct Survey {
    chrono_compute::GradArrayView<chrono_compute::Vec3> points;
    chrono_compute::GradArrayView<float> distances;
    uint64_t mesh;
};

}  // namespace module_test
