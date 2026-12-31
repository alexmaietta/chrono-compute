// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/DevicePointer.h"
#include "chrono_compute/runtime/types/Vector.h"

namespace chrono_compute {

static const int32_t hash_grid_group_bits = 32;

struct HashGridData {
    DevicePointer<uint64_t> point_keys;
    DevicePointer<int32_t> point_ids;
    DevicePointer<int32_t> cell_starts;
    DevicePointer<int32_t> cell_ends;
    Vec3i dims;
    int32_t point_count;
    float cell_width_inverse;
    int32_t has_groups;
};

}  // namespace chrono_compute
