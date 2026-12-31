// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Prelude.h"

namespace chrono_compute {

static const int32_t reduction_block_size = 256;
static const int32_t reduction_items_per_thread = 8;
static const int32_t reduction_tile_size = reduction_block_size * reduction_items_per_thread;
static const int32_t reduction_outer_dimension_count = 3;

struct LaneLayout {
    uint64_t address;
    int32_t outer_shape[reduction_outer_dimension_count];
    int32_t outer_strides[reduction_outer_dimension_count];
    int32_t component_count;
    int32_t component_stride;
    int32_t item_count;
    int32_t item_stride;
};

struct LaneSums {
    uint64_t address;
    int32_t lane_count;
    int32_t tiles_per_lane;
    int32_t group_count;
};

}  // namespace chrono_compute
