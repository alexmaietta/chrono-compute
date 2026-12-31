// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/utils/kernels/ReductionLanes.h"

namespace chrono_compute {

uint64_t LocateOuter(LaneLayout layout, int outer)
{
    uint64_t address = layout.address;
    for (int axis = reduction_outer_dimension_count - 1; axis >= 0; --axis)
    {
        int extent = layout.outer_shape[axis];
        address += uint64_t(int64_t(outer % extent) * layout.outer_strides[axis]);
        outer /= extent;
    }
    return address;
}

uint64_t LocateLane(LaneLayout layout, int lane)
{
    int component = lane % layout.component_count;
    return LocateOuter(layout, lane / layout.component_count) +
           uint64_t(component) * uint64_t(layout.component_stride);
}

uint64_t LocateItem(LaneLayout layout, uint64_t lane_address, int item)
{
    return lane_address + uint64_t(int64_t(item) * layout.item_stride);
}

int FindItem(int tile, int step, uint thread)
{
    return tile * reduction_tile_size + step * reduction_block_size + int(thread);
}

}  // namespace chrono_compute
