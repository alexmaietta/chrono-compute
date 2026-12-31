// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/array/GradArrayView.h"
#include "chrono_compute/runtime/types/Vector.h"

#ifndef __SLANG__
#include <cstddef>

#include "chrono_compute/runtime/types/DataType.h"
#endif

namespace chrono_compute {

static const int32_t heightfield_deepest_level = 16;

struct HeightfieldRegion {
    int32_t grid;
    int32_t first_row;
    int32_t first_column;
    int32_t row_count;
    int32_t column_count;
};

struct HeightfieldLevel {
    int32_t first_node;
    Vec2i node_counts;
};

struct HeightfieldData {
    GradArrayView<float, 3> heights;
    ArrayView<Vec2, 2> ranges;
    DevicePointer<HeightfieldLevel> levels;
    Vec2 spacing;
    Vec2i cell_counts;
    int32_t top_level;
    int32_t border;
};

}  // namespace chrono_compute

#ifndef __SLANG__
namespace chrono_compute {

inline constexpr StructField heightfield_region_fields[] = {
    {"grid", dtype_for<int32_t>, offsetof(HeightfieldRegion, grid)},
    {"first_row", dtype_for<int32_t>, offsetof(HeightfieldRegion, first_row)},
    {"first_column", dtype_for<int32_t>, offsetof(HeightfieldRegion, first_column)},
    {"row_count", dtype_for<int32_t>, offsetof(HeightfieldRegion, row_count)},
    {"column_count", dtype_for<int32_t>, offsetof(HeightfieldRegion, column_count)},
};

template <>
inline constexpr DataType dtype_for<HeightfieldRegion> =
    DescribeStruct<HeightfieldRegion>(heightfield_region_fields, "HeightfieldRegion");

}  // namespace chrono_compute
#endif
