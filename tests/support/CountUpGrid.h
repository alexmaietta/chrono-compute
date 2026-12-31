// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <numeric>
#include <vector>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Stream.h"

namespace chrono_compute {

inline constexpr int32_t grid_rows = 3;
inline constexpr int32_t grid_columns = 4;
inline constexpr int32_t grid_row_stride = grid_columns * sizeof(int32_t);

inline AnyArray CountUpGrid(const Stream& stream)
{
    std::vector<int32_t> values(grid_rows * grid_columns);
    std::iota(values.begin(), values.end(), 0);
    const Array<int32_t> flat(values, stream);
    return AnyArray(flat.GetBuffer(), dtype_for<int32_t>, {grid_rows, grid_columns});
}

inline std::vector<int32_t> ListValues(const AnyArray& array, const Stream& stream)
{
    std::vector<int32_t> values(array.GetSize());
    array.Read(0, values.data(), values.size(), stream);
    return values;
}

}  // namespace chrono_compute
