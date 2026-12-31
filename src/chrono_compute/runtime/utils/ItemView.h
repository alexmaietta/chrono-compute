// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/types/ArrayView.h"

namespace chrono_compute::utils {

inline int32_t CountBits(uint32_t largest)
{
    int32_t bits = 1;
    while ((uint64_t{1} << bits) <= largest)
        ++bits;
    return bits;
}

template <typename T>
ArrayView<T> ViewItems(const AnyArray& array, size_t byte_offset = 0)
{
    const bool is_one_dimensional = array.GetShape().size() == 1;
    if (!is_one_dimensional && !array.IsContiguous())
        throw ArgumentError(
            "Utilities take contiguous or one dimensional arrays, not a strided array of {} "
            "dimensions",
            array.GetShape().size()
        );

    const int32_t item_stride = is_one_dimensional
                                    ? array.GetStrides()[0]
                                    : static_cast<int32_t>(array.GetDtype().GetSize());
    return {{array.GetPtr() + byte_offset}, {static_cast<int32_t>(array.GetSize())}, {item_stride}};
}

}  // namespace chrono_compute::utils
