// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/ArrayView.h"

namespace chrono_compute {

int LowerBound<T : __BuiltinArithmeticType>(ArrayView<T> values, int first, int end, T value)
{
    while (first < end)
    {
        int middle = first + (end - first) / 2;
        bool is_before = values[middle] < value;
        first = is_before ? middle + 1 : first;
        end = is_before ? end : middle;
    }
    return first;
}

int LowerBound<T : __BuiltinArithmeticType>(ArrayView<T> values, T value)
{
    return LowerBound<T>(values, 0, values.shape[0], value);
}

}  // namespace chrono_compute
