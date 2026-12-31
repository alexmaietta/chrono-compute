// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"

namespace chrono_compute {

int FindGroupedRow(ArrayView<int32_t> first_groups, int group)
{
    int first = 0;
    int length = first_groups.shape[0];
    do
    {
        int half = length / 2;
        if (first_groups[first + half] <= group)
            first += half;
        length -= half;
    }
    while (length > 1);
    return first;
}

}  // namespace chrono_compute
