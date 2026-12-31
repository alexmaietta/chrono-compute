// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/DevicePointer.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void WriteGroupCount(uniform DevicePointer<int> item_count,
                     uniform DevicePointer<uint> enclosing_predicate,
                     uniform DevicePointer<uint> group_count,
                     uniform uint largest_item_count,
                     uniform uint block_size,
                     uniform uint group_count_y,
                     uniform uint group_count_z)
{
    bool is_reached = *enclosing_predicate != 0;
    uint wanted = is_reached ? uint(max(*item_count, 0)) : 0;
    uint items = min(wanted, largest_item_count);

    group_count[0] = items == 0 ? 0 : (items - 1) / block_size + 1;
    group_count[1] = group_count_y;
    group_count[2] = group_count_z;
}
