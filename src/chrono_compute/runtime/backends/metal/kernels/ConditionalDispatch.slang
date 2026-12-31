// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/DevicePointer.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void ApplyPredicate(uniform DevicePointer<uint> predicate,
                    uniform DevicePointer<uint> requested_groups,
                    uniform DevicePointer<uint> gated_groups,
                    uint3 thread: SV_DispatchThreadID)
{
    static const uint axis_count = 3;
    bool is_met = *predicate != 0;
    for (uint axis = 0; axis < axis_count; ++axis)
    {
        uint slot = thread.x * axis_count + axis;
        gated_groups[slot] = is_met ? requested_groups[slot] : 0;
    }
}
