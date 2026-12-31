// SPDX-License-Identifier: BSD-3-Clause

#ifndef CHRONO_COMPUTE_DEBUG
#define CHRONO_COMPUTE_DEBUG
#endif

#include "chrono_compute/runtime/types/ArrayView.h"

[shader("compute")]
[numthreads(4, 2, 1)]
void WritePositions(uniform ArrayView<int, 3> positions,
                    uint3 group: SV_GroupID,
                    uint3 local: SV_GroupThreadID,
                    uint3 thread: SV_DispatchThreadID)
{
    bool is_consistent = all(thread == group * uint3(4, 2, 1) + local);
    int index = int(thread.x + 100 * (thread.y + 100 * thread.z));
    positions[int(thread.z), int(thread.y), int(thread.x)] = is_consistent ? index : -1;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void WritePastTheEnd(uniform ArrayView<int> values, uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < Length(values))
        values[i + 1] = 7;
}
