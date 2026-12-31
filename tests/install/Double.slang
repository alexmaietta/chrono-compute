// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void Double(uint3 thread : SV_DispatchThreadID, uniform ArrayView<int> values)
{
    values[thread.x] *= 2;
}
