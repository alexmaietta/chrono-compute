// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/utils/Search.slang"

[shader("compute")]
[numthreads(1, 1, 1)]
void FindLowerBounds(uniform ArrayView<int> values,
                     uniform ArrayView<int> queries,
                     uniform ArrayView<int, 2> found,
                     uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    found[row, 0] = LowerBound(values, queries[row]);
    found[row, 1] = LowerBound(values, 1, 3, queries[row]);
}
