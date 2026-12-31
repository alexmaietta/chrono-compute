// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void WeighLines(uniform ArrayView<float, 3> cube,
                uniform ArrayView<float, 2> sums,
                uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    int j = int(thread.y);
    if (i >= Length(cube) || j >= cube.shape[1])
        return;

    ArrayView<float> line = cube[i][j];
    float total = 0.0;
    for (int k = 0; k < Length(line); ++k)
        total += float(k + 1) * line[k];
    sums[i][j] = total;
}
