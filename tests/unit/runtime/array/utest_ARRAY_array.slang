// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/array/AppendArrayView.h"
#include "chrono_compute/runtime/types/ArrayView.h"

static const int row_scale = 100;

[shader("compute")]
[numthreads(64, 1, 1)]
void Saxpy(uniform ArrayView<float> x,
           uniform ArrayView<float> y,
           uniform float a,
           uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i >= x.shape[0])
        return;
    y[i] = a * x[i] + y[i];
}

[shader("compute")]
[numthreads(8, 8, 1)]
void WriteCoordinates(uniform ArrayView<int, 2> grid, uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.y);
    int column = int(thread.x);
    if (row >= grid.shape[0] || column >= grid.shape[1])
        return;
    grid[row, column] = row_scale * row + column;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void AppendEven(uniform AppendArrayView<int> array, uint3 thread: SV_DispatchThreadID)
{
    int value = int(thread.x);
    if (value % 2 == 0)
        Append(array, value);
}
