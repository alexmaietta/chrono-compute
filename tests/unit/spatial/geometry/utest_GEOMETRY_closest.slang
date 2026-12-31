// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/spatial/geometry/Closest.slang"

[shader("compute")]
[numthreads(16, 1, 1)]
void FindClosestEdgePoints(uniform ArrayView<Vec3, 2> corners,
                           uniform ArrayView<Vec3> results,
                           uint3 thread: SV_DispatchThreadID)
{
    static const float epsilon = 1e-12;
    int row = int(thread.x);
    if (row >= results.shape[0])
        return;

    EdgeEdgePoints points = ClosestPointEdgeEdge(
        corners[row, 0], corners[row, 1], corners[row, 2], corners[row, 3], epsilon);
    results[row] = Vec3(points.s, points.t, points.distance);
}
