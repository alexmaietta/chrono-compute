// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/spatial/geometry/Intersect.slang"

[shader("compute")]
[numthreads(16, 1, 1)]
void IntersectTrianglePairs(uniform ArrayView<Vec3, 2> corners,
                            uniform ArrayView<int> singles,
                            uniform ArrayView<int> doubles,
                            uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    if (row >= singles.shape[0])
        return;

    Vec3 c[6];
    for (int i = 0; i < 6; ++i)
        c[i] = corners[row, i];
    singles[row] = int(IntersectTriTri(c[0], c[1], c[2], c[3], c[4], c[5]));
    doubles[row] = int(IntersectTriTri(Vec3d(c[0]), Vec3d(c[1]), Vec3d(c[2]),
                                                 Vec3d(c[3]), Vec3d(c[4]), Vec3d(c[5])));
}
