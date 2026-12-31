// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/spatial/hash_grid/HashGrid.slang"

[shader("compute")]
[numthreads(16, 1, 1)]
void CountNeighbors(uniform uint64_t grid,
                    uniform ArrayView<Vec3> points,
                    uniform ArrayView<Vec3> centers,
                    uniform ArrayView<int> groups,
                    uniform float radius,
                    uniform ArrayView<int, 2> hits,
                    uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    if (row >= hits.shape[0])
        return;

    Vec3 center = centers[row];
    HashGridQuery query = groups.shape[0] > 0 ? HashGridQuery(grid, center, radius, groups[row])
                                              : HashGridQuery(grid, center, radius);
    int point;
    while (HashGridQueryNext(query, point))
    {
        if (distance(points[point], center) <= radius)
            hits[row, point] = hits[row, point] + 1;
    }
}

[shader("compute")]
[numthreads(16, 1, 1)]
void ListPointIds(uniform uint64_t grid, uniform ArrayView<int> ids, uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index < ids.shape[0])
        ids[index] = HashGridPointId(grid, index);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void ReadPointId(uniform uint64_t grid, uniform int index, uniform ArrayView<int> id)
{
    id[0] = HashGridPointId(grid, index);
}
