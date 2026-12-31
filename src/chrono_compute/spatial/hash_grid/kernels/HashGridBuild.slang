// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/utils/kernels/ItemLimit.h"
#include "chrono_compute/spatial/hash_grid/HashGrid.slang"

[shader("compute")]
[numthreads(1, 1, 1)]
void StorePointCount(uniform Ptr<HashGridData> grid, uniform ItemLimit points)
{
    grid->point_count = CountItems(points);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void WriteCellKeys(uniform Ptr<HashGridData> built,
                   uniform DevicePointer<Vec3> points,
                   uniform DevicePointer<int32_t> groups,
                   uint3 thread: SV_DispatchThreadID)
{
    HashGridData grid = *built;
    int point = int(thread.x);
    if (point >= grid.point_count)
        return;

    int cell = grid.FindCell(grid.FindCoordinates(points[point]));
    int group = grid.HasGroups() ? groups[point] : 0;
    grid.point_keys[point] = grid.MakeKey(cell, group);
    grid.point_ids[point] = point;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void FindCellRanges(uniform Ptr<HashGridData> built, uint3 thread: SV_DispatchThreadID)
{
    HashGridData grid = *built;
    int point = int(thread.x);
    if (point >= grid.point_count)
        return;

    int cell = grid.ReadCell(point);
    bool starts_cell = point == 0 || grid.ReadCell(point - 1) != cell;
    bool ends_cell = point == grid.point_count - 1 || grid.ReadCell(point + 1) != cell;
    if (starts_cell)
        grid.cell_starts[cell] = point;
    if (ends_cell)
        grid.cell_ends[cell] = point + 1;
}
