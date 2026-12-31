// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Scalar.h"
#include "chrono_compute/spatial/hash_grid/HashGridData.h"

namespace chrono_compute {

int FindHashGridCoordinate(float scaled)
{
    static const float first_beyond_int = 2147483648.0;
    static const int last_steppable_int = 2147483646;

    float floored = floor(scaled);
    if (isnan(floored))
        return 0;
    if (floored >= first_beyond_int)
        return last_steppable_int;
    return int(max(floored, -first_beyond_int));
}

int FindHashGridLastCoordinate(int first, int last, int dim)
{
    bool spans_every_cell = int64_t(last) - int64_t(first) >= int64_t(dim);
    return spans_every_cell ? first + dim - 1 : last;
}

extension HashGridData {
    bool HasGroups()
    {
        return has_groups != 0;
    }

    int3 FindCoordinates(Vec3 position)
    {
        Vec3 scaled = position * cell_width_inverse;
        return int3(FindHashGridCoordinate(scaled.x),
                    FindHashGridCoordinate(scaled.y),
                    FindHashGridCoordinate(scaled.z));
    }

    int FindCell(int3 coordinates)
    {
        int x = FloorMod(coordinates.x, dims.x);
        int y = FloorMod(coordinates.y, dims.y);
        int z = FloorMod(coordinates.z, dims.z);
        return (z * dims.y + y) * dims.x + x;
    }

    uint64_t MakeKey(int cell, int group)
    {
        if (!HasGroups())
            return uint64_t(cell);
        return (uint64_t(cell) << hash_grid_group_bits) | uint64_t(uint(group));
    }

    int ReadCell(int index)
    {
        if (!HasGroups())
            return int(point_keys[index]);
        return int(point_keys[index] >> hash_grid_group_bits);
    }

    int FindFirstKey(int first, int end, uint64_t key)
    {
        while (first < end)
        {
            int middle = first + (end - first) / 2;
            if (point_keys[middle] < key)
                first = middle + 1;
            else
                end = middle;
        }
        return first;
    }
}

struct HashGridQuery {
    HashGridData grid;
    int3 first;
    int3 last;
    int3 coordinates;
    int next_point;
    int end_point;
    int group;
    bool is_grouped;

    __init(uint64_t id, Vec3 position, float radius)
    {
        Locate(id, position, radius);
        this.group = 0;
        this.is_grouped = false;
        EnterFirstCell();
    }

    __init(uint64_t id, Vec3 position, float radius, int group)
    {
        Locate(id, position, radius);
        this.group = group;
        this.is_grouped = grid.HasGroups();
        EnterFirstCell();
    }

    [mutating] void Locate(uint64_t id, Vec3 position, float radius)
    {
        this.grid = *Ptr<HashGridData>(id);

        int3 lowest = grid.FindCoordinates(position - radius);
        int3 highest = grid.FindCoordinates(position + radius);
        this.first = lowest;
        this.last = int3(FindHashGridLastCoordinate(lowest.x, highest.x, grid.dims.x),
                         FindHashGridLastCoordinate(lowest.y, highest.y, grid.dims.y),
                         FindHashGridLastCoordinate(lowest.z, highest.z, grid.dims.z));
        this.coordinates = lowest;
        this.next_point = 0;
        this.end_point = 0;
    }

    [mutating] void EnterFirstCell()
    {
        if (grid.point_count > 0)
            EnterCell();
    }

    [mutating] void EnterCell()
    {
        int cell = grid.FindCell(coordinates);
        next_point = grid.cell_starts[cell];
        end_point = grid.cell_ends[cell];
        if (!is_grouped)
            return;

        uint64_t key = grid.MakeKey(cell, group);
        next_point = grid.FindFirstKey(next_point, end_point, key);
        end_point = grid.FindFirstKey(next_point, end_point, key + 1);
    }

    [mutating] bool StepCell()
    {
        if (++coordinates.x <= last.x)
            return true;

        coordinates.x = first.x;
        if (++coordinates.y <= last.y)
            return true;

        coordinates.y = first.y;
        return ++coordinates.z <= last.z;
    }

    [mutating] bool FindNext(out int index)
    {
        index = -1;
        if (grid.point_count == 0)
            return false;

        while (next_point >= end_point)
        {
            if (!StepCell())
                return false;
            EnterCell();
        }
        index = grid.point_ids[next_point++];
        return true;
    }
}

bool HashGridQueryNext(inout HashGridQuery query, out int index)
{
    return query.FindNext(index);
}

int HashGridPointId(uint64_t id, int index)
{
    HashGridData grid = *Ptr<HashGridData>(id);
    int last = max(grid.point_count - 1, 0);
    int point = grid.point_ids[clamp(index, 0, last)];
    bool is_listed = index >= 0 && index < grid.point_count;
    return is_listed ? point : -1;
}

}  // namespace chrono_compute
