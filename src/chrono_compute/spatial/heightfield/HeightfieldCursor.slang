// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/spatial/heightfield/HeightfieldGrid.slang"

namespace chrono_compute {

interface HeightfieldVolume {
    int2 ChooseFirstChild(Vec2 center);
    bool Reaches(Vec3 lower, Vec3 upper);
}

int FindLowestBit(uint64_t bits)
{
    uint low = uint(bits);
    return low != 0 ? int(firstbitlow(low)) : 32 + int(firstbitlow(uint(bits >> 32)));
}

struct HeightfieldCursor {
    static const int children_per_node = 4;
    static const uint64_t every_child = 0xf;

    HeightfieldNode node;
    uint64_t pending_children;
    bool has_node;

    __init(HeightfieldGrid grid)
    {
        node = grid.GetRoot();
        pending_children = 0;
        has_node = true;
    }

    [mutating] bool FindNextCell<Volume : HeightfieldVolume>(HeightfieldGrid grid,
                                                             Volume volume,
                                                             out HeightfieldCell cell)
    {
        cell = {};
        while (has_node)
        {
            bool is_cell = node.level == 0;
            if (is_cell)
            {
                cell = grid.LoadCell(node.position);
                Vec2 range = cell.FindRange();
                Advance(grid, volume);
                if (volume.Reaches(Vec3(cell.lower, range.x), Vec3(cell.upper, range.y)))
                    return true;
                continue;
            }

            if (ReachesNode(grid, volume))
                pending_children |= every_child << (children_per_node * (node.level - 1));
            Advance(grid, volume);
        }
        return false;
    }

    bool ReachesNode<Volume : HeightfieldVolume>(HeightfieldGrid grid, Volume volume)
    {
        HeightfieldBounds bounds = grid.FindBounds(node);
        return volume.Reaches(bounds.lower, bounds.upper);
    }

    [mutating] void Advance<Volume : HeightfieldVolume>(HeightfieldGrid grid, Volume volume)
    {
        while (pending_children != 0)
        {
            int lowest = FindLowestBit(pending_children);
            pending_children &= pending_children - 1;

            int level = lowest / children_per_node;
            int order = lowest % children_per_node;
            int2 parent = node.position >> (level + 1 - node.level);
            int2 center = (2 * parent + 1) << level;
            int2 first_child = volume.ChooseFirstChild(grid.LocatePost(center));
            node.position = 2 * parent + (first_child ^ int2(order & 1, order >> 1));
            node.level = level;
            if (grid.HasNode(node))
                return;
        }
        has_node = false;
    }
}

}  // namespace chrono_compute
