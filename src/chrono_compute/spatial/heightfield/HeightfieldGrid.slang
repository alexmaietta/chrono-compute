// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/spatial/heightfield/HeightfieldData.h"
#include "chrono_compute/spatial/mesh/MeshFace.slang"

namespace chrono_compute {

static const int heightfield_cell_face_count = 2;

struct HeightfieldNode {
    int2 position;
    int level;
}

struct HeightfieldBounds {
    Vec3 lower;
    Vec3 upper;
}

struct HeightfieldCell : IDifferentiable {
    int first_face;
    Vec2 lower;
    Vec2 upper;
    float lower_left;
    float lower_right;
    float upper_left;
    float upper_right;

    Vec2 FindRange()
    {
        return Vec2(min(min(lower_left, lower_right), min(upper_left, upper_right)),
                    max(max(lower_left, lower_right), max(upper_left, upper_right)));
    }

    [Differentiable] MeshFace GetFace(int half)
    {
        Vec3 diagonal_start = Vec3(lower, lower_left);
        Vec3 diagonal_end = Vec3(upper, upper_right);
        bool is_lower_right = half == 0;
        if (is_lower_right)
            return {diagonal_start, Vec3(upper.x, lower.y, lower_right), diagonal_end};
        return {diagonal_start, diagonal_end, Vec3(lower.x, upper.y, upper_left)};
    }

    [Differentiable] float Interpolate(Vec2 fraction)
    {
        bool is_lower_right = fraction.x >= fraction.y;
        float corner = is_lower_right ? lower_right : upper_left;
        float longer = max(fraction.x, fraction.y);
        float shorter = min(fraction.x, fraction.y);
        return lower_left + longer * (corner - lower_left) + shorter * (upper_right - corner);
    }
}

struct HeightfieldGrid : FaceSource {
    GradArrayView<float, 2> heights;
    ArrayView<Vec2> ranges;
    Ptr<HeightfieldLevel> levels;
    Vec2 spacing;
    int2 cell_counts;
    int top_level;
    int border;

    __init(HeightfieldData heightfield, int grid)
    {
        int position[1] = { grid };
        this.heights = heightfield.heights.KeepTrailingAxes(position);
        this.ranges = heightfield.ranges[grid];
        this.levels = heightfield.levels;
        this.spacing = heightfield.spacing;
        this.cell_counts = heightfield.cell_counts;
        this.top_level = heightfield.top_level;
        this.border = heightfield.border;
    }

    Vec2 GetSpacing()
    {
        return spacing;
    }

    int2 CountCells()
    {
        return cell_counts;
    }

    HeightfieldNode GetRoot()
    {
        return {int2(0), top_level};
    }

    bool HasNode(HeightfieldNode node)
    {
        return all(node.position < levels[node.level].node_counts);
    }

    int FindNodeIndex(HeightfieldNode node)
    {
        HeightfieldLevel level = levels[node.level];
        return level.first_node + node.position.y * level.node_counts.x + node.position.x;
    }

    [Differentiable] float LoadHeight(int2 post)
    {
        return heights[post.y + border, post.x + border];
    }

    Vec2 LocatePost(int2 post)
    {
        return spacing * (Vec2(post) - 0.5 * Vec2(cell_counts));
    }

    [Differentiable] HeightfieldCell LoadCell(int2 position)
    {
        HeightfieldCell cell;
        cell.first_face =
            heightfield_cell_face_count * (position.y * cell_counts.x + position.x);
        cell.lower = no_diff LocatePost(position);
        cell.upper = no_diff LocatePost(position + 1);
        cell.lower_left = LoadHeight(position);
        cell.lower_right = LoadHeight(position + int2(1, 0));
        cell.upper_left = LoadHeight(position + int2(0, 1));
        cell.upper_right = LoadHeight(position + 1);
        return cell;
    }

    [Differentiable] MeshFace LoadFace(int face)
    {
        int cell = face / heightfield_cell_face_count;
        int2 position = int2(cell % cell_counts.x, cell / cell_counts.x);
        return LoadCell(position).GetFace(face % heightfield_cell_face_count);
    }

    HeightfieldBounds FindBounds(HeightfieldNode node)
    {
        int2 first_post = node.position << node.level;
        int2 last_post = min((node.position + 1) << node.level, cell_counts);
        Vec2 range = ranges[FindNodeIndex(node)];
        return {Vec3(LocatePost(first_post), range.x), Vec3(LocatePost(last_post), range.y)};
    }

    [Differentiable] float EvalHeight(Vec2 position)
    {
        Vec2 posts = position / (no_diff GetSpacing()) + 0.5 * (no_diff Vec2(CountCells()));
        int2 cell = no_diff clamp(int2(floor(posts)), int2(0), cell_counts - 1);
        return LoadCell(cell).Interpolate(saturate(posts - Vec2(cell)));
    }
}

HeightfieldGrid HeightfieldGetGrid(uint64_t id, int grid)
{
    return HeightfieldGrid(*Ptr<HeightfieldData>(id), grid);
}

}  // namespace chrono_compute
