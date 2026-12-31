// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/spatial/bvh/Bvh.slang"
#include "chrono_compute/spatial/heightfield/HeightfieldGrid.slang"
#include "chrono_compute/spatial/heightfield/kernels/HeightfieldRefitPass.h"

static const Vec2 empty_range = Vec2(bvh_infinity, -bvh_infinity);

groupshared Vec2 block_ranges[refit_group_length][refit_group_length];

struct RefitTask {
    int item;
    int2 block;
}

RefitTask FindTask(HeightfieldRefitPass pass, uint3 group)
{
    int index = int(group.y) * refit_groups_per_row + int(group.x);
    int blocks_per_item = pass.blocks_per_item.x * pass.blocks_per_item.y;
    int block = index % blocks_per_item;

    RefitTask task;
    task.item = index / blocks_per_item;
    task.block = int2(block % pass.blocks_per_item.x, block / pass.blocks_per_item.x);
    return task;
}

Vec2 UniteRanges(Vec2 a, Vec2 b)
{
    return Vec2(min(a.x, b.x), max(a.y, b.y));
}

Vec2 UniteCells(HeightfieldGrid grid, HeightfieldNode node)
{
    int2 first_post = 2 * node.position;
    int2 last_post = min(first_post + 2, grid.cell_counts);
    Vec2 range = empty_range;
    for (int row = first_post.y; row <= last_post.y; ++row)
        for (int column = first_post.x; column <= last_post.x; ++column)
            range = UniteRanges(Vec2(grid.LoadHeight(int2(column, row))), range);
    return range;
}

Vec2 UniteNodes(HeightfieldGrid grid, HeightfieldNode node)
{
    Vec2 range = empty_range;
    for (int order = 0; order < 4; ++order)
    {
        HeightfieldNode child = {2 * node.position + int2(order & 1, order >> 1), node.level - 1};
        if (grid.HasNode(child))
            range = UniteRanges(range, grid.ranges[grid.FindNodeIndex(child)]);
    }
    return range;
}

Vec2 UniteBlockRanges(int2 corner, int stride)
{
    Vec2 lower = UniteRanges(block_ranges[corner.y][corner.x], block_ranges[corner.y][corner.x + stride]);
    Vec2 upper = UniteRanges(block_ranges[corner.y + stride][corner.x],
                             block_ranges[corner.y + stride][corner.x + stride]);
    return UniteRanges(lower, upper);
}

void StoreRange(HeightfieldGrid grid, HeightfieldNode node, Vec2 range)
{
    if (node.level <= grid.top_level && grid.HasNode(node))
        grid.ranges[grid.FindNodeIndex(node)] = range;
}

void RefitBlock(HeightfieldGrid grid, int base_level, int2 block, int2 thread)
{
    HeightfieldNode node = {refit_group_length * block + thread, base_level + 1};
    Vec2 range = empty_range;
    if (grid.HasNode(node))
        range = base_level == 0 ? UniteCells(grid, node) : UniteNodes(grid, node);
    block_ranges[thread.y][thread.x] = range;
    StoreRange(grid, node, range);

    for (int step = 1; step < refit_levels_per_pass; ++step)
    {
        GroupMemoryBarrierWithGroupSync();
        int length = 1 << step;
        bool is_corner = all((thread & (length - 1)) == 0);
        if (!is_corner)
            continue;

        range = UniteBlockRanges(thread, length / 2);
        block_ranges[thread.y][thread.x] = range;
        HeightfieldNode above = {node.position >> step, node.level + step};
        StoreRange(grid, above, range);
    }
}

void RefitGridBlock(HeightfieldData heightfield, HeightfieldRefitPass pass, int grid, int2 block, int2 thread)
{
    bool is_in_pool = grid >= 0 && grid < Length(heightfield.heights);
    if (is_in_pool)
        RefitBlock(HeightfieldGrid(heightfield, grid), pass.base_level, block, thread);
}

void RefitRegionBlock(HeightfieldData heightfield,
                      HeightfieldRefitPass pass,
                      HeightfieldRegion region,
                      int2 block,
                      int2 thread)
{
    int2 first_post = int2(region.first_column, region.first_row) - heightfield.border;
    int2 end_post = first_post + int2(region.column_count, region.row_count);
    int2 first_cell = max(first_post - 1, 0);
    int2 last_cell = min(end_post, heightfield.cell_counts) - 1;
    bool has_cells = region.column_count > 0 && region.row_count > 0 && all(first_cell <= last_cell);
    if (!has_cells)
        return;

    int block_level = pass.base_level + refit_levels_per_pass;
    int2 placed = (first_cell >> block_level) + block;
    if (all(placed <= last_cell >> block_level))
        RefitGridBlock(heightfield, pass, region.grid, placed, thread);
}

[shader("compute")]
[numthreads(refit_group_length, refit_group_length, 1)]
void RefitEveryGridBlocks(uniform HeightfieldData heightfield,
                          uniform HeightfieldRefitPass pass,
                          uint3 group: SV_GroupID,
                          uint3 thread: SV_GroupThreadID)
{
    RefitTask task = FindTask(pass, group);
    if (task.item < pass.item_count)
        RefitGridBlock(heightfield, pass, task.item, task.block, int2(thread.xy));
}

[shader("compute")]
[numthreads(refit_group_length, refit_group_length, 1)]
void RefitListedGridBlocks(uniform HeightfieldData heightfield,
                           uniform HeightfieldRefitPass pass,
                           uniform ArrayView<int> grids,
                           uint3 group: SV_GroupID,
                           uint3 thread: SV_GroupThreadID)
{
    RefitTask task = FindTask(pass, group);
    if (task.item < pass.item_count)
        RefitGridBlock(heightfield, pass, grids[task.item], task.block, int2(thread.xy));
}

[shader("compute")]
[numthreads(refit_group_length, refit_group_length, 1)]
void RefitOneRegionBlocks(uniform HeightfieldData heightfield,
                          uniform HeightfieldRefitPass pass,
                          uniform HeightfieldRegion region,
                          uint3 group: SV_GroupID,
                          uint3 thread: SV_GroupThreadID)
{
    RefitTask task = FindTask(pass, group);
    if (task.item < pass.item_count)
        RefitRegionBlock(heightfield, pass, region, task.block, int2(thread.xy));
}

[shader("compute")]
[numthreads(refit_group_length, refit_group_length, 1)]
void RefitListedRegionBlocks(uniform HeightfieldData heightfield,
                             uniform HeightfieldRefitPass pass,
                             uniform ArrayView<HeightfieldRegion> regions,
                             uint3 group: SV_GroupID,
                             uint3 thread: SV_GroupThreadID)
{
    RefitTask task = FindTask(pass, group);
    if (task.item < pass.item_count)
        RefitRegionBlock(heightfield, pass, regions[task.item], task.block, int2(thread.xy));
}
