// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/spatial/bvh/BvhData.h"
#include "chrono_compute/spatial/bvh/kernels/BvhClimb.slang"
#include "chrono_compute/spatial/bvh/kernels/BvhLimits.h"
#include "chrono_compute/spatial/bvh/kernels/BvhLinking.slang"

bool StartsGroup(BvhData bvh, int position, int group)
{
    return position == 0 || LoadGroup(bvh, bvh.primitives[position - 1]) != group;
}

bool EndsGroup(BvhData bvh, int position, int group)
{
    return position == bvh.item_count - 1 || LoadGroup(bvh, bvh.primitives[position + 1]) != group;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void FlagChosenPositions(uniform BvhData bvh,
                         uniform ArrayView<Bool> mask,
                         uniform ArrayView<int> flags,
                         uint3 thread: SV_DispatchThreadID)
{
    int position = int(thread.x);
    if (position < bvh.item_count)
        flags[position] = IsInChosenGroup(bvh, mask, position) ? 1 : 0;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void BoundChosenGroups(uniform BvhData bvh,
                       uniform ArrayView<int> positions,
                       uniform ArrayView<int> chosen_count,
                       uniform ArrayView<uint32_t> extents,
                       uniform ArrayView<int> group_ends,
                       uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index >= chosen_count[0])
        return;

    int position = positions[index];
    int item = bvh.primitives[position];
    int group = LoadGroup(bvh, item);
    if (StartsGroup(bvh, position, group))
        group_ends[2 * group] = position;
    if (EndsGroup(bvh, position, group))
        group_ends[2 * group + 1] = position;

    Vec3 center = FindCenter(bvh, item);
    if (!all(isfinite(center)))
        return;

    int first_word = bvh_group_extent_word_count * group;
    for (int axis = 0; axis < 3; ++axis)
    {
        uint ordered = OrderFloat(center[axis]);
        InterlockedMin(*extents.Locate(first_word + axis), ordered);
        InterlockedMin(*extents.Locate(first_word + bvh_upper_word_offset + axis), ~ordered);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void WriteChosenSortKeys(uniform BvhData bvh,
                         uniform ArrayView<int> positions,
                         uniform ArrayView<int> chosen_count,
                         uniform ArrayView<uint32_t> extents,
                         uniform int wanted_axis_bits,
                         uniform ArrayView<uint64_t> keys,
                         uniform ArrayView<int> items,
                         uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index >= chosen_count[0])
        return;

    int item = bvh.primitives[positions[index]];
    int first_group = LoadGroup(bvh, bvh.primitives[0]);
    int last_group = LoadGroup(bvh, bvh.primitives[bvh.item_count - 1]);
    GroupSpan groups = {OrderGroup(first_group), OrderGroup(last_group)};
    CenterExtent extent = CenterExtent(extents, bvh_group_extent_word_count * LoadGroup(bvh, item));

    keys[index] = EncodeSortKey(bvh, item, groups, extent, wanted_axis_bits);
    items[index] = item;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void PlaceChosenItems(uniform BvhData bvh,
                      uniform ArrayView<int> positions,
                      uniform ArrayView<int> chosen_count,
                      uniform ArrayView<uint64_t> keys,
                      uniform ArrayView<int> items,
                      uniform ArrayView<uint64_t> placed_keys,
                      uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index >= chosen_count[0])
        return;

    int position = positions[index];
    placed_keys[position] = keys[index];
    bvh.primitives[position] = items[index];
}

[shader("compute")]
[numthreads(256, 1, 1)]
void LinkChosenNodes(uniform BvhData bvh,
                     uniform ArrayView<int> positions,
                     uniform ArrayView<int> chosen_count,
                     uniform ArrayView<uint64_t> placed_keys,
                     uniform ArrayView<int> group_ends,
                     uniform ArrayView<int> group_roots,
                     uniform int leaf_size,
                     uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index >= chosen_count[0])
        return;

    int position = positions[index];
    int group = LoadGroup(bvh, bvh.primitives[position]);
    SortedKeys sorted = {placed_keys, group_ends[2 * group], group_ends[2 * group + 1]};

    bool is_end = position == sorted.first_position || position == sorted.last_position;
    bool owns_root = group_roots[group] == bvh.item_count + position;
    bool owns_inner_node = !is_end || owns_root;
    if (owns_inner_node)
        LinkInnerNode(bvh, sorted, position, leaf_size);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void MarkChosenPaths(uniform BvhData bvh,
                     uniform ArrayView<Bool> mask,
                     uniform ArrayView<uint> marks,
                     uint3 thread: SV_DispatchThreadID)
{
    int position = int(thread.x);
    if (position < bvh.item_count && IsInChosenGroup(bvh, mask, position))
        MarkPathFromLeaf(bvh, marks, position);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void RefitChosenNodes(uniform BvhData bvh,
                      uniform ArrayView<Bool> mask,
                      uniform ArrayView<uint> marks,
                      uint3 thread: SV_DispatchThreadID)
{
    int position = int(thread.x);
    if (position >= bvh.item_count || !IsInChosenGroup(bvh, mask, position))
        return;

    BoundsClimber climber = {bvh};
    ClimbFromMarkedLeaf(bvh, marks, position, climber);
}
