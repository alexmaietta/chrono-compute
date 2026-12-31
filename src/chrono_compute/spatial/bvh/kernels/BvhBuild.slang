// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/spatial/bvh/BvhData.h"
#include "chrono_compute/spatial/bvh/kernels/BvhClimb.slang"
#include "chrono_compute/spatial/bvh/kernels/BvhLimits.h"
#include "chrono_compute/spatial/bvh/kernels/BvhLinking.slang"

static const int first_group_word = 6;
static const int last_group_word = 7;

groupshared Atomic<uint> smallest_words[bvh_extent_word_count];

void IncludeInGroupExtent(BvhData bvh, int item)
{
    uint group = OrderGroup(LoadGroup(bvh, item));
    smallest_words[first_group_word].min(group);
    smallest_words[last_group_word].min(~group);

    Vec3 center = FindCenter(bvh, item);
    if (!all(isfinite(center)))
        return;

    for (int axis = 0; axis < 3; ++axis)
    {
        uint ordered = OrderFloat(center[axis]);
        smallest_words[axis].min(ordered);
        smallest_words[bvh_upper_word_offset + axis].min(~ordered);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void FindBuildExtent(uniform BvhData bvh,
                     uniform ArrayView<uint32_t> packed_extent,
                     uint3 dispatch_thread: SV_DispatchThreadID,
                     uint thread: SV_GroupIndex)
{
    int word = int(thread);
    bool owns_word = word < bvh_extent_word_count;
    if (owns_word)
        smallest_words[word].store(~0u);
    GroupMemoryBarrierWithGroupSync();

    int item = int(dispatch_thread.x);
    if (item < bvh.item_count)
        IncludeInGroupExtent(bvh, item);
    GroupMemoryBarrierWithGroupSync();

    if (owns_word)
        InterlockedMin(*packed_extent.Locate(word), smallest_words[word].load());
}

[shader("compute")]
[numthreads(256, 1, 1)]
void WriteSortKeys(uniform BvhData bvh,
                   uniform ArrayView<uint32_t> packed_extent,
                   uniform int wanted_axis_bits,
                   uniform ArrayView<uint64_t> keys,
                   uniform ArrayView<int> items,
                   uint3 thread: SV_DispatchThreadID)
{
    int item = int(thread.x);
    if (item >= bvh.item_count)
        return;

    GroupSpan groups = {packed_extent[first_group_word], ~packed_extent[last_group_word]};
    CenterExtent extent = CenterExtent(packed_extent, 0);
    keys[item] = EncodeSortKey(bvh, item, groups, extent, wanted_axis_bits);
    items[item] = item;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void LinkNodes(uniform ArrayView<uint64_t> keys,
               uniform BvhData bvh,
               uniform int leaf_size,
               uint3 thread: SV_DispatchThreadID)
{
    int item = int(thread.x);
    if (item >= bvh.item_count)
        return;

    bvh.nodes[item] = MakeEmptyNode(item, -1);
    if (item == 0)
        bvh.parents[bvh.root] = -1;
    bool owns_inner_node = item < bvh.item_count - 1;
    if (!owns_inner_node)
        return;

    SortedKeys sorted = {keys, 0, bvh.item_count - 1};
    LinkInnerNode(bvh, sorted, item, leaf_size);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void RefitNodes(uniform BvhData bvh, uint3 thread: SV_DispatchThreadID)
{
    int leaf = int(thread.x);
    if (leaf >= bvh.item_count)
        return;

    BoundsClimber climber = {bvh};
    ClimbFromLeaf(bvh, leaf, climber);
}
