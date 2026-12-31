// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/utils/kernels/ItemLimit.h"
#include "chrono_compute/runtime/utils/kernels/PackedValue.slang"
#include "chrono_compute/runtime/utils/kernels/ReductionLanes.slang"

groupshared uint2 block_sums[reduction_block_size];

T SumBlock<T : __BuiltinArithmeticType>(uint thread, T value)
    where T : IPackedValue
{
    block_sums[thread] = value.Pack();
    for (uint width = reduction_block_size / 2; width > 0; width /= 2)
    {
        GroupMemoryBarrierWithGroupSync();
        if (thread < width)
        {
            T sum = T.Unpack(block_sums[thread]) + T.Unpack(block_sums[thread + width]);
            block_sums[thread] = sum.Pack();
        }
    }
    GroupMemoryBarrierWithGroupSync();

    T total = T.Unpack(block_sums[0]);
    GroupMemoryBarrierWithGroupSync();
    return total;
}

void SumTile<T : __BuiltinArithmeticType>(LaneLayout values,
                                          int item_count,
                                          LaneSums sums,
                                          int work,
                                          uint thread)
    where T : IPackedValue
{
    int lane = work / sums.tiles_per_lane;
    int tile = work % sums.tiles_per_lane;
    uint64_t lane_address = LocateLane(values, lane);

    T sum = T(0);
    for (int step = 0; step < reduction_items_per_thread; ++step)
    {
        int item = FindItem(tile, step, thread);
        if (item < item_count)
            sum = sum + *Ptr<T>(LocateItem(values, lane_address, item));
    }

    T total = SumBlock(thread, sum);
    if (thread == 0)
        Ptr<T>(sums.address)[work] = total;
}

void MultiplyTile<T : __BuiltinArithmeticType>(LaneLayout a,
                                              LaneLayout b,
                                              int item_count,
                                              LaneSums sums,
                                              int work,
                                              uint thread)
    where T : IPackedValue
{
    int lane = work / sums.tiles_per_lane;
    int tile = work % sums.tiles_per_lane;
    uint64_t a_lane = LocateOuter(a, lane);
    uint64_t b_lane = LocateOuter(b, lane);

    T sum = T(0);
    for (int step = 0; step < reduction_items_per_thread; ++step)
    {
        int item = FindItem(tile, step, thread);
        if (item >= item_count)
            continue;

        uint64_t a_item = LocateItem(a, a_lane, item);
        uint64_t b_item = LocateItem(b, b_lane, item);
        for (int component = 0; component < a.component_count; ++component)
        {
            uint64_t component_offset = uint64_t(component) * uint64_t(a.component_stride);
            T a_component = *Ptr<T>(a_item + component_offset);
            T b_component = *Ptr<T>(b_item + component_offset);
            sum = sum + a_component * b_component;
        }
    }

    T total = SumBlock(thread, sum);
    if (thread == 0)
        Ptr<T>(sums.address)[work] = total;
}

[shader("compute")]
[numthreads(reduction_block_size, 1, 1)]
void SumUintLanes(uniform LaneLayout values,
                  uniform ItemLimit items,
                  uniform LaneSums sums,
                  uint3 group: SV_GroupID,
                  uint thread: SV_GroupIndex)
{
    int item_count = CountItems(items);
    int work_count = sums.lane_count * sums.tiles_per_lane;
    for (int work = int(group.x); work < work_count; work += sums.group_count)
        SumTile<uint>(values, item_count, sums, work, thread);
}

[shader("compute")]
[numthreads(reduction_block_size, 1, 1)]
void SumUint64Lanes(uniform LaneLayout values,
                    uniform ItemLimit items,
                    uniform LaneSums sums,
                    uint3 group: SV_GroupID,
                    uint thread: SV_GroupIndex)
{
    int item_count = CountItems(items);
    int work_count = sums.lane_count * sums.tiles_per_lane;
    for (int work = int(group.x); work < work_count; work += sums.group_count)
        SumTile<uint64_t>(values, item_count, sums, work, thread);
}

[shader("compute")]
[numthreads(reduction_block_size, 1, 1)]
void SumFloatLanes(uniform LaneLayout values,
                   uniform ItemLimit items,
                   uniform LaneSums sums,
                   uint3 group: SV_GroupID,
                   uint thread: SV_GroupIndex)
{
    int item_count = CountItems(items);
    int work_count = sums.lane_count * sums.tiles_per_lane;
    for (int work = int(group.x); work < work_count; work += sums.group_count)
        SumTile<float>(values, item_count, sums, work, thread);
}

[shader("compute")]
[numthreads(reduction_block_size, 1, 1)]
void SumDoubleLanes(uniform LaneLayout values,
                    uniform ItemLimit items,
                    uniform LaneSums sums,
                    uint3 group: SV_GroupID,
                    uint thread: SV_GroupIndex)
{
    int item_count = CountItems(items);
    int work_count = sums.lane_count * sums.tiles_per_lane;
    for (int work = int(group.x); work < work_count; work += sums.group_count)
        SumTile<double>(values, item_count, sums, work, thread);
}

[shader("compute")]
[numthreads(reduction_block_size, 1, 1)]
void MultiplyUintLanes(uniform LaneLayout a,
                       uniform LaneLayout b,
                       uniform ItemLimit items,
                       uniform LaneSums sums,
                       uint3 group: SV_GroupID,
                       uint thread: SV_GroupIndex)
{
    int item_count = CountItems(items);
    int work_count = sums.lane_count * sums.tiles_per_lane;
    for (int work = int(group.x); work < work_count; work += sums.group_count)
        MultiplyTile<uint>(a, b, item_count, sums, work, thread);
}

[shader("compute")]
[numthreads(reduction_block_size, 1, 1)]
void MultiplyUint64Lanes(uniform LaneLayout a,
                         uniform LaneLayout b,
                         uniform ItemLimit items,
                         uniform LaneSums sums,
                         uint3 group: SV_GroupID,
                         uint thread: SV_GroupIndex)
{
    int item_count = CountItems(items);
    int work_count = sums.lane_count * sums.tiles_per_lane;
    for (int work = int(group.x); work < work_count; work += sums.group_count)
        MultiplyTile<uint64_t>(a, b, item_count, sums, work, thread);
}

[shader("compute")]
[numthreads(reduction_block_size, 1, 1)]
void MultiplyFloatLanes(uniform LaneLayout a,
                        uniform LaneLayout b,
                        uniform ItemLimit items,
                        uniform LaneSums sums,
                        uint3 group: SV_GroupID,
                        uint thread: SV_GroupIndex)
{
    int item_count = CountItems(items);
    int work_count = sums.lane_count * sums.tiles_per_lane;
    for (int work = int(group.x); work < work_count; work += sums.group_count)
        MultiplyTile<float>(a, b, item_count, sums, work, thread);
}

[shader("compute")]
[numthreads(reduction_block_size, 1, 1)]
void MultiplyDoubleLanes(uniform LaneLayout a,
                         uniform LaneLayout b,
                         uniform ItemLimit items,
                         uniform LaneSums sums,
                         uint3 group: SV_GroupID,
                         uint thread: SV_GroupIndex)
{
    int item_count = CountItems(items);
    int work_count = sums.lane_count * sums.tiles_per_lane;
    for (int work = int(group.x); work < work_count; work += sums.group_count)
        MultiplyTile<double>(a, b, item_count, sums, work, thread);
}
