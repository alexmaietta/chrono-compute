// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/utils/kernels/ItemLimit.h"
#include "chrono_compute/runtime/utils/kernels/OrderedKey.slang"
#include "chrono_compute/runtime/utils/kernels/ReductionLanes.slang"

groupshared uint2 block_keys[reduction_block_size];
groupshared int block_items[reduction_block_size];

static const int no_item = -1;

ExtremeCandidate MakeCandidate(uint64_t key, int item)
{
    ExtremeCandidate candidate;
    candidate.key = key;
    candidate.item = item;
    candidate.padding = 0;
    return candidate;
}

ExtremeCandidate ChooseCandidate(ExtremeCandidate a, ExtremeCandidate b)
{
    if (a.item == no_item)
        return b;
    if (b.item == no_item)
        return a;

    bool prefers_b = b.key < a.key || (b.key == a.key && b.item < a.item);
    return prefers_b ? b : a;
}

ExtremeCandidate LoadBlockCandidate(uint slot)
{
    return MakeCandidate(bit_cast<uint64_t>(block_keys[slot]), block_items[slot]);
}

void StoreBlockCandidate(uint slot, ExtremeCandidate candidate)
{
    block_keys[slot] = bit_cast<uint2>(candidate.key);
    block_items[slot] = candidate.item;
}

ExtremeCandidate ChooseInBlock(uint thread, ExtremeCandidate candidate)
{
    StoreBlockCandidate(thread, candidate);
    for (uint width = reduction_block_size / 2; width > 0; width /= 2)
    {
        GroupMemoryBarrierWithGroupSync();
        if (thread < width)
        {
            ExtremeCandidate other = LoadBlockCandidate(thread + width);
            StoreBlockCandidate(thread, ChooseCandidate(LoadBlockCandidate(thread), other));
        }
    }
    GroupMemoryBarrierWithGroupSync();

    ExtremeCandidate chosen = LoadBlockCandidate(0);
    GroupMemoryBarrierWithGroupSync();
    return chosen;
}

[shader("compute")]
[numthreads(reduction_block_size, 1, 1)]
void FindTileExtremes(uniform LaneLayout values,
                      uniform ItemLimit items,
                      uniform ExtremeFormat format,
                      uniform LaneSums chosen,
                      uint3 group: SV_GroupID,
                      uint thread: SV_GroupIndex)
{
    int item_count = CountItems(items);
    int work_count = chosen.lane_count * chosen.tiles_per_lane;
    for (int work = int(group.x); work < work_count; work += chosen.group_count)
    {
        int tile = work % chosen.tiles_per_lane;
        uint64_t lane = LocateLane(values, work / chosen.tiles_per_lane);

        ExtremeCandidate candidate = MakeCandidate(0, no_item);
        for (int step = 0; step < reduction_items_per_thread; ++step)
        {
            int item = FindItem(tile, step, thread);
            if (item < item_count)
                candidate = ChooseCandidate(
                    candidate, MakeCandidate(format.MakeKey(format.LoadBits(LocateItem(values, lane, item))), item));
        }

        ExtremeCandidate best = ChooseInBlock(thread, candidate);
        if (thread == 0)
            Ptr<ExtremeCandidate>(chosen.address)[work] = best;
    }
}

[shader("compute")]
[numthreads(reduction_block_size, 1, 1)]
void MergeTileExtremes(uniform LaneSums partials,
                       uniform LaneSums chosen,
                       uint3 group: SV_GroupID,
                       uint thread: SV_GroupIndex)
{
    int work_count = chosen.lane_count * chosen.tiles_per_lane;
    for (int work = int(group.x); work < work_count; work += chosen.group_count)
    {
        int first = work / chosen.tiles_per_lane * partials.tiles_per_lane;
        ExtremeCandidate candidate = MakeCandidate(0, no_item);
        for (int step = 0; step < reduction_items_per_thread; ++step)
        {
            int item = FindItem(work % chosen.tiles_per_lane, step, thread);
            if (item < partials.tiles_per_lane)
                candidate = ChooseCandidate(
                    candidate, Ptr<ExtremeCandidate>(partials.address)[first + item]);
        }

        ExtremeCandidate best = ChooseInBlock(thread, candidate);
        if (thread == 0)
            Ptr<ExtremeCandidate>(chosen.address)[work] = best;
    }
}

uint64_t GetEmptyExtreme(ExtremeFormat format)
{
    static const uint64_t float_infinity_bits = 0x7F800000;
    static const uint64_t double_infinity_bits = 0x7FF0000000000000;
    if (format.key_kind != SortKeyKind::Float)
        return format.RestoreBits(format.GetMask());

    uint64_t infinity = format.bit_count == 32 ? float_infinity_bits : double_infinity_bits;
    return format.seeks_largest != 0 ? infinity | format.GetSign() : infinity;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void WriteExtremeValues(uniform Ptr<ExtremeCandidate> chosen,
                        uniform uint64_t targets,
                        uniform ExtremeFormat format,
                        uniform int lane_count,
                        uniform int thread_count,
                        uint3 thread: SV_DispatchThreadID)
{
    static const int bits_per_byte = 8;
    for (int lane = int(thread.x); lane < lane_count; lane += thread_count)
    {
        ExtremeCandidate best = chosen[lane];
        uint64_t bits = best.item == no_item ? GetEmptyExtreme(format) : format.RestoreBits(best.key);
        format.StoreBits(targets + uint64_t(lane) * uint64_t(format.bit_count / bits_per_byte), bits);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void WriteExtremeItems(uniform Ptr<ExtremeCandidate> chosen,
                       uniform Ptr<int> targets,
                       uniform int lane_count,
                       uniform int thread_count,
                       uint3 thread: SV_DispatchThreadID)
{
    for (int lane = int(thread.x); lane < lane_count; lane += thread_count)
        targets[lane] = chosen[lane].item;
}
