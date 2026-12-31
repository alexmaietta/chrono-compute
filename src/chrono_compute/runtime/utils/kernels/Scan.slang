// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/utils/kernels/PackedValue.slang"
#include "chrono_compute/runtime/utils/kernels/ScanTile.h"

groupshared uint2 partial_sums[scan_block_size];

void AccumulatePartialSums<T : __BuiltinArithmeticType>(uint thread, T value)
    where T : IPackedValue
{
    partial_sums[thread] = value.Pack();

    for (uint width = 1; width < scan_block_size; width *= 2)
    {
        GroupMemoryBarrierWithGroupSync();
        bool is_upper_half = (thread & width) != 0;
        if (is_upper_half)
        {
            uint lower_half_end = (thread & ~(width - 1)) - 1;
            T sum = T.Unpack(partial_sums[lower_half_end]) + T.Unpack(partial_sums[thread]);
            partial_sums[thread] = sum.Pack();
        }
    }
    GroupMemoryBarrierWithGroupSync();
}

struct ThreadItems
{
    int begin;
    int end;

    __init(int tile, uint thread, int item_count)
    {
        int first = tile * scan_tile_size + int(thread) * scan_items_per_thread;
        begin = min(first, item_count);
        end = min(first + scan_items_per_thread, item_count);
    }
}

T SumItems<T : __BuiltinArithmeticType>(ArrayView<T> values, ThreadItems items)
{
    T sum = T(0);
    for (int item = items.begin; item < items.end; ++item)
        sum = sum + values[item];
    return sum;
}

void ReduceTile<T : __BuiltinArithmeticType>(ArrayView<T> values,
                                            ArrayView<T> tile_sums,
                                            int tile,
                                            uint thread)
    where T : IPackedValue
{
    ThreadItems items = ThreadItems(tile, thread, values.shape[0]);
    AccumulatePartialSums(thread, SumItems(values, items));

    if (thread == 0)
        tile_sums[tile] = T.Unpack(partial_sums[scan_block_size - 1]);
}

void ScanTile<T : __BuiltinArithmeticType>(ArrayView<T> source,
                                          ArrayView<T> target,
                                          ArrayView<T> tile_offsets,
                                          bool inclusive,
                                          int tile,
                                          uint thread)
    where T : IPackedValue
{
    ThreadItems items = ThreadItems(tile, thread, source.shape[0]);
    AccumulatePartialSums(thread, SumItems(source, items));

    T sum = tile_offsets[tile];
    if (thread > 0)
        sum = sum + T.Unpack(partial_sums[thread - 1]);

    for (int item = items.begin; item < items.end; ++item)
    {
        T next_sum = sum + source[item];
        target[item] = inclusive ? next_sum : sum;
        sum = next_sum;
    }
}

[shader("compute")]
[numthreads(scan_block_size, 1, 1)]
void ReduceUintTiles(uniform ArrayView<uint32_t> values,
                     uniform ArrayView<uint32_t> tile_sums,
                     uint3 group: SV_GroupID,
                     uint thread: SV_GroupIndex)
{
    ReduceTile(values, tile_sums, int(group.x), thread);
}

[shader("compute")]
[numthreads(scan_block_size, 1, 1)]
void ReduceUint64Tiles(uniform ArrayView<uint64_t> values,
                       uniform ArrayView<uint64_t> tile_sums,
                       uint3 group: SV_GroupID,
                       uint thread: SV_GroupIndex)
{
    ReduceTile(values, tile_sums, int(group.x), thread);
}

[shader("compute")]
[numthreads(scan_block_size, 1, 1)]
void ReduceFloatTiles(uniform ArrayView<float> values,
                      uniform ArrayView<float> tile_sums,
                      uint3 group: SV_GroupID,
                      uint thread: SV_GroupIndex)
{
    ReduceTile(values, tile_sums, int(group.x), thread);
}

[shader("compute")]
[numthreads(scan_block_size, 1, 1)]
void ReduceDoubleTiles(uniform ArrayView<double> values,
                       uniform ArrayView<double> tile_sums,
                       uint3 group: SV_GroupID,
                       uint thread: SV_GroupIndex)
{
    ReduceTile(values, tile_sums, int(group.x), thread);
}

[shader("compute")]
[numthreads(scan_block_size, 1, 1)]
void ScanUintTiles(uniform ArrayView<uint32_t> source,
                   uniform ArrayView<uint32_t> target,
                   uniform ArrayView<uint32_t> tile_offsets,
                   uniform int inclusive,
                   uint3 group: SV_GroupID,
                   uint thread: SV_GroupIndex)
{
    ScanTile(source, target, tile_offsets, inclusive != 0, int(group.x), thread);
}

[shader("compute")]
[numthreads(scan_block_size, 1, 1)]
void ScanUint64Tiles(uniform ArrayView<uint64_t> source,
                     uniform ArrayView<uint64_t> target,
                     uniform ArrayView<uint64_t> tile_offsets,
                     uniform int inclusive,
                     uint3 group: SV_GroupID,
                     uint thread: SV_GroupIndex)
{
    ScanTile(source, target, tile_offsets, inclusive != 0, int(group.x), thread);
}

[shader("compute")]
[numthreads(scan_block_size, 1, 1)]
void ScanFloatTiles(uniform ArrayView<float> source,
                    uniform ArrayView<float> target,
                    uniform ArrayView<float> tile_offsets,
                    uniform int inclusive,
                    uint3 group: SV_GroupID,
                    uint thread: SV_GroupIndex)
{
    ScanTile(source, target, tile_offsets, inclusive != 0, int(group.x), thread);
}

[shader("compute")]
[numthreads(scan_block_size, 1, 1)]
void ScanDoubleTiles(uniform ArrayView<double> source,
                     uniform ArrayView<double> target,
                     uniform ArrayView<double> tile_offsets,
                     uniform int inclusive,
                     uint3 group: SV_GroupID,
                     uint thread: SV_GroupIndex)
{
    ScanTile(source, target, tile_offsets, inclusive != 0, int(group.x), thread);
}
