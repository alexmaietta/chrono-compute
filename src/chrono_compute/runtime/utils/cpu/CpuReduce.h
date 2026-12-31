// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "chrono_compute/runtime/backends/cpu/CpuPool.h"
#include "chrono_compute/runtime/utils/cpu/CpuItems.h"
#include "chrono_compute/runtime/utils/kernels/ReductionLanes.h"

namespace chrono_compute::utils {

inline int64_t CountOuterLanes(const LaneLayout& layout)
{
    int64_t count = 1;
    for (const int32_t extent : layout.outer_shape)
        count *= extent;
    return count;
}

inline uint64_t LocateOuterLane(const LaneLayout& layout, int64_t outer)
{
    uint64_t address = layout.address;
    for (int32_t axis = reduction_outer_dimension_count - 1; axis >= 0; --axis)
    {
        const int64_t extent = layout.outer_shape[axis];
        address += static_cast<uint64_t>(outer % extent * layout.outer_strides[axis]);
        outer /= extent;
    }
    return address;
}

template <typename T>
T SumLane(const LaneLayout& layout, uint64_t lane, int64_t begin, int64_t end)
{
    if (layout.item_stride == sizeof(T))
    {
        const PackedItems<T> items(lane);
        return SumItems<T>(begin, end, [&](int64_t index) { return items[index]; });
    }
    const StridedItems<T> items(lane, layout.item_stride);
    return SumItems<T>(begin, end, [&](int64_t index) { return items[index]; });
}

template <typename T, typename ReduceTile>
void ReduceTiles(
    CpuPool& pool,
    int64_t outer_count,
    int64_t lanes_per_outer,
    int64_t item_count,
    uint64_t target,
    const ReduceTile& reduce_tile
)
{
    constexpr int64_t chunk_items = 16384;
    constexpr int64_t largest_chunk_count = 256;
    const int64_t tile_count = (item_count - 1) / reduction_tile_size + 1;
    const int64_t tile_items =
        std::clamp<int64_t>(item_count, 1, reduction_tile_size) * lanes_per_outer;

    T* const totals = reinterpret_cast<T*>(target);
    std::vector<T> partials;
    if (tile_count > 1)
        partials.resize(static_cast<size_t>(outer_count * tile_count * lanes_per_outer));
    T* const tile_sums = tile_count > 1 ? partials.data() : totals;

    const CpuChunkLimits limits = {
        std::max<int64_t>(chunk_items / tile_items, 1), largest_chunk_count
    };
    const CpuChunks chunks(pool, outer_count * tile_count, limits);
    chunks.ForEach([&](int64_t, int64_t first, int64_t last) {
        for (int64_t work = first; work < last; ++work)
        {
            const int64_t begin = work % tile_count * reduction_tile_size;
            const int64_t end = std::min(begin + reduction_tile_size, item_count);
            reduce_tile(work / tile_count, begin, end, tile_sums + work * lanes_per_outer);
        }
    });
    if (tile_count == 1)
        return;

    for (int64_t lane = 0; lane < outer_count * lanes_per_outer; ++lane)
    {
        const T* const first = tile_sums + lane / lanes_per_outer * tile_count * lanes_per_outer +
                               lane % lanes_per_outer;
        totals[lane] =
            SumItems<T>(0, tile_count, [&](int64_t tile) { return first[tile * lanes_per_outer]; });
    }
}

template <typename T>
void SumOnPool(CpuPool& pool, const LaneLayout& values, uint64_t target)
{
    const auto sum_tile = [&](int64_t outer, int64_t begin, int64_t end, T* sums) {
        const uint64_t lane = LocateOuterLane(values, outer);
        for (int32_t component = 0; component < values.component_count; ++component)
        {
            const uint64_t offset = static_cast<uint64_t>(component) * values.component_stride;
            sums[component] = SumLane<T>(values, lane + offset, begin, end);
        }
    };
    ReduceTiles<T>(
        pool, CountOuterLanes(values), values.component_count, values.item_count, target, sum_tile
    );
}

template <typename T, typename Items>
T MultiplyItems(const Items& a, const Items& b, int64_t begin, int64_t end)
{
    return SumItems<T>(begin, end, [&](int64_t index) { return a[index] * b[index]; });
}

template <typename T>
void MultiplyOnPool(CpuPool& pool, const LaneLayout& a, const LaneLayout& b, uint64_t target)
{
    const bool is_packed = a.item_stride == sizeof(T) && b.item_stride == sizeof(T);
    const auto multiply_tile = [&](int64_t outer, int64_t begin, int64_t end, T* sum) {
        const uint64_t a_lane = LocateOuterLane(a, outer);
        const uint64_t b_lane = LocateOuterLane(b, outer);

        T total = {};
        for (int32_t component = 0; component < a.component_count; ++component)
        {
            const uint64_t a_items = a_lane + static_cast<uint64_t>(component) * a.component_stride;
            const uint64_t b_items = b_lane + static_cast<uint64_t>(component) * b.component_stride;
            if (is_packed)
                total +=
                    MultiplyItems<T>(PackedItems<T>(a_items), PackedItems<T>(b_items), begin, end);
            else
                total += MultiplyItems<T>(
                    StridedItems<T>(a_items, a.item_stride),
                    StridedItems<T>(b_items, b.item_stride),
                    begin,
                    end
                );
        }
        *sum = total;
    };
    ReduceTiles<T>(pool, CountOuterLanes(a), 1, a.item_count, target, multiply_tile);
}

}  // namespace chrono_compute::utils
