// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/utils/kernels/ReductionLanes.h"

namespace chrono_compute::utils {

struct Reduction {
    AnyArray values;
    int32_t axis;
    int32_t count;
};

struct ReducedItems {
    std::optional<int32_t> axis;
    int32_t count;
};

class StagedOutput {
  public:
    explicit StagedOutput(const AnyArray& out)
        : m_out(out)
    {
        if (!out.IsContiguous())
            m_staged = EmptyLike(out);
    }

    uint64_t GetTarget() const
    {
        return m_staged ? m_staged->GetPtr() : m_out.GetPtr();
    }

    void Finish(const Stream& stream) const
    {
        if (m_staged)
            Copy(m_out, *m_staged, stream);
    }

  private:
    AnyArray m_out;
    std::optional<AnyArray> m_staged;
};

std::vector<int32_t> DescribeReducedShape(const AnyArray& values, std::optional<int32_t> axis);
ReducedItems ResolveItems(const AnyArray& values, std::optional<int32_t> axis);
Reduction DescribeReduction(
    const AnyArray& values,
    const ReducedItems& items,
    const Stream& stream
);
void RequireOutput(const AnyArray& out, const DataType& dtype, const std::vector<int32_t>& shape);
LaneLayout DescribeSingleLane(uint64_t address);
LaneLayout DescribeLanes(const Reduction& reduction);
int32_t CountOuter(const LaneLayout& layout);
int32_t CountTiles(int32_t item_count);

template <typename T>
struct PartialSums {
    std::optional<Array<T>> storage;
    LaneSums sums;
};

template <typename T>
PartialSums<T> CreatePartialSums(
    uint64_t target,
    int32_t lane_count,
    int32_t tiles_per_lane,
    const Device& device
)
{
    std::optional<Array<T>> storage;
    if (tiles_per_lane > 1)
        storage = Empty<T>({lane_count * tiles_per_lane}, device);

    const uint64_t address = storage ? storage->GetPtr().address : target;
    const int32_t work_count = lane_count * tiles_per_lane;
    const int32_t group_count = std::min(work_count, static_cast<int32_t>(portable_group_count));
    return {std::move(storage), {address, lane_count, tiles_per_lane, group_count}};
}

template <typename Parameters>
void LaunchLanes(
    const TypedKernel<Parameters>& kernel,
    const Parameters& parameters,
    const LaneSums& sums,
    const Stream& stream
)
{
    const uint32_t thread_count = static_cast<uint32_t>(sums.group_count * reduction_block_size);
    Launch(kernel, {thread_count, 1, 1}, parameters, stream);
}

template <typename T, typename LaunchFirstPass, typename LaunchNextPass>
void ReduceLanes(
    int32_t lane_count,
    int32_t item_count,
    uint64_t target,
    const LaunchFirstPass& launch_first_pass,
    const LaunchNextPass& launch_next_pass,
    const Stream& stream
)
{
    const Device& device = stream.GetDevice();
    PartialSums<T> partials =
        CreatePartialSums<T>(target, lane_count, CountTiles(item_count), device);
    launch_first_pass(partials.sums);

    while (partials.sums.tiles_per_lane > 1)
    {
        const int32_t tiles = CountTiles(partials.sums.tiles_per_lane);
        PartialSums<T> next = CreatePartialSums<T>(target, lane_count, tiles, device);
        launch_next_pass(partials.sums, next.sums);
        partials = std::move(next);
    }
}

}  // namespace chrono_compute::utils
