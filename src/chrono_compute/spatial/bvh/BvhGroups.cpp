// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>

#include "BvhGroups_kernels.h"
#include "BvhGrowth_kernels.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/GpuZone.h"
#include "chrono_compute/runtime/device/MemoryReport.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/module/Launch.h"
#include "chrono_compute/runtime/utils/Select.h"
#include "chrono_compute/runtime/utils/Sort.h"
#include "chrono_compute/spatial/bvh/Bvh.h"
#include "chrono_compute/spatial/bvh/BvhState.h"
#include "chrono_compute/spatial/bvh/kernels/BvhLimits.h"

namespace chrono_compute {

void Bvh::RefitGroups(const Array<Bool>& mask, const Stream& stream)
{
    CHRONO_COMPUTE_PROFILE_GPU_ZONE("Bvh group refit", stream);
    const Array<uint32_t> marks = MarkGroups(mask, stream);
    Launch(RefitChosenNodes, m_state->item_count, {DescribeData(), mask, marks}, stream);
    ++m_state->revision;
}

void Bvh::RebuildGroups(const Array<Bool>& mask, const Stream& stream)
{
    const ScopedMemoryLabel label("bvh");
    RequireGroupMask(mask, stream);
    if (m_state->constructor != BvhConstructor::Lbvh)
        throw UnsupportedError(
            "Only a BVH built with the LBVH constructor can rebuild some groups, rebuild it whole "
            "with that constructor first"
        );

    CHRONO_COMPUTE_PROFILE_GPU_ZONE("Bvh group build", stream);
    LinkGroupsOnDevice(mask, stream);
    RefitGroups(mask, stream);
    StoreGrowthBaseline(mask, stream);
}

void Bvh::RequireGroupMask(const Array<Bool>& mask, const Stream& stream) const
{
    RequireSameDevice(stream.GetDevice(), GetDevice());
    RequireSameDevice(mask.GetDevice(), GetDevice());
    if (!m_state->group_count)
        throw ArgumentError("Updating some groups of a BVH needs a group_count");

    const size_t group_count = static_cast<size_t>(*m_state->group_count);
    if (mask.GetSize() != group_count)
        throw ArgumentError(
            "A mask needs one value for each of the {} groups of a BVH, not {}",
            group_count,
            mask.GetSize()
        );
}

void Bvh::LinkGroupsOnDevice(const Array<Bool>& mask, const Stream& stream)
{
    const BvhData bvh = DescribeData();
    if (bvh.item_count == 0)
        return;

    ReserveSortBuffers();
    const Array<uint64_t>& keys = *m_state->sort_keys;
    const Array<int32_t>& items = *m_state->sort_items;
    const Array<uint64_t> placed_keys = keys[ArraySlice{bvh.item_count, 2 * bvh.item_count}];

    const Array<int32_t> positions = Empty<int32_t>({bvh.item_count}, GetDevice());
    const Array<int32_t> count = Empty<int32_t>({1}, GetDevice());
    const Array<int32_t> flags = Empty<int32_t>({bvh.item_count}, GetDevice());
    Launch(FlagChosenPositions, bvh.item_count, {bvh, mask, flags}, stream);
    utils::SelectIndices(flags, positions, count, stream);
    const LaunchSize chosen_size = LimitLaunch(bvh.item_count, count);

    const int32_t group_count = *m_state->group_count;
    const Array<uint32_t> extents =
        Full<uint32_t>({bvh_group_extent_word_count * group_count}, ~0u, stream);
    const Array<int32_t> group_ends = Empty<int32_t>({2 * group_count}, GetDevice());
    Launch(BoundChosenGroups, chosen_size, {bvh, positions, count, extents, group_ends}, stream);

    const MortonLayout layout = ChooseMortonLayout(bvh);
    Launch(
        WriteChosenSortKeys,
        chosen_size,
        {bvh, positions, count, extents, layout.axis_bits, keys, items},
        stream
    );
    utils::RadixSortPairs(keys, items, count, stream, 0, layout.key_bits);

    Launch(
        PlaceChosenItems, chosen_size, {bvh, positions, count, keys, items, placed_keys}, stream
    );
    Launch(
        LinkChosenNodes,
        chosen_size,
        {bvh, positions, count, placed_keys, group_ends, *m_state->group_roots, m_state->leaf_size},
        stream
    );
}

Array<uint32_t> Bvh::MarkGroups(const Array<Bool>& mask, const Stream& stream) const
{
    RequireGroupMask(mask, stream);
    if (!m_state->group_marks)
        m_state->group_marks = Empty<uint32_t, 1>(m_state->nodes.GetShape(), GetDevice());

    Array<uint32_t> marks = *m_state->group_marks;
    marks.Zero(stream);
    Launch(MarkChosenPaths, m_state->item_count, {DescribeData(), mask, marks}, stream);
    return marks;
}

void Bvh::StoreGrowthBaseline(const Array<Bool>& mask, const Stream& stream)
{
    if (!m_state->growth)
        return;

    const BvhData bvh = DescribeData();
    const BvhGrowthBuffers& growth = *m_state->growth;
    Launch(SumNodeAreas, m_state->item_count, {bvh, growth.area_sums}, stream);
    Launch(
        StoreChosenBuiltAreas,
        mask.GetSize(),
        {bvh, mask, *m_state->group_roots, growth.area_sums, growth.built_areas},
        stream
    );
}

}  // namespace chrono_compute
