// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/spatial/bvh/Bvh.h"

#include <algorithm>
#include <utility>

#include "BvhBuild_kernels.h"
#include "BvhGrowth_kernels.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/GpuZone.h"
#include "chrono_compute/runtime/device/MemoryReport.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/utils/Sort.h"
#include "chrono_compute/spatial/bvh/BvhState.h"
#include "chrono_compute/spatial/bvh/BvhTopology.h"
#include "chrono_compute/spatial/bvh/kernels/BvhLimits.h"

namespace chrono_compute {

namespace {

constexpr const char* memory_label = "bvh";

int32_t CountItems(const Array<Vec3>& lowers)
{
    return static_cast<int32_t>(lowers.GetSize());
}

int32_t CountNodes(const Array<Vec3>& lowers)
{
    return std::max(2 * CountItems(lowers) - 1, 0);
}

int32_t CountInnerNodes(const Array<Vec3>& lowers)
{
    return std::max(CountItems(lowers) - 1, 0);
}

int32_t CountSignificantBits(uint32_t value)
{
    int32_t bits = 0;
    for (; value != 0; value >>= 1)
        ++bits;
    return bits;
}

void RequireValidInput(
    const Array<Vec3>& lowers,
    const Array<Vec3>& uppers,
    const std::optional<Array<int32_t>>& groups,
    int32_t leaf_size
)
{
    if (uppers.GetSize() != lowers.GetSize())
        throw ArgumentError(
            "A BVH needs as many upper bounds as its {} lower bounds, not {}",
            lowers.GetSize(),
            uppers.GetSize()
        );
    if (groups && groups->GetSize() != lowers.GetSize())
        throw ArgumentError(
            "A BVH needs one group for each of its {} bounds, not {}",
            lowers.GetSize(),
            groups->GetSize()
        );
    if (leaf_size < 1)
        throw ArgumentError("A BVH leaf holds at least one item, not {}", leaf_size);

    const bool is_contiguous =
        lowers.IsContiguous() && uppers.IsContiguous() && (!groups || groups->IsContiguous());
    if (!is_contiguous)
        throw ArgumentError("A BVH needs contiguous bounds and groups");
}

void RequireValidGroupCount(const BvhOptions& options)
{
    const bool has_groups = options.groups.has_value();
    if (options.group_count && !has_groups)
        throw ArgumentError("A BVH with a group_count needs groups");
    if (options.group_count && *options.group_count < 0)
        throw ArgumentError("A BVH cannot have {} groups", *options.group_count);
    if (options.track_growth && has_groups && !options.group_count)
        throw ArgumentError("Tracking the growth of a BVH with groups needs a group_count");
}

void SortAlongCurve(
    const BvhData& bvh,
    const Array<uint64_t>& keys,
    const Array<int32_t>& items,
    const Stream& stream
)
{
    const Array<uint32_t> packed_extent = Full<uint32_t>({bvh_extent_word_count}, ~0u, stream);
    Launch(FindBuildExtent, bvh.item_count, {bvh, packed_extent}, stream);

    const MortonLayout layout = ChooseMortonLayout(bvh);
    Launch(
        WriteSortKeys, bvh.item_count, {bvh, packed_extent, layout.axis_bits, keys, items}, stream
    );
    utils::RadixSortPairs(keys, items, bvh.item_count, stream, 0, layout.key_bits);
}

}  // namespace

MortonLayout ChooseMortonLayout(const BvhData& bvh)
{
    constexpr int32_t fewest_axis_bits = 10;
    constexpr int32_t extra_axis_bits = 4;
    constexpr int32_t most_group_bits = 32;

    const int32_t index_bits = CountSignificantBits(static_cast<uint32_t>(bvh.item_count - 1));
    const int32_t free_bits = bvh_deepest_level - index_bits;
    const int32_t separating_axis_bits = (index_bits + 2) / 3;
    const int32_t axis_bits = std::min(
        {std::max(separating_axis_bits + extra_axis_bits, fewest_axis_bits),
         bvh_most_axis_bits,
         free_bits / 3}
    );

    const bool has_groups = bvh.groups.address != 0;
    const int32_t key_bits =
        has_groups ? std::min(free_bits, 3 * axis_bits + most_group_bits) : 3 * axis_bits;
    return {axis_bits, key_bits};
}

Bvh::Bvh(Array<Vec3> lowers, Array<Vec3> uppers, const Stream& stream, BvhOptions options)
    : Bvh(ScopedMemoryLabel(memory_label),
          std::move(lowers),
          std::move(uppers),
          stream,
          std::move(options))
{
}

Bvh::Bvh(
    const ScopedMemoryLabel&,
    Array<Vec3> lowers,
    Array<Vec3> uppers,
    const Stream& stream,
    BvhOptions options
)
{
    const Device device = lowers.GetDevice();
    RequireSameDevice(stream.GetDevice(), device);
    RequireValidInput(lowers, uppers, options.groups, options.leaf_size);
    RequireValidGroupCount(options);

    m_state = std::make_shared<State>(State{
        lowers,
        uppers,
        options.groups,
        options.leaf_size,
        CountItems(lowers),
        options.group_count,
        options.constructor,
        Empty<BvhNode>({CountNodes(lowers)}, device),
        Empty<int32_t>({CountNodes(lowers)}, device),
        Zeros<uint32_t>({CountInnerNodes(lowers)}, stream),
        Empty<int32_t>({CountItems(lowers)}, device),
        Empty<BvhData>({1}, device),
    });
    m_state->data.Assign({DescribeData()}, stream);
    ReserveGroupBuffers(options.track_growth);
    Rebuild(stream);
}

uint64_t Bvh::GetId() const
{
    return m_state->data.GetPtr().address;
}

Bvh::operator DevicePointer<BvhData>() const
{
    return m_state->data.GetPtr();
}

const Device& Bvh::GetDevice() const
{
    return m_state->lowers.GetDevice();
}

const Array<Vec3>& Bvh::GetLowers() const
{
    return m_state->lowers;
}

const Array<Vec3>& Bvh::GetUppers() const
{
    return m_state->uppers;
}

const std::optional<Array<int32_t>>& Bvh::GetGroups() const
{
    return m_state->groups;
}

std::optional<int32_t> Bvh::GetGroupCount() const
{
    return m_state->group_count;
}

const std::optional<Array<int32_t>>& Bvh::GetGroupRoots() const
{
    return m_state->group_roots;
}

bool Bvh::TracksGrowth() const
{
    return m_state->growth.has_value();
}

BvhConstructor Bvh::GetConstructor() const
{
    return m_state->constructor;
}

uint64_t Bvh::GetRevision() const
{
    return m_state->revision;
}

StructureContents Bvh::ListContents() const
{
    return {{}, {GetRevision()}};
}

void Bvh::Refit(const Stream& stream)
{
    RequireSameDevice(stream.GetDevice(), GetDevice());

    CHRONO_COMPUTE_PROFILE_GPU_ZONE("Bvh refit", stream);
    Launch(RefitNodes, m_state->lowers.GetSize(), {DescribeData()}, stream);
    ++m_state->revision;
}

void Bvh::Rebuild(const Stream& stream, const std::optional<BvhConstructor>& constructor)
{
    const ScopedMemoryLabel label(memory_label);
    RequireSameDevice(stream.GetDevice(), GetDevice());

    CHRONO_COMPUTE_PROFILE_GPU_ZONE("Bvh build", stream);
    const BvhConstructor chosen = constructor.value_or(m_state->constructor);
    if (chosen == BvhConstructor::Lbvh)
        LinkOnDevice(stream);
    else
        LinkOnHost(chosen, stream);
    m_state->constructor = chosen;

    Refit(stream);
    FindGroupRoots(stream);
    StoreGrowthBaseline(stream);
}

void Bvh::MeasureGrowth(const Array<float>& growth, const Stream& stream) const
{
    RequireSameDevice(stream.GetDevice(), GetDevice());
    RequireSameDevice(growth.GetDevice(), GetDevice());
    if (!m_state->growth)
        throw ArgumentError("Measuring the growth of a BVH needs track_growth");
    if (growth.GetSize() != m_state->group_roots->GetSize())
        throw ArgumentError(
            "The growth of a BVH needs one value for each of its {} groups, not {}",
            m_state->group_roots->GetSize(),
            growth.GetSize()
        );

    CHRONO_COMPUTE_PROFILE_GPU_ZONE("Bvh growth", stream);
    const BvhData bvh = DescribeData();
    Launch(SumNodeAreas, m_state->item_count, {bvh, m_state->growth->area_sums}, stream);
    Launch(
        CompareWithBuiltAreas,
        growth.GetSize(),
        {bvh,
         *m_state->group_roots,
         m_state->growth->area_sums,
         m_state->growth->built_areas,
         growth},
        stream
    );
}

BvhData Bvh::DescribeData() const
{
    const bool has_internal_nodes = m_state->item_count > 1;
    const bool holds_item_bounds = m_state->lowers.GetSize() > 0;

    BvhData bvh = {};
    bvh.nodes = m_state->nodes.GetPtr();
    bvh.parents = m_state->parents.GetPtr();
    bvh.visits = m_state->visits.GetPtr();
    bvh.primitives = m_state->primitives.GetPtr();
    if (holds_item_bounds)
    {
        bvh.lowers = m_state->lowers.GetPtr();
        bvh.uppers = m_state->uppers.GetPtr();
    }
    if (m_state->groups)
        bvh.groups = m_state->groups->GetPtr();
    bvh.item_count = m_state->item_count;
    bvh.root = has_internal_nodes ? m_state->item_count : 0;
    return bvh;
}

void Bvh::ReleaseRefitData(const Stream& stream)
{
    const Device device = GetDevice();
    m_state->lowers = Empty<Vec3>({0}, device);
    m_state->uppers = Empty<Vec3>({0}, device);
    m_state->visits = Empty<uint32_t>({0}, device);
    m_state->sort_keys.reset();
    m_state->sort_items.reset();

    const bool finds_groups_through_parents = m_state->groups.has_value();
    if (!finds_groups_through_parents)
        m_state->parents = Empty<int32_t>({0}, device);
    m_state->data.Assign({DescribeData()}, stream);
}

void Bvh::LinkOnDevice(const Stream& stream)
{
    const BvhData bvh = DescribeData();
    if (bvh.item_count == 0)
        return;

    ReserveSortBuffers();
    {
        CHRONO_COMPUTE_PROFILE_GPU_ZONE("Bvh sort", stream);
        SortAlongCurve(bvh, *m_state->sort_keys, *m_state->sort_items, stream);
    }

    CHRONO_COMPUTE_PROFILE_GPU_ZONE("Bvh link", stream);
    Copy(m_state->primitives, *m_state->sort_items, stream, 0, 0, m_state->primitives.GetSize());
    Launch(LinkNodes, bvh.item_count, {*m_state->sort_keys, bvh, m_state->leaf_size}, stream);
}

void Bvh::ReserveSortBuffers()
{
    if (m_state->sort_keys)
        return;

    const int32_t sort_capacity = 2 * CountItems(m_state->lowers);
    m_state->sort_keys = Empty<uint64_t>({sort_capacity}, GetDevice());
    m_state->sort_items = Empty<int32_t>({sort_capacity}, GetDevice());
}

void Bvh::LinkOnHost(BvhConstructor constructor, const Stream& stream)
{
    CHRONO_COMPUTE_PROFILE_GPU_ZONE("Bvh link on host", stream);
    BvhTopologyInput input = {
        m_state->lowers.List(stream),
        m_state->uppers.List(stream),
        {},
        constructor,
        m_state->leaf_size
    };
    if (m_state->groups)
        input.groups = m_state->groups->List(stream);

    const BvhTopology topology = BuildBvhTopology(input);
    m_state->nodes.Assign(topology.nodes, stream);
    m_state->parents.Assign(topology.parents, stream);
    m_state->primitives.Assign(topology.primitives, stream);
}

void Bvh::ReserveGroupBuffers(bool track_growth)
{
    const bool lists_groups = m_state->group_count.has_value() || track_growth;
    if (!lists_groups)
        return;

    const int32_t group_count = m_state->group_count.value_or(1);
    m_state->group_roots = Empty<int32_t>({group_count}, GetDevice());
    if (track_growth)
        m_state->growth = BvhGrowthBuffers{
            Empty<float>({CountNodes(m_state->lowers)}, GetDevice()),
            Empty<Vec2>({group_count}, GetDevice())
        };
}

void Bvh::FindGroupRoots(const Stream& stream)
{
    if (!m_state->group_roots)
        return;

    const int32_t group_count = static_cast<int32_t>(m_state->group_roots->GetSize());
    Launch(ListGroupRoots, group_count, {GetId(), *m_state->group_roots}, stream);
}

void Bvh::StoreGrowthBaseline(const Stream& stream)
{
    if (!m_state->growth)
        return;

    CHRONO_COMPUTE_PROFILE_GPU_ZONE("Bvh growth", stream);
    const BvhData bvh = DescribeData();
    const int32_t group_count = static_cast<int32_t>(m_state->group_roots->GetSize());
    Launch(SumNodeAreas, m_state->item_count, {bvh, m_state->growth->area_sums}, stream);
    Launch(
        StoreBuiltAreas,
        group_count,
        {bvh, *m_state->group_roots, m_state->growth->area_sums, m_state->growth->built_areas},
        stream
    );
}

}  // namespace chrono_compute
