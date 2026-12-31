// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/spatial/volume/VolumeBuild.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <variant>
#include <vector>

#include "VolumeBuild_kernels.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/utils/RunLength.h"
#include "chrono_compute/runtime/utils/Scan.h"
#include "chrono_compute/runtime/utils/Sort.h"
#include "nanovdb/PNanoVDB.h"

namespace chrono_compute {

namespace {

constexpr uint32_t upper_table_count = 32768;
constexpr uint32_t lower_table_count = 4096;

struct KeyArrays {
    Array<uint64_t> uppers;
    Array<uint64_t> lowers;
    Array<uint64_t> leaves;
    Array<uint64_t> voxels;
    Array<int32_t> counts;

    VolumeKeys Describe() const
    {
        return {
            leaves.GetPtr(), lowers.GetPtr(), uppers.GetPtr(), voxels.GetPtr(), counts.GetPtr()
        };
    }
};

uint32_t CountThreads(uint64_t work_count)
{
    constexpr uint64_t block_size = 256;
    return static_cast<uint32_t>(std::min(work_count, uint64_t{portable_group_count} * block_size));
}

AnyArray SelectCount(const Array<int32_t>& counts, uint32_t slot)
{
    const int32_t first = static_cast<int32_t>(slot);
    return AnyArray(counts)[{ArraySlice{first, first + 1}}];
}

VolumePoints DescribePoints(const VolumeBuildPoints& points)
{
    VolumePoints described = {};
    described.coords = points.coords.GetPtr();
    described.count = static_cast<int32_t>(points.coords.GetSize());
    if (points.mask)
    {
        described.mask = points.mask->GetPtr();
        described.mask_count = static_cast<int32_t>(points.mask->GetSize());
    }
    return described;
}

KeyArrays SortVolumeKeys(
    const VolumeBuildPoints& points,
    uint32_t grid_type,
    const VolumeCapacity& capacity,
    const Stream& stream
)
{
    const VolumePoints described = DescribePoints(points);
    const int32_t count = described.count;
    const int32_t thread_count = static_cast<int32_t>(CountThreads(static_cast<uint64_t>(count)));
    const LaunchSize threads = thread_count;
    const Device& device = stream.GetDevice();

    const Array<uint64_t> sort_keys = Empty<uint64_t>({2 * count}, device);
    const Array<int32_t> sort_values = Empty<int32_t>({2 * count}, device);
    const Array<int32_t> run_lengths = Empty<int32_t>({count}, device);

    const int32_t voxel_key_count = ListsActiveVoxels(grid_type) ? count : 1;
    KeyArrays keys = {
        Empty<uint64_t>({count}, device),
        Empty<uint64_t>({count}, device),
        Empty<uint64_t>({count}, device),
        Empty<uint64_t>({voxel_key_count}, device),
        Zeros<int32_t>({static_cast<int32_t>(volume_count_slots)}, stream)
    };

    Launch(EmitUpperKeys, threads, {described, thread_count, sort_keys.GetPtr()}, stream);
    utils::RadixSortPairs(sort_keys, sort_values, count, stream);
    utils::RunlengthEncode(
        sort_keys,
        keys.uppers,
        run_lengths,
        SelectCount(keys.counts, volume_upper_count_slot),
        stream,
        count
    );

    Launch(
        EmitHierarchyKeys,
        threads,
        {described, thread_count, keys.Describe(), points.status.GetPtr(), sort_keys.GetPtr()},
        stream
    );
    utils::RadixSortPairs(sort_keys, sort_values, count, stream);
    if (ListsActiveVoxels(grid_type))
        utils::RunlengthEncode(
            sort_keys,
            keys.voxels,
            run_lengths,
            SelectCount(keys.counts, volume_voxel_count_slot),
            stream,
            count
        );

    constexpr uint32_t leaf_shift = 9;
    constexpr uint32_t lower_shift = 21;
    const Array<uint64_t> parent_keys = Empty<uint64_t>({count}, device);
    const auto encode_parents = [&](uint32_t shift, const Array<uint64_t>& parents, uint32_t slot) {
        Launch(
            ShiftKeys,
            threads,
            {sort_keys.GetPtr(), parent_keys.GetPtr(), count, thread_count, shift},
            stream
        );
        utils::RunlengthEncode(
            parent_keys, parents, run_lengths, SelectCount(keys.counts, slot), stream, count
        );
    };
    encode_parents(leaf_shift, keys.leaves, volume_leaf_count_slot);
    encode_parents(lower_shift, keys.lowers, volume_lower_count_slot);

    Launch(
        FinishCounts,
        {1, 1, 1},
        {keys.Describe(), capacity, grid_type, points.status.GetPtr()},
        stream
    );
    return keys;
}

VolumeCapacity ReadNodeCounts(const KeyArrays& keys, uint32_t grid_type, const Stream& stream)
{
    const std::vector<int32_t> counts = keys.counts.List(stream);

    VolumeCapacity nodes = {};
    nodes.leaves = static_cast<uint32_t>(counts[volume_leaf_count_slot]);
    nodes.lowers = static_cast<uint32_t>(counts[volume_lower_count_slot]);
    nodes.uppers = static_cast<uint32_t>(counts[volume_upper_count_slot]);
    if (ListsActiveVoxels(grid_type))
        nodes.voxels = static_cast<uint32_t>(counts[volume_voxel_count_slot]);
    return nodes;
}

VolumeBuildData DescribeBuild(
    const Array<uint8_t>& grid,
    const GridLayout& layout,
    const KeyArrays& keys,
    const VolumeCapacity& capacity,
    const VolumeGridKind& kind,
    const Array<uint32_t>& status
)
{
    VolumeBuildData build = {};
    build.grid = grid.GetPtr().address;
    build.root_offset = layout.root_offset;
    build.upper_offset = layout.upper_offset;
    build.lower_offset = layout.lower_offset;
    build.leaf_offset = layout.leaf_offset;
    build.keys = keys.Describe();
    build.status = status.GetPtr();
    build.capacity = capacity;

    build.grid_type = kind.grid_type;
    build.value_size = kind.value_size;
    std::copy(kind.background.begin(), kind.background.end(), build.background);

    return build;
}

void BuildNodes(const VolumeBuildData& build, const Stream& stream)
{
    const VolumeCapacity& capacity = build.capacity;
    Launch(BuildRoot, {1, 1, 1}, {build}, stream);

    const uint32_t upper_threads = CountThreads(uint64_t{capacity.uppers} * upper_table_count);
    Launch(BuildUpperNodes, capacity.uppers, {build}, stream);
    Launch(FillUpperTables, upper_threads, {build, upper_threads}, stream);

    const uint32_t lower_threads = CountThreads(uint64_t{capacity.lowers} * lower_table_count);
    Launch(BuildLowerNodes, capacity.lowers, {build}, stream);
    Launch(FillLowerTables, lower_threads, {build, lower_threads}, stream);

    Launch(BuildLeafNodes, capacity.leaves, {build}, stream);
}

void FillLeaves(VolumeBuildData build, const Stream& stream)
{
    const VolumeCapacity& capacity = build.capacity;
    if (!ListsActiveVoxels(build.grid_type))
    {
        const uint32_t leaf_threads =
            CountThreads(uint64_t{capacity.leaves} * PNANOVDB_LEAF_TABLE_COUNT);
        Launch(FillLeafValues, leaf_threads, {build, leaf_threads}, stream);
        return;
    }

    const int32_t leaf_count = static_cast<int32_t>(capacity.leaves);
    const Array<int32_t> active_counts = Zeros<int32_t>({leaf_count}, stream);
    const Array<int32_t> active_starts = Empty<int32_t>({leaf_count}, stream.GetDevice());
    build.leaf_active_counts = active_counts.GetPtr();
    build.leaf_active_starts = active_starts.GetPtr();

    const uint32_t voxel_threads = CountThreads(capacity.voxels);
    Launch(ActivateVoxels, voxel_threads, {build, voxel_threads}, stream);
    utils::ArrayScan(active_counts, active_starts, stream, utils::ScanKind::Exclusive);
    Launch(FinishActiveLeaves, capacity.leaves, {build}, stream);
}

void FitBoxes(const VolumeBuildData& build, const Stream& stream)
{
    const VolumeCapacity& capacity = build.capacity;
    const uint32_t widest_level = std::max({capacity.leaves, capacity.lowers, capacity.uppers, 1u});
    Launch(ResetBoxes, widest_level, {build}, stream);
    Launch(GrowLowerBoxes, capacity.leaves, {build}, stream);
    Launch(GrowUpperBoxes, capacity.lowers, {build}, stream);
    Launch(GrowRootBox, capacity.uppers, {build}, stream);
    Launch(FinishWorldBox, {1, 1, 1}, {build}, stream);
}

void BuildTopology(const VolumeBuildData& build, const Stream& stream)
{
    BuildNodes(build, stream);
    FillLeaves(build, stream);
    FitBoxes(build, stream);
}

template <typename T>
VolumeGridKind DescribeValue(uint32_t grid_type, const T& value)
{
    static_assert(
        sizeof(T) <= sizeof(VolumeGridKind::background), "Volume values fit in eight words"
    );

    VolumeGridKind kind = {grid_type, static_cast<uint32_t>(sizeof(T)), {}};
    std::memcpy(kind.background.data(), &value, sizeof(T));
    return kind;
}

}  // namespace

VolumeGridKind DescribeIndexGrid(uint32_t grid_type)
{
    return {grid_type, static_cast<uint32_t>(sizeof(uint64_t)), {}};
}

VolumeGridKind DescribeValueGrid(const VolumeValue& background)
{
    struct GridTypes {
        VolumeGridKind operator()(int32_t value) const
        {
            return DescribeValue(PNANOVDB_GRID_TYPE_INT32, value);
        }
        VolumeGridKind operator()(uint32_t value) const
        {
            return DescribeValue(PNANOVDB_GRID_TYPE_UINT32, value);
        }
        VolumeGridKind operator()(int64_t value) const
        {
            return DescribeValue(PNANOVDB_GRID_TYPE_INT64, value);
        }
        VolumeGridKind operator()(float value) const
        {
            return DescribeValue(PNANOVDB_GRID_TYPE_FLOAT, value);
        }
        VolumeGridKind operator()(double value) const
        {
            return DescribeValue(PNANOVDB_GRID_TYPE_DOUBLE, value);
        }
        VolumeGridKind operator()(const Vec3& value) const
        {
            return DescribeValue(PNANOVDB_GRID_TYPE_VEC3F, value);
        }
        VolumeGridKind operator()(const Vec3d& value) const
        {
            return DescribeValue(PNANOVDB_GRID_TYPE_VEC3D, value);
        }
        VolumeGridKind operator()(const Vec4& value) const
        {
            return DescribeValue(PNANOVDB_GRID_TYPE_VEC4F, value);
        }
        VolumeGridKind operator()(const Vec4d& value) const
        {
            return DescribeValue(PNANOVDB_GRID_TYPE_VEC4D, value);
        }
    };
    return std::visit(GridTypes{}, background);
}

Array<Vec3i> LocateVolumePoints(
    const AnyArray& points,
    const VolumeTransform& transform,
    const Stream& stream
)
{
    RequireSameDevice(points.GetDevice(), stream.GetDevice());

    const bool has_rows = points.GetShape().size() == 2 && points.GetShape()[1] == 3;
    const AnyArray joined =
        has_rows ? points.View(DataType{points.GetDtype().scalar_type, ElementKind::Vector, 3})
                 : points;

    const bool is_flat = joined.GetShape().size() == 1 && joined.IsContiguous();
    if (is_flat && joined.GetDtype() == dtype_for<Vec3i>)
        return Array<Vec3i>(joined);
    if (!is_flat || joined.GetDtype() != dtype_for<Vec3>)
        throw ArgumentError(
            "Volume points are a contiguous array of vec3i or vec3, or an N x 3 array of int32 or "
            "float32, not {} with {} axes",
            points.GetDtype().GetName(),
            points.GetShape().size()
        );

    const Array<Vec3> world(joined);
    const int32_t count = static_cast<int32_t>(world.GetSize());
    const int32_t thread_count = static_cast<int32_t>(CountThreads(static_cast<uint64_t>(count)));

    Array<Vec3i> coords = Empty<Vec3i>({count}, stream.GetDevice());
    Launch(
        LocateWorldPoints,
        thread_count,
        {DescribeInverseMap(transform), world.GetPtr(), coords.GetPtr(), count, thread_count},
        stream
    );
    return coords;
}

Array<uint8_t> BuildVolumeGrid(
    const VolumeBuildPoints& points,
    const VolumeTransform& transform,
    const VolumeGridKind& kind,
    const Stream& stream
)
{
    constexpr uint32_t unlimited = std::numeric_limits<uint32_t>::max();

    const VolumeCapacity unlimited_capacity = {unlimited, unlimited, unlimited, unlimited};
    const KeyArrays keys = SortVolumeKeys(points, kind.grid_type, unlimited_capacity, stream);
    const VolumeCapacity nodes = ReadNodeCounts(keys, kind.grid_type, stream);

    const GridLayout layout = PlanGridLayout(kind.grid_type, nodes);
    Array<uint8_t> grid = AllocateGrid(layout, transform, kind, stream);
    BuildTopology(DescribeBuild(grid, layout, keys, nodes, kind, points.status), stream);
    return grid;
}

RebuildableVolumeGrid AllocateRebuildableGrid(
    const VolumeBuildPoints& points,
    const VolumeTransform& transform,
    const VolumeGridKind& kind,
    const VolumeCapacity& capacity,
    const Stream& stream
)
{
    const GridLayout layout = PlanGridLayout(kind.grid_type, capacity);
    RebuildableVolumeGrid grid = {
        AllocateGrid(layout, transform, kind, stream),
        DescribeRebuildableHeader(layout, transform, kind, capacity)
    };

    const KeyArrays keys = SortVolumeKeys(points, kind.grid_type, capacity, stream);
    BuildTopology(DescribeBuild(grid.data, layout, keys, capacity, kind, points.status), stream);
    return grid;
}

void RebuildVolumeGrid(
    const Array<uint8_t>& data,
    const VolumeGridHeader& header,
    const VolumeBuildPoints& points,
    const Stream& stream
)
{
    const VolumeGridKind& kind = *header.rebuild_kind;
    const VolumeCapacity capacity = ReadCapacity(header);
    const GridLayout layout = ReadGridLayout(header);

    const KeyArrays keys = SortVolumeKeys(points, kind.grid_type, capacity, stream);

    const VolumeBuildData build = DescribeBuild(data, layout, keys, capacity, kind, points.status);
    const uint32_t clear_threads = CountThreads(layout.size / sizeof(uint32_t));
    Launch(ClearNodes, clear_threads, {build, clear_threads}, stream);
    BuildTopology(build, stream);
}

}  // namespace chrono_compute
