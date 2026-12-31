// SPDX-License-Identifier: BSD-3-Clause

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include "VolumeAccess_kernels.h"
#include "chrono_compute/runtime/array/tape/TapeRecording.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/MemoryReport.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/spatial/volume/Volume.h"
#include "chrono_compute/spatial/volume/VolumeBuild.h"
#include "chrono_compute/spatial/volume/VolumeGrid.h"
#include "nanovdb/PNanoVDB.h"

namespace chrono_compute {

namespace {

constexpr int32_t tile_width = 8;

uint32_t ChooseCapacity(const std::optional<int64_t>& requested, uint32_t fallback)
{
    constexpr int64_t largest_capacity = std::numeric_limits<uint32_t>::max();

    const int64_t capacity = requested.value_or(fallback);
    if (capacity <= 0 || capacity > largest_capacity)
        throw ArgumentError(
            "Volume capacities are between 1 and {}, not {}", largest_capacity, capacity
        );
    return static_cast<uint32_t>(capacity);
}

VolumeCapacity ResolveTileCapacity(const VolumeTileCapacity& requested, uint32_t point_count)
{
    VolumeCapacity capacity = {};
    capacity.leaves = ChooseCapacity(requested.max_tiles, point_count);
    capacity.lowers = ChooseCapacity(requested.max_lower_nodes, capacity.leaves);
    capacity.uppers = ChooseCapacity(requested.max_upper_nodes, capacity.lowers);
    return capacity;
}

VolumeCapacity ResolveVoxelCapacity(const VolumeVoxelCapacity& requested, uint32_t point_count)
{
    VolumeCapacity capacity = {};
    capacity.voxels = ChooseCapacity(requested.max_active_voxels, point_count);
    capacity.leaves = ChooseCapacity(requested.max_leaf_nodes, capacity.voxels);
    capacity.lowers = ChooseCapacity(requested.max_lower_nodes, capacity.leaves);
    capacity.uppers = ChooseCapacity(requested.max_upper_nodes, capacity.lowers);
    return capacity;
}

Array<uint32_t> ChooseStatus(const std::optional<Array<uint32_t>>& status, const Stream& stream)
{
    if (!status)
        return Zeros<uint32_t>({1}, stream);

    Array<uint32_t> chosen = *status;
    RequireSameDevice(stream.GetDevice(), chosen.GetDevice());
    if (chosen.GetSize() < 1)
        throw ArgumentError("A volume build status is an array of at least one uint32");

    chosen.Zero(stream);
    return chosen;
}

VolumeBuildPoints PreparePoints(
    const AnyArray& points,
    const VolumeTransform& transform,
    const VolumePointOptions& options,
    const Stream& stream
)
{
    Array<Vec3i> coords = LocateVolumePoints(points, transform, stream);
    if (options.point_mask)
    {
        const Array<int32_t>& mask = *options.point_mask;
        RequireSameDevice(stream.GetDevice(), mask.GetDevice());
        const bool covers_points = mask.IsContiguous() && mask.GetSize() >= coords.GetSize();
        if (!covers_points)
            throw ArgumentError(
                "A volume point mask is a contiguous array of at least {} int32, not {}",
                coords.GetSize(),
                mask.GetSize()
            );
    }

    return {std::move(coords), options.point_mask, ChooseStatus(options.status, stream)};
}

VolumeBuildPoints PrepareAllocationPoints(
    const AnyArray& points,
    const VolumeTransform& transform,
    const VolumePointOptions& options,
    const Stream& stream
)
{
    VolumeBuildPoints prepared = PreparePoints(points, transform, options, stream);
    if (prepared.coords.GetSize() == 0)
        throw ArgumentError("Allocating a volume needs at least one point");
    return prepared;
}

int32_t FloorTile(int32_t coordinate)
{
    return coordinate >= 0 ? coordinate / tile_width
                           : -((-coordinate + tile_width - 1) / tile_width);
}

int32_t RoundToIndex(float coordinate, float translation, float voxel_size)
{
    return static_cast<int32_t>(std::nearbyint((coordinate - translation) / voxel_size));
}

void RequireVoxelSize(const Vec3& voxel_size)
{
    const auto is_valid = [](float size) { return std::isfinite(size) && size > 0.0f; };
    if (!is_valid(voxel_size.x) || !is_valid(voxel_size.y) || !is_valid(voxel_size.z))
        throw ArgumentError(
            "Voxel sizes must be finite and positive, not ({}, {}, {})",
            voxel_size.x,
            voxel_size.y,
            voxel_size.z
        );
}

}  // namespace

VolumeTransform VolumeTransform::FromVoxelSize(const Vec3& voxel_size, const Vec3& translation)
{
    RequireVoxelSize(voxel_size);

    VolumeTransform transform;
    transform.matrix.rows[0] = {voxel_size.x, 0.0f, 0.0f};
    transform.matrix.rows[1] = {0.0f, voxel_size.y, 0.0f};
    transform.matrix.rows[2] = {0.0f, 0.0f, voxel_size.z};
    transform.translation = translation;
    return transform;
}

Volume Volume::BuildFromPoints(
    const VolumeBuildPoints& points,
    const VolumeTransform& transform,
    const VolumeGridKind& kind,
    const std::optional<VolumeCapacity>& capacity,
    const Stream& stream
)
{
    const ScopedMemoryLabel label("volume");
    if (!capacity)
        return Volume(BuildVolumeGrid(points, transform, kind, stream), stream);

    RebuildableVolumeGrid grid =
        AllocateRebuildableGrid(points, transform, kind, *capacity, stream);
    return Volume(std::move(grid.data), std::move(grid.header));
}

Volume Volume::Allocate(
    const Vec3i& min,
    const Vec3i& max,
    const Vec3& voxel_size,
    const std::optional<VolumeValue>& background,
    const Vec3& translation,
    const Stream& stream
)
{
    const Vec3i first = {FloorTile(min.x), FloorTile(min.y), FloorTile(min.z)};
    const Vec3i last = {FloorTile(max.x), FloorTile(max.y), FloorTile(max.z)};

    std::vector<Vec3i> tiles;
    for (int32_t i = first.x; i <= last.x; ++i)
        for (int32_t j = first.y; j <= last.y; ++j)
            for (int32_t k = first.z; k <= last.z; ++k)
                tiles.push_back({i * tile_width, j * tile_width, k * tile_width});

    const Array<Vec3i> tile_points(tiles, stream);
    return AllocateByTiles(
        tile_points, VolumeTransform::FromVoxelSize(voxel_size, translation), background, stream
    );
}

Volume Volume::Allocate(
    const Vec3& min,
    const Vec3& max,
    const Vec3& voxel_size,
    const std::optional<VolumeValue>& background,
    const Vec3& translation,
    const Stream& stream
)
{
    RequireVoxelSize(voxel_size);

    const Vec3i first = {
        RoundToIndex(min.x, translation.x, voxel_size.x),
        RoundToIndex(min.y, translation.y, voxel_size.y),
        RoundToIndex(min.z, translation.z, voxel_size.z)
    };
    const Vec3i last = {
        RoundToIndex(max.x, translation.x, voxel_size.x),
        RoundToIndex(max.y, translation.y, voxel_size.y),
        RoundToIndex(max.z, translation.z, voxel_size.z)
    };

    return Allocate(first, last, voxel_size, background, translation, stream);
}

Volume Volume::AllocateByTiles(
    const AnyArray& tile_points,
    const VolumeTransform& transform,
    const std::optional<VolumeValue>& background,
    const Stream& stream,
    const std::optional<VolumeTileCapacity>& capacity,
    const VolumePointOptions& options
)
{
    const ScopedMemoryLabel label("volume");
    const VolumeGridKind kind =
        background ? DescribeValueGrid(*background) : DescribeIndexGrid(PNANOVDB_GRID_TYPE_INDEX);
    const VolumeBuildPoints points =
        PrepareAllocationPoints(tile_points, transform, options, stream);
    const uint32_t point_count = static_cast<uint32_t>(points.coords.GetSize());

    std::optional<VolumeCapacity> resolved;
    if (capacity)
        resolved = ResolveTileCapacity(*capacity, point_count);
    return BuildFromPoints(points, transform, kind, resolved, stream);
}

Volume Volume::AllocateByVoxels(
    const AnyArray& voxel_points,
    const VolumeTransform& transform,
    const Stream& stream,
    const std::optional<VolumeVoxelCapacity>& capacity,
    const VolumePointOptions& options
)
{
    const ScopedMemoryLabel label("volume");
    const VolumeGridKind kind = DescribeIndexGrid(PNANOVDB_GRID_TYPE_ONINDEX);
    const VolumeBuildPoints points =
        PrepareAllocationPoints(voxel_points, transform, options, stream);
    const uint32_t point_count = static_cast<uint32_t>(points.coords.GetSize());

    std::optional<VolumeCapacity> resolved;
    if (capacity)
        resolved = ResolveVoxelCapacity(*capacity, point_count);
    return BuildFromPoints(points, transform, kind, resolved, stream);
}

Volume Volume::FromDense(
    const AnyArray& values,
    const Vec3& min_world,
    const Vec3& voxel_size,
    const VolumeValue& background,
    const Stream& stream
)
{
    RefuseGradients("dense volume values", {values});

    const bool has_vector_rows = values.GetShape().size() == 4 && values.GetShape()[3] == 3;
    const AnyArray dense = has_vector_rows ? values.View(dtype_for<Vec3>) : values;
    const std::vector<int32_t>& shape = dense.GetShape();
    if (shape.size() != 3)
        throw ArgumentError("Dense volume values have three axes, not {}", shape.size());

    const DataType& dtype = dense.GetDtype();
    const bool matches_background =
        (dtype == dtype_for<float> && std::holds_alternative<float>(background)) ||
        (dtype == dtype_for<int32_t> && std::holds_alternative<int32_t>(background)) ||
        (dtype == dtype_for<Vec3> && std::holds_alternative<Vec3>(background));
    if (!matches_background)
        throw ArgumentError(
            "Dense volume values are float32, int32 or vec3 like the background, not {}",
            dtype.GetName()
        );

    const Vec3i last = {shape[0] - 1, shape[1] - 1, shape[2] - 1};
    Volume volume = Allocate(Vec3i{0, 0, 0}, last, voxel_size, background, min_world, stream);

    const std::array<uint32_t, 3> threads = {
        static_cast<uint32_t>(shape[0]),
        static_cast<uint32_t>(shape[1]),
        static_cast<uint32_t>(shape[2])
    };
    const AnyArray staged = dense.To(stream);
    if (dtype == dtype_for<float>)
        Launch(StoreDenseFloats, threads, {volume.GetId(), Array<float, 3>(staged)}, stream);
    else if (dtype == dtype_for<int32_t>)
        Launch(StoreDenseInts, threads, {volume.GetId(), Array<int32_t, 3>(staged)}, stream);
    else
        Launch(StoreDenseVectors, threads, {volume.GetId(), Array<Vec3, 3>(staged)}, stream);

    return volume;
}

void Volume::Rebuild(
    const AnyArray& points,
    const Stream& stream,
    const VolumePointOptions& options
)
{
    const ScopedMemoryLabel label("volume");
    if (!IsRebuildable())
        throw ArgumentError("Only volumes allocated with a capacity can be rebuilt");
    RequireSameDevice(GetDevice(), stream.GetDevice());

    const VolumeBuildPoints built =
        PreparePoints(points, ReadTransform(m_header->grid), options, stream);
    if (built.coords.GetSize() == 0)
    {
        const uint32_t invalid_input = volume_rebuild_invalid_input;
        AnyArray(built.status).Write(0, &invalid_input, 1, stream);
        return;
    }

    RebuildVolumeGrid(m_data, *m_header, built, stream);
    ++*m_revision;
}

}  // namespace chrono_compute
