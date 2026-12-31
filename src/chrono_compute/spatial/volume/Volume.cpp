// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/spatial/volume/Volume.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>

#include "VolumeAccess_kernels.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/spatial/volume/VolumeBuild.h"
#include "chrono_compute/spatial/volume/VolumeGrid.h"
#include "nanovdb/PNanoVDB.h"

namespace chrono_compute {

namespace {

constexpr size_t header_bytes = PNANOVDB_GRID_SIZE + PNANOVDB_TREE_SIZE;

std::shared_ptr<const VolumeGridHeader> ReadHeader(const Array<uint8_t>& data, const Stream& stream)
{
    constexpr uint32_t nanovdb_major_version = 32;

    if (data.GetSize() < header_bytes)
        throw ArgumentError(
            "A volume needs a NanoVDB grid of at least {} bytes, not {}",
            header_bytes,
            data.GetSize()
        );
    if (!data.IsContiguous())
        throw ArgumentError("A volume needs a contiguous array of bytes");

    std::vector<uint8_t> bytes(header_bytes);
    AnyArray(data).Read(0, bytes.data(), header_bytes, stream);
    VolumeGridHeader header = {
        ReadBytes<pnanovdb_grid_t>(bytes.data()),
        ReadBytes<pnanovdb_tree_t>(bytes.data() + PNANOVDB_GRID_SIZE),
        {}
    };

    const pnanovdb_grid_t& grid = header.grid;
    if (grid.magic != PNANOVDB_MAGIC_NUMBER && grid.magic != PNANOVDB_MAGIC_GRID)
        throw ArgumentError("The array doesn't start with a NanoVDB grid");
    if (pnanovdb_version_get_major(grid.version) != nanovdb_major_version)
        throw ArgumentError("Volumes read NanoVDB grids of version {}", nanovdb_major_version);
    if (!HasValidGridMetadata(grid, data.GetSize()))
        throw ArgumentError(
            "The NanoVDB grid's size, name or feature table doesn't fit its {} byte array",
            data.GetSize()
        );

    header.features.resize(grid.blind_metadata_count);
    if (!header.features.empty())
        AnyArray(data).Read(
            static_cast<size_t>(grid.blind_metadata_offset),
            header.features.data(),
            header.features.size() * PNANOVDB_GRIDBLINDMETADATA_SIZE,
            stream
        );
    if (!HasValidFeatureMetadata(header))
        throw ArgumentError(
            "A feature array of the NanoVDB grid lacks a name or runs past the grid"
        );

    return std::make_shared<const VolumeGridHeader>(std::move(header));
}

const pnanovdb_gridblindmetadata_t& FindFeature(const VolumeGridHeader& header, int32_t index)
{
    const int32_t count = static_cast<int32_t>(header.features.size());
    if (index < 0 || index >= count)
        throw IndexError("Feature array {} is out of range for a volume with {}", index, count);
    return header.features[static_cast<size_t>(index)];
}

uint64_t LocateFeature(const VolumeGridHeader& header, int32_t index)
{
    const uint64_t table_offset = static_cast<uint64_t>(header.grid.blind_metadata_offset);
    const uint64_t entry_offset =
        table_offset + uint64_t{static_cast<uint32_t>(index)} * PNANOVDB_GRIDBLINDMETADATA_SIZE;
    return entry_offset + FindFeature(header, index).data_offset;
}

int32_t CountFeatureValues(const pnanovdb_gridblindmetadata_t& feature, const DataType& dtype)
{
    const uint64_t dtype_size = dtype.GetSize();
    const uint64_t feature_bytes = feature.value_count * feature.value_size;

    const bool reads_bytes = dtype_size == 1;
    const bool packs_bytes = feature.value_size == 1 && feature.value_count % dtype_size == 0;
    const bool matches_values = feature.value_size == dtype_size;
    if (!reads_bytes && !packs_bytes && !matches_values)
        throw ArgumentError(
            "A feature array of {} byte values can't be read as {}",
            feature.value_size,
            dtype.GetName()
        );

    const uint64_t count = feature_bytes / dtype_size;
    if (count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
        throw ArgumentError("A feature array of {} values is more than an array holds", count);
    return static_cast<int32_t>(count);
}

int64_t CountVoxels(uint32_t grid_type, const pnanovdb_tree_t& tree)
{
    if (grid_type == PNANOVDB_GRID_TYPE_ONINDEX)
        return static_cast<int64_t>(tree.voxel_count);
    return int64_t{tree.node_count_leaf} * PNANOVDB_LEAF_TABLE_COUNT;
}

Array<Vec3i> ViewCoordinates(const AnyArray& out, int64_t count, const Device& device)
{
    RequireSameDevice(device, out.GetDevice());

    const bool has_rows = out.GetDtype() == dtype_for<int32_t> && out.GetShape().size() == 2 &&
                          out.GetShape()[1] == 3;
    const AnyArray coordinates = has_rows ? out.View(dtype_for<Vec3i>) : out;

    const bool is_list = coordinates.GetDtype() == dtype_for<Vec3i> &&
                         coordinates.GetShape().size() == 1 && coordinates.IsContiguous() &&
                         coordinates.GetShape()[0] == count;
    if (!is_list)
        throw ArgumentError(
            "Volume coordinates go into a contiguous array of {} vec3i or {} rows of three int32",
            count,
            count
        );
    return Array<Vec3i>(coordinates);
}

}  // namespace

Volume::Volume(Array<uint8_t> data, const Stream& stream)
    : m_data(std::move(data)),
      m_header(ReadHeader(m_data, stream)),
      m_revision(std::make_shared<uint64_t>(0))
{
}

Volume::Volume(Array<uint8_t> data, std::shared_ptr<const VolumeGridHeader> header)
    : m_data(std::move(data)),
      m_header(std::move(header)),
      m_revision(std::make_shared<uint64_t>(0))
{
}

uint64_t Volume::GetId() const
{
    return m_data.GetPtr().address;
}

const Device& Volume::GetDevice() const
{
    return m_data.GetDevice();
}

uint64_t Volume::GetRevision() const
{
    return *m_revision;
}

StructureContents Volume::ListContents() const
{
    return {{}, {GetRevision()}};
}

const Array<uint8_t>& Volume::GetArray() const
{
    return m_data;
}

std::optional<DataType> Volume::GetDtype() const
{
    return FindGridDtype(m_header->grid.grid_type);
}

bool Volume::IsIndex() const
{
    const uint32_t grid_type = m_header->grid.grid_type;
    return grid_type == PNANOVDB_GRID_TYPE_INDEX || grid_type == PNANOVDB_GRID_TYPE_ONINDEX;
}

Vec3 Volume::GetVoxelSize() const
{
    const double* voxel_size = m_header->grid.voxel_size;
    return {
        static_cast<float>(voxel_size[0]),
        static_cast<float>(voxel_size[1]),
        static_cast<float>(voxel_size[2])
    };
}

int32_t Volume::GetTileCount() const
{
    return static_cast<int32_t>(m_header->tree.node_count_leaf);
}

int64_t Volume::GetVoxelCount() const
{
    return CountVoxels(m_header->grid.grid_type, m_header->tree);
}

VolumeActiveStats Volume::GetActiveStats(const Stream& stream) const
{
    pnanovdb_tree_t tree = m_header->tree;
    if (IsRebuildable())
        AnyArray(m_data).Read(PNANOVDB_GRID_SIZE, &tree, PNANOVDB_TREE_SIZE, stream);

    VolumeActiveStats stats = {};
    stats.voxel_count = CountVoxels(m_header->grid.grid_type, tree);
    stats.leaf_node_count = static_cast<int32_t>(tree.node_count_leaf);
    stats.lower_node_count = static_cast<int32_t>(tree.node_count_lower);
    stats.upper_node_count = static_cast<int32_t>(tree.node_count_upper);
    return stats;
}

VolumeGridInfo Volume::GetGridInfo() const
{
    const pnanovdb_grid_t& grid = m_header->grid;
    const VolumeTransform transform = ReadTransform(grid);

    VolumeGridInfo info;
    info.name = ReadName(grid.grid_name);
    info.size_in_bytes = grid.grid_size;
    info.grid_index = grid.grid_index;
    info.grid_count = grid.grid_count;
    info.type_str = NameGridType(grid.grid_type);
    info.translation = transform.translation;
    info.transform_matrix = transform.matrix;
    return info;
}

int32_t Volume::GetFeatureArrayCount() const
{
    return static_cast<int32_t>(m_header->features.size());
}

VolumeFeatureArrayInfo Volume::GetFeatureArrayInfo(int32_t index) const
{
    const pnanovdb_gridblindmetadata_t& feature = FindFeature(*m_header, index);

    VolumeFeatureArrayInfo info;
    info.name = ReadName(feature.name);
    info.ptr = GetId() + LocateFeature(*m_header, index);
    info.value_size = feature.value_size;
    info.value_count = feature.value_count;
    info.type_str = NameGridType(feature.data_type);
    return info;
}

AnyArray Volume::GetFeatureArray(int32_t index, const std::optional<DataType>& dtype) const
{
    const pnanovdb_gridblindmetadata_t& feature = FindFeature(*m_header, index);
    const DataType chosen =
        dtype.value_or(FindGridDtype(feature.data_type).value_or(dtype_for<uint8_t>));

    const int32_t count = CountFeatureValues(feature, chosen);
    const size_t offset = m_data.GetOffset() + LocateFeature(*m_header, index);
    return AnyArray(m_data.GetBuffer(), chosen, {count}, {}, offset);
}

std::optional<Volume> Volume::LoadNextGrid(const Stream& stream) const
{
    const pnanovdb_grid_t& grid = m_header->grid;
    const bool is_last =
        grid.grid_index + 1 >= grid.grid_count || m_data.GetSize() <= grid.grid_size;
    if (is_last)
        return std::nullopt;

    const int32_t next = static_cast<int32_t>(grid.grid_size);
    return Volume(Array<uint8_t>(AnyArray(m_data)[{ArraySlice{next, std::nullopt}}]), stream);
}

bool Volume::IsRebuildable() const
{
    return m_header->rebuild_kind.has_value();
}

VolumeRebuildInfo Volume::GetRebuildInfo() const
{
    if (!IsRebuildable())
        return {std::nullopt, 0, 0, 0, 0};

    const pnanovdb_tree_t& tree = m_header->tree;
    const bool lists_voxels = m_header->grid.grid_type == PNANOVDB_GRID_TYPE_ONINDEX;
    return {
        lists_voxels ? "voxels" : "tiles",
        static_cast<uint64_t>(GetVoxelCount()),
        tree.node_count_leaf,
        tree.node_count_lower,
        tree.node_count_upper
    };
}

Array<Vec3i> Volume::GetTiles(const Stream& stream) const
{
    const Array<Vec3i> tiles = Zeros<Vec3i>({GetTileCount()}, stream);
    WriteTiles(tiles, stream);
    return tiles;
}

Array<Vec3i> Volume::GetVoxels(const Stream& stream) const
{
    const int64_t voxel_count = GetVoxelCount();
    if (voxel_count > std::numeric_limits<int32_t>::max())
        throw ArgumentError("A volume of {} voxels has more than an array holds", voxel_count);

    const Array<Vec3i> voxels = Zeros<Vec3i>({static_cast<int32_t>(voxel_count)}, stream);
    WriteVoxels(voxels, stream);
    return voxels;
}

void Volume::WriteTiles(const AnyArray& out, const Stream& stream) const
{
    const int32_t tile_count = GetTileCount();
    const Array<Vec3i> tiles = ViewCoordinates(out, tile_count, GetDevice());
    if (tile_count == 0)
        return;

    const uint32_t count = static_cast<uint32_t>(tile_count);
    Launch(ListTiles, count, {GetId(), tiles.GetPtr(), count}, stream);
}

void Volume::WriteVoxels(const AnyArray& out, const Stream& stream) const
{
    constexpr uint64_t block_size = 256;

    const int64_t voxel_count = GetVoxelCount();
    const Array<Vec3i> voxels = ViewCoordinates(out, voxel_count, GetDevice());
    if (voxel_count == 0)
        return;

    const uint64_t slot_count =
        uint64_t{static_cast<uint32_t>(GetTileCount())} * PNANOVDB_LEAF_TABLE_COUNT;
    const uint32_t thread_count =
        static_cast<uint32_t>(std::min(slot_count, uint64_t{portable_group_count} * block_size));
    const uint32_t count = static_cast<uint32_t>(voxel_count);

    Launch(ListVoxels, thread_count, {GetId(), voxels.GetPtr(), count, thread_count}, stream);
}

}  // namespace chrono_compute
