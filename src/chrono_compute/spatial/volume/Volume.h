// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/module/SpatialStructure.h"
#include "chrono_compute/runtime/types/DataType.h"
#include "chrono_compute/runtime/types/Matrix.h"
#include "chrono_compute/runtime/types/Vector.h"
#include "chrono_compute/spatial/volume/VolumeData.h"

namespace chrono_compute {

using VolumeValue =
    std::variant<int32_t, uint32_t, int64_t, float, double, Vec3, Vec3d, Vec4, Vec4d>;

struct VolumeTransform {
    Mat33 matrix = {{{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}}};
    Vec3 translation = {0.0f, 0.0f, 0.0f};

    static VolumeTransform FromVoxelSize(const Vec3& voxel_size, const Vec3& translation);
};

struct VolumeGridHeader;
struct VolumeGridKind;
struct VolumeBuildPoints;

enum class VolumeCodec { None, Zip };

struct VolumeGridInfo {
    std::string name;
    uint64_t size_in_bytes;
    uint32_t grid_index;
    uint32_t grid_count;
    std::string type_str;
    Vec3 translation;
    Mat33 transform_matrix;
};

struct VolumeFeatureArrayInfo {
    std::string name;
    uint64_t ptr;
    uint32_t value_size;
    uint64_t value_count;
    std::string type_str;
};

struct VolumeTileCapacity {
    std::optional<int64_t> max_tiles;
    std::optional<int64_t> max_lower_nodes;
    std::optional<int64_t> max_upper_nodes;
};

struct VolumeVoxelCapacity {
    std::optional<int64_t> max_active_voxels;
    std::optional<int64_t> max_leaf_nodes;
    std::optional<int64_t> max_lower_nodes;
    std::optional<int64_t> max_upper_nodes;
};

struct VolumePointOptions {
    std::optional<Array<int32_t>> point_mask;
    std::optional<Array<uint32_t>> status;
};

struct VolumeRebuildInfo {
    std::optional<std::string> kind;
    uint64_t max_voxel_count;
    uint32_t max_leaf_node_count;
    uint32_t max_lower_node_count;
    uint32_t max_upper_node_count;
};

struct VolumeActiveStats {
    int64_t voxel_count;
    int32_t leaf_node_count;
    int32_t lower_node_count;
    int32_t upper_node_count;
};

class Volume {
  public:
    static constexpr int32_t closest = volume_closest;
    static constexpr int32_t linear = volume_linear;
    static constexpr uint32_t rebuild_success = volume_rebuild_success;
    static constexpr uint32_t rebuild_leaf_capacity_exceeded =
        volume_rebuild_leaf_capacity_exceeded;
    static constexpr uint32_t rebuild_lower_capacity_exceeded =
        volume_rebuild_lower_capacity_exceeded;
    static constexpr uint32_t rebuild_upper_capacity_exceeded =
        volume_rebuild_upper_capacity_exceeded;
    static constexpr uint32_t rebuild_voxel_capacity_exceeded =
        volume_rebuild_voxel_capacity_exceeded;
    static constexpr uint32_t rebuild_invalid_input = volume_rebuild_invalid_input;

    Volume(Array<uint8_t> data, const Stream& stream);

    static Volume Allocate(
        const Vec3i& min,
        const Vec3i& max,
        const Vec3& voxel_size,
        const std::optional<VolumeValue>& background,
        const Vec3& translation,
        const Stream& stream
    );
    static Volume Allocate(
        const Vec3& min,
        const Vec3& max,
        const Vec3& voxel_size,
        const std::optional<VolumeValue>& background,
        const Vec3& translation,
        const Stream& stream
    );
    static Volume AllocateByTiles(
        const AnyArray& tile_points,
        const VolumeTransform& transform,
        const std::optional<VolumeValue>& background,
        const Stream& stream,
        const std::optional<VolumeTileCapacity>& capacity = std::nullopt,
        const VolumePointOptions& options = {}
    );
    static Volume AllocateByVoxels(
        const AnyArray& voxel_points,
        const VolumeTransform& transform,
        const Stream& stream,
        const std::optional<VolumeVoxelCapacity>& capacity = std::nullopt,
        const VolumePointOptions& options = {}
    );
    static Volume FromDense(
        const AnyArray& values,
        const Vec3& min_world,
        const Vec3& voxel_size,
        const VolumeValue& background,
        const Stream& stream
    );
    static Volume LoadFromNvdb(const std::vector<uint8_t>& file, const Stream& stream);
    static Volume LoadFromNvdb(const std::filesystem::path& path, const Stream& stream);

    void SaveToNvdb(
        const std::filesystem::path& path,
        VolumeCodec codec,
        const Stream& stream
    ) const;
    std::optional<Volume> LoadNextGrid(const Stream& stream) const;

    void Rebuild(
        const AnyArray& points,
        const Stream& stream,
        const VolumePointOptions& options = {}
    );
    bool IsRebuildable() const;
    VolumeRebuildInfo GetRebuildInfo() const;

    uint64_t GetId() const;
    const Device& GetDevice() const;
    uint64_t GetRevision() const;
    StructureContents ListContents() const;
    const Array<uint8_t>& GetArray() const;

    std::optional<DataType> GetDtype() const;
    bool IsIndex() const;
    Vec3 GetVoxelSize() const;
    int32_t GetTileCount() const;
    int64_t GetVoxelCount() const;
    VolumeActiveStats GetActiveStats(const Stream& stream) const;
    VolumeGridInfo GetGridInfo() const;

    int32_t GetFeatureArrayCount() const;
    VolumeFeatureArrayInfo GetFeatureArrayInfo(int32_t index) const;
    AnyArray GetFeatureArray(int32_t index, const std::optional<DataType>& dtype) const;

    Array<Vec3i> GetTiles(const Stream& stream) const;
    Array<Vec3i> GetVoxels(const Stream& stream) const;
    void WriteTiles(const AnyArray& out, const Stream& stream) const;
    void WriteVoxels(const AnyArray& out, const Stream& stream) const;

  private:
    Volume(Array<uint8_t> data, std::shared_ptr<const VolumeGridHeader> header);

    static Volume BuildFromPoints(
        const VolumeBuildPoints& points,
        const VolumeTransform& transform,
        const VolumeGridKind& kind,
        const std::optional<VolumeCapacity>& capacity,
        const Stream& stream
    );

    Array<uint8_t> m_data;
    std::shared_ptr<const VolumeGridHeader> m_header;
    std::shared_ptr<uint64_t> m_revision;
};

}  // namespace chrono_compute
