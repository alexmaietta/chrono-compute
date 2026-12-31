// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/spatial/volume/VolumeBuild.h"
#include "nanovdb/PNanoVDB.h"

namespace chrono_compute {

namespace {

constexpr uint64_t header_bytes = PNANOVDB_GRID_SIZE + PNANOVDB_TREE_SIZE;

std::array<double, 9> Invert(const std::array<double, 9>& m)
{
    const double c0 = m[4] * m[8] - m[5] * m[7];
    const double c1 = m[5] * m[6] - m[3] * m[8];
    const double c2 = m[3] * m[7] - m[4] * m[6];
    const double determinant = m[0] * c0 + m[1] * c1 + m[2] * c2;
    if (determinant == 0.0 || !std::isfinite(determinant))
        throw ArgumentError("A volume transform must be invertible");

    const double scale = 1.0 / determinant;
    return {
        c0 * scale,
        (m[2] * m[7] - m[1] * m[8]) * scale,
        (m[1] * m[5] - m[2] * m[4]) * scale,
        c1 * scale,
        (m[0] * m[8] - m[2] * m[6]) * scale,
        (m[2] * m[3] - m[0] * m[5]) * scale,
        c2 * scale,
        (m[1] * m[6] - m[0] * m[7]) * scale,
        (m[0] * m[4] - m[1] * m[3]) * scale
    };
}

std::array<double, 9> WidenMatrix(const Mat33& matrix)
{
    std::array<double, 9> wide = {};
    for (size_t row = 0; row < 3; ++row)
    {
        wide[3 * row] = matrix.rows[row].x;
        wide[3 * row + 1] = matrix.rows[row].y;
        wide[3 * row + 2] = matrix.rows[row].z;
    }
    return wide;
}

void WriteMap(pnanovdb_buf_t buf, pnanovdb_grid_handle_t grid, const VolumeTransform& transform)
{
    const std::array<double, 9> matrix = WidenMatrix(transform.matrix);
    const std::array<double, 9> inverse = Invert(matrix);
    const pnanovdb_map_handle_t map = pnanovdb_grid_get_map(buf, grid);

    for (uint32_t i = 0; i < 9; ++i)
    {
        pnanovdb_map_set_matf(buf, map, i, static_cast<float>(matrix[i]));
        pnanovdb_map_set_invmatf(buf, map, i, static_cast<float>(inverse[i]));
        pnanovdb_map_set_matd(buf, map, i, matrix[i]);
        pnanovdb_map_set_invmatd(buf, map, i, inverse[i]);
    }

    const float translation[3] = {
        transform.translation.x, transform.translation.y, transform.translation.z
    };
    for (uint32_t axis = 0; axis < 3; ++axis)
    {
        pnanovdb_map_set_vecf(buf, map, axis, translation[axis]);
        pnanovdb_map_set_vecd(buf, map, axis, translation[axis]);
        const double voxel_size = matrix[3 * axis] + matrix[3 * axis + 1] + matrix[3 * axis + 2];
        pnanovdb_grid_set_voxel_size(buf, grid, axis, voxel_size);
    }

    pnanovdb_map_set_taperf(buf, map, 0, 1.0f);
    pnanovdb_map_set_taperd(buf, map, 0, 1.0);
}

std::vector<uint32_t> WriteGridHeader(
    const GridLayout& layout,
    const VolumeTransform& transform,
    const VolumeGridKind& kind
)
{
    std::vector<uint32_t> words(header_bytes / sizeof(uint32_t), 0u);
    const pnanovdb_buf_t buf = pnanovdb_make_buf(words.data(), words.size());
    const pnanovdb_grid_handle_t grid = {{0}};

    pnanovdb_grid_set_magic(buf, grid, PNANOVDB_MAGIC_GRID);
    pnanovdb_grid_set_checksum(buf, grid, ~uint64_t{0});
    pnanovdb_grid_set_version(
        buf,
        grid,
        pnanovdb_make_version(
            PNANOVDB_MAJOR_VERSION_NUMBER,
            PNANOVDB_MINOR_VERSION_NUMBER,
            PNANOVDB_PATCH_VERSION_NUMBER
        )
    );
    pnanovdb_grid_set_flags(
        buf, grid, PNANOVDB_GRID_FLAGS_HAS_BBOX | PNANOVDB_GRID_FLAGS_IS_BREADTH_FIRST
    );

    pnanovdb_grid_set_grid_index(buf, grid, 0u);
    pnanovdb_grid_set_grid_count(buf, grid, 1u);
    pnanovdb_grid_set_grid_size(buf, grid, layout.size);
    WriteMap(buf, grid, transform);

    const bool is_index =
        kind.grid_type == PNANOVDB_GRID_TYPE_INDEX || kind.grid_type == PNANOVDB_GRID_TYPE_ONINDEX;
    pnanovdb_grid_set_grid_class(
        buf, grid, is_index ? PNANOVDB_GRID_CLASS_INDEX_GRID : PNANOVDB_GRID_CLASS_UNKNOWN
    );
    pnanovdb_grid_set_grid_type(buf, grid, kind.grid_type);

    pnanovdb_grid_set_blind_metadata_offset(buf, grid, layout.size);
    pnanovdb_grid_set_blind_metadata_count(buf, grid, 0u);

    const pnanovdb_tree_handle_t tree = pnanovdb_grid_get_tree(buf, grid);
    pnanovdb_tree_set_node_offset_root(buf, tree, layout.root_offset - PNANOVDB_GRID_SIZE);
    pnanovdb_tree_set_node_offset_upper(buf, tree, layout.upper_offset - PNANOVDB_GRID_SIZE);
    pnanovdb_tree_set_node_offset_lower(buf, tree, layout.lower_offset - PNANOVDB_GRID_SIZE);
    pnanovdb_tree_set_node_offset_leaf(buf, tree, layout.leaf_offset - PNANOVDB_GRID_SIZE);

    return words;
}

}  // namespace

GridLayout PlanGridLayout(uint32_t grid_type, const VolumeCapacity& capacity)
{
    const pnanovdb_grid_type_constants_t& sizes = pnanovdb_grid_type_constants[grid_type];

    GridLayout layout = {};
    layout.root_offset = header_bytes;
    layout.upper_offset =
        layout.root_offset + sizes.root_size + uint64_t{capacity.uppers} * sizes.root_tile_size;
    layout.lower_offset = layout.upper_offset + uint64_t{capacity.uppers} * sizes.upper_size;
    layout.leaf_offset = layout.lower_offset + uint64_t{capacity.lowers} * sizes.lower_size;
    layout.size = layout.leaf_offset + uint64_t{capacity.leaves} * sizes.leaf_size;

    if (layout.size > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
        throw ArgumentError(
            "A volume of {} leaves, {} lower and {} upper nodes needs {} bytes, more than an array "
            "holds",
            capacity.leaves,
            capacity.lowers,
            capacity.uppers,
            layout.size
        );
    return layout;
}

GridLayout ReadGridLayout(const VolumeGridHeader& header)
{
    const pnanovdb_tree_t& tree = header.tree;

    GridLayout layout = {};
    layout.root_offset = PNANOVDB_GRID_SIZE + tree.node_offset_root;
    layout.upper_offset = PNANOVDB_GRID_SIZE + tree.node_offset_upper;
    layout.lower_offset = PNANOVDB_GRID_SIZE + tree.node_offset_lower;
    layout.leaf_offset = PNANOVDB_GRID_SIZE + tree.node_offset_leaf;
    layout.size = header.grid.grid_size;
    return layout;
}

VolumeCapacity ReadCapacity(const VolumeGridHeader& header)
{
    const pnanovdb_tree_t& tree = header.tree;

    VolumeCapacity capacity = {};
    capacity.leaves = tree.node_count_leaf;
    capacity.lowers = tree.node_count_lower;
    capacity.uppers = tree.node_count_upper;
    if (ListsActiveVoxels(header.grid.grid_type))
        capacity.voxels = static_cast<uint32_t>(tree.voxel_count);
    return capacity;
}

Array<uint8_t> AllocateGrid(
    const GridLayout& layout,
    const VolumeTransform& transform,
    const VolumeGridKind& kind,
    const Stream& stream
)
{
    Array<uint8_t> grid = Zeros<uint8_t>({static_cast<int32_t>(layout.size)}, stream);
    const std::vector<uint32_t> header = WriteGridHeader(layout, transform, kind);
    AnyArray(grid).Write(0, header.data(), header_bytes, stream);
    return grid;
}

std::shared_ptr<const VolumeGridHeader> DescribeRebuildableHeader(
    const GridLayout& layout,
    const VolumeTransform& transform,
    const VolumeGridKind& kind,
    const VolumeCapacity& capacity
)
{
    const std::vector<uint32_t> words = WriteGridHeader(layout, transform, kind);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(words.data());

    VolumeGridHeader header = {
        ReadBytes<pnanovdb_grid_t>(bytes),
        ReadBytes<pnanovdb_tree_t>(bytes + PNANOVDB_GRID_SIZE),
        {},
        kind
    };
    header.tree.node_count_leaf = capacity.leaves;
    header.tree.node_count_lower = capacity.lowers;
    header.tree.node_count_upper = capacity.uppers;
    header.tree.voxel_count = ListsActiveVoxels(kind.grid_type)
                                  ? uint64_t{capacity.voxels}
                                  : uint64_t{capacity.leaves} * PNANOVDB_LEAF_TABLE_COUNT;
    return std::make_shared<const VolumeGridHeader>(std::move(header));
}

VolumeInverseMap DescribeInverseMap(const VolumeTransform& transform)
{
    const std::array<double, 9> inverse = Invert(WidenMatrix(transform.matrix));

    VolumeInverseMap map = {};
    std::transform(inverse.begin(), inverse.end(), map.matrix, [](double value) {
        return static_cast<float>(value);
    });
    map.translation[0] = transform.translation.x;
    map.translation[1] = transform.translation.y;
    map.translation[2] = transform.translation.z;
    return map;
}

}  // namespace chrono_compute
