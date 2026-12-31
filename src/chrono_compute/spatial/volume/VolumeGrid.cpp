// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/spatial/volume/VolumeGrid.h"

#include <array>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/types/Vector.h"

namespace chrono_compute {

namespace {

constexpr uint64_t data_alignment = 32;

enum class GridCheck { Valid, UnsupportedLayout, Invalid };

struct CheckedGrid {
    GridCheck check;
    uint64_t size;
};

struct GridBytes {
    const uint8_t* data;
    uint64_t size;

    template <typename T>
    T Read(uint64_t offset) const
    {
        return ReadBytes<T>(data + offset);
    }
};

struct NodeRange {
    uint64_t begin = 0;
    uint64_t end = 0;
    uint32_t stride = 0;
    uint32_t count = 0;
    std::vector<uint64_t> node_offsets;
};

struct TreeLevels {
    NodeRange root;
    NodeRange uppers;
    NodeRange lowers;
    NodeRange leaves;
};

struct ChildTable {
    static constexpr uint32_t bits_per_word = 32;

    uint32_t mask_offset;
    uint32_t table_offset;
    uint32_t table_count;
    uint32_t table_stride;

    uint32_t CountMaskWords() const
    {
        return (table_count + bits_per_word - 1) / bits_per_word;
    }
};

template <size_t N>
bool HasNameEnd(const pnanovdb_uint32_t (&name)[N])
{
    return std::memchr(name, '\0', sizeof(name)) != nullptr;
}

std::optional<uint64_t> ResolveRelativeOffset(uint64_t base, int64_t relative, uint64_t grid_size)
{
    if (base > grid_size)
        return std::nullopt;

    if (relative < 0)
    {
        const uint64_t backward = static_cast<uint64_t>(-(relative + 1)) + 1;
        if (backward > base)
            return std::nullopt;
        return base - backward;
    }

    const uint64_t forward = static_cast<uint64_t>(relative);
    if (forward > grid_size - base)
        return std::nullopt;
    return base + forward;
}

std::optional<uint64_t> ResolveNodeBegin(uint64_t relative_offset, uint64_t grid_size)
{
    const bool is_inside_tree = relative_offset >= PNANOVDB_TREE_SIZE &&
                                relative_offset <= grid_size - PNANOVDB_GRID_SIZE &&
                                relative_offset % data_alignment == 0;
    if (!is_inside_tree)
        return std::nullopt;
    return PNANOVDB_GRID_SIZE + relative_offset;
}

std::optional<NodeRange> ResolveNodeRange(
    uint64_t relative_offset,
    uint32_t count,
    uint32_t stride,
    uint64_t grid_size
)
{
    if (stride == 0)
        return std::nullopt;

    NodeRange range;
    range.stride = stride;
    range.count = count;
    if (count == 0)
        return range;

    const std::optional<uint64_t> begin = ResolveNodeBegin(relative_offset, grid_size);
    if (!begin || count > (grid_size - *begin) / stride)
        return std::nullopt;

    range.begin = *begin;
    range.end = *begin + uint64_t{count} * stride;
    return range;
}

std::optional<NodeRange> ResolveFpnLeafRange(
    const GridBytes& bytes,
    uint64_t relative_offset,
    uint32_t count
)
{
    constexpr uint64_t leaf_header_size = 96;
    constexpr uint64_t bytes_per_value_bit = 64;
    constexpr uint32_t log_bits_shift = 29;
    constexpr uint32_t max_log_bits = 4;

    NodeRange range;
    range.count = count;
    if (count == 0)
        return range;

    const std::optional<uint64_t> begin = ResolveNodeBegin(relative_offset, bytes.size);
    if (!begin || count > (bytes.size - *begin) / (leaf_header_size + bytes_per_value_bit))
        return std::nullopt;

    range.begin = *begin;
    range.node_offsets.reserve(count);
    uint64_t leaf_offset = range.begin;
    for (uint32_t leaf = 0; leaf < count; ++leaf)
    {
        if (leaf_header_size > bytes.size - leaf_offset)
            return std::nullopt;

        const uint32_t flags =
            bytes.Read<uint32_t>(leaf_offset + PNANOVDB_LEAF_OFF_BBOX_DIF_AND_FLAGS);
        const uint32_t log_bits = flags >> log_bits_shift;
        if (log_bits > max_log_bits)
            return std::nullopt;

        const uint64_t leaf_size =
            leaf_header_size + (uint64_t{1} << log_bits) * bytes_per_value_bit;
        if (leaf_size > bytes.size - leaf_offset)
            return std::nullopt;

        range.node_offsets.push_back(leaf_offset);
        leaf_offset += leaf_size;
    }

    range.end = leaf_offset;
    return range;
}

std::optional<TreeLevels> ResolveLevels(
    const GridBytes& bytes,
    uint32_t grid_type,
    const pnanovdb_tree_t& tree
)
{
    const std::optional<NodeRange> root = ResolveNodeRange(
        tree.node_offset_root, 1, PNANOVDB_GRID_TYPE_GET(grid_type, root_size), bytes.size
    );
    const std::optional<NodeRange> uppers = ResolveNodeRange(
        tree.node_offset_upper,
        tree.node_count_upper,
        PNANOVDB_GRID_TYPE_GET(grid_type, upper_size),
        bytes.size
    );
    const std::optional<NodeRange> lowers = ResolveNodeRange(
        tree.node_offset_lower,
        tree.node_count_lower,
        PNANOVDB_GRID_TYPE_GET(grid_type, lower_size),
        bytes.size
    );
    const std::optional<NodeRange> leaves =
        grid_type == PNANOVDB_GRID_TYPE_FPN
            ? ResolveFpnLeafRange(bytes, tree.node_offset_leaf, tree.node_count_leaf)
            : ResolveNodeRange(
                  tree.node_offset_leaf,
                  tree.node_count_leaf,
                  PNANOVDB_GRID_TYPE_GET(grid_type, leaf_size),
                  bytes.size
              );
    if (!root || !uppers || !lowers || !leaves)
        return std::nullopt;

    return TreeLevels{*root, *uppers, *lowers, *leaves};
}

bool ContainsNode(const NodeRange& range, uint64_t offset)
{
    if (range.stride == 0)
        return std::binary_search(range.node_offsets.begin(), range.node_offsets.end(), offset);
    return offset >= range.begin && offset < range.end &&
           (offset - range.begin) % range.stride == 0;
}

bool IsChildReference(
    uint64_t parent_offset,
    int64_t relative_offset,
    const NodeRange& children,
    uint64_t grid_size
)
{
    const std::optional<uint64_t> child =
        ResolveRelativeOffset(parent_offset, relative_offset, grid_size);
    return child && ContainsNode(children, *child);
}

bool HasOrderedLevels(const pnanovdb_grid_t& grid, const TreeLevels& levels, uint64_t tiles_end)
{
    const bool omits_feature_table =
        grid.blind_metadata_count == 0 && grid.blind_metadata_offset == 0;
    const uint64_t tree_end =
        omits_feature_table ? grid.grid_size : static_cast<uint64_t>(grid.blind_metadata_offset);

    uint64_t occupied_end = tiles_end;
    for (const NodeRange* level : {&levels.uppers, &levels.lowers, &levels.leaves})
    {
        if (level->count == 0)
            continue;
        if (level->begin < occupied_end)
            return false;
        occupied_end = level->end;
    }
    return occupied_end <= tree_end;
}

bool HasValidRoot(const GridBytes& bytes, const pnanovdb_grid_t& grid, const TreeLevels& levels)
{
    const uint32_t root_tile_size = PNANOVDB_GRID_TYPE_GET(grid.grid_type, root_tile_size);
    const uint32_t tile_count =
        bytes.Read<uint32_t>(levels.root.begin + PNANOVDB_ROOT_OFF_TABLE_SIZE);
    if (tile_count > (bytes.size - levels.root.end) / root_tile_size)
        return false;

    const uint64_t tiles_end = levels.root.end + uint64_t{tile_count} * root_tile_size;
    if (!HasOrderedLevels(grid, levels, tiles_end))
        return false;

    for (uint32_t tile = 0; tile < tile_count; ++tile)
    {
        const uint64_t tile_offset = levels.root.end + uint64_t{tile} * root_tile_size;
        const int64_t child = bytes.Read<int64_t>(tile_offset + PNANOVDB_ROOT_TILE_OFF_CHILD);
        const bool is_value_tile = child == 0;
        if (!is_value_tile &&
            !IsChildReference(levels.root.begin, child, levels.uppers, bytes.size))
            return false;
    }
    return true;
}

bool HasValidNodeChildren(
    const GridBytes& bytes,
    uint64_t node_offset,
    const ChildTable& table,
    const NodeRange& children
)
{
    for (uint32_t word = 0; word < table.CountMaskWords(); ++word)
    {
        uint32_t mask =
            bytes.Read<uint32_t>(node_offset + table.mask_offset + word * sizeof(uint32_t));
        for (uint32_t bit = 0; mask != 0; ++bit, mask >>= 1)
        {
            if ((mask & 1) == 0)
                continue;

            const uint64_t slot = uint64_t{word} * ChildTable::bits_per_word + bit;
            const uint64_t entry = node_offset + table.table_offset + slot * table.table_stride;
            if (!IsChildReference(node_offset, bytes.Read<int64_t>(entry), children, bytes.size))
                return false;
        }
    }
    return true;
}

bool HasValidChildren(
    const GridBytes& bytes,
    const NodeRange& parents,
    const ChildTable& table,
    const NodeRange& children
)
{
    const bool fits_parent =
        table.table_stride >= sizeof(int64_t) && table.mask_offset <= parents.stride &&
        table.CountMaskWords() <= (parents.stride - table.mask_offset) / sizeof(uint32_t) &&
        table.table_offset <= parents.stride &&
        table.table_count <= (parents.stride - table.table_offset) / table.table_stride;
    if (!fits_parent)
        return false;

    for (uint32_t node = 0; node < parents.count; ++node)
    {
        const uint64_t node_offset = parents.begin + uint64_t{node} * parents.stride;
        if (!HasValidNodeChildren(bytes, node_offset, table, children))
            return false;
    }
    return true;
}

bool HasValidTree(const GridBytes& bytes, const pnanovdb_grid_t& grid, const pnanovdb_tree_t& tree)
{
    const uint32_t grid_type = grid.grid_type;
    const bool has_root_layout =
        PNANOVDB_GRID_TYPE_GET(grid_type, root_size) >= PNANOVDB_ROOT_BASE_SIZE &&
        PNANOVDB_GRID_TYPE_GET(grid_type, root_tile_size) >= PNANOVDB_ROOT_TILE_BASE_SIZE;
    if (!has_root_layout)
        return false;

    const std::optional<TreeLevels> levels = ResolveLevels(bytes, grid_type, tree);
    if (!levels || !HasValidRoot(bytes, grid, *levels))
        return false;

    const uint32_t table_stride = PNANOVDB_GRID_TYPE_GET(grid_type, table_stride);
    const ChildTable upper_table = {
        PNANOVDB_UPPER_OFF_CHILD_MASK,
        PNANOVDB_GRID_TYPE_GET(grid_type, upper_off_table),
        PNANOVDB_UPPER_TABLE_COUNT,
        table_stride
    };
    const ChildTable lower_table = {
        PNANOVDB_LOWER_OFF_CHILD_MASK,
        PNANOVDB_GRID_TYPE_GET(grid_type, lower_off_table),
        PNANOVDB_LOWER_TABLE_COUNT,
        table_stride
    };
    return HasValidChildren(bytes, levels->uppers, upper_table, levels->lowers) &&
           HasValidChildren(bytes, levels->lowers, lower_table, levels->leaves);
}

CheckedGrid CheckGrid(const uint8_t* data, uint64_t available_size)
{
    constexpr CheckedGrid invalid = {GridCheck::Invalid, 0};

    if (available_size < PNANOVDB_GRID_SIZE + PNANOVDB_TREE_SIZE)
        return invalid;

    VolumeGridHeader header = {
        ReadBytes<pnanovdb_grid_t>(data), ReadBytes<pnanovdb_tree_t>(data + PNANOVDB_GRID_SIZE), {}
    };
    const pnanovdb_grid_t& grid = header.grid;
    const bool has_magic = grid.magic == PNANOVDB_MAGIC_NUMBER || grid.magic == PNANOVDB_MAGIC_GRID;
    const bool has_known_type =
        grid.grid_type != PNANOVDB_GRID_TYPE_UNKNOWN && grid.grid_type < PNANOVDB_GRID_TYPE_END;
    const bool is_aligned = grid.grid_size % data_alignment == 0;
    if (!has_magic || !is_aligned || !HasValidGridMetadata(grid, available_size) || !has_known_type)
        return invalid;

    header.features.resize(grid.blind_metadata_count);
    std::memcpy(
        header.features.data(),
        data + grid.blind_metadata_offset,
        header.features.size() * PNANOVDB_GRIDBLINDMETADATA_SIZE
    );
    if (!HasValidFeatureMetadata(header))
        return invalid;

    if ((grid.flags & PNANOVDB_GRID_FLAGS_IS_BREADTH_FIRST) == 0)
        return {GridCheck::UnsupportedLayout, grid.grid_size};

    const GridBytes bytes = {data, grid.grid_size};
    const bool is_valid = HasValidTree(bytes, grid, header.tree);
    const GridCheck check = is_valid ? GridCheck::Valid : GridCheck::Invalid;
    return {check, grid.grid_size};
}

}  // namespace

std::string NameGridType(uint32_t grid_type)
{
    constexpr std::array<const char*, PNANOVDB_GRID_TYPE_END> names = {
        "?",         "float",       "double",     "int16",  "int32",   "int64", "Vec3f",
        "Vec3d",     "Mask",        "Half",       "uint32", "bool",    "RGBA8", "Float4",
        "Float8",    "Float16",     "FloatN",     "Vec4f",  "Vec4d",   "Index", "OnIndex",
        "IndexMask", "OnIndexMask", "PointIndex", "Vec3u8", "Vec3u16", "uint8"
    };
    return grid_type < names.size() ? names[grid_type] : "End";
}

std::optional<DataType> FindGridDtype(uint32_t grid_type)
{
    switch (grid_type)
    {
    case PNANOVDB_GRID_TYPE_FLOAT:
        return dtype_for<float>;
    case PNANOVDB_GRID_TYPE_DOUBLE:
        return dtype_for<double>;
    case PNANOVDB_GRID_TYPE_INT16:
        return dtype_for<int16_t>;
    case PNANOVDB_GRID_TYPE_INT32:
        return dtype_for<int32_t>;
    case PNANOVDB_GRID_TYPE_INT64:
        return dtype_for<int64_t>;
    case PNANOVDB_GRID_TYPE_VEC3F:
        return dtype_for<Vec3>;
    case PNANOVDB_GRID_TYPE_VEC3D:
        return dtype_for<Vec3d>;
    case PNANOVDB_GRID_TYPE_HALF:
        return dtype_for<Half>;
    case PNANOVDB_GRID_TYPE_UINT32:
        return dtype_for<uint32_t>;
    case PNANOVDB_GRID_TYPE_BOOLEAN:
        return dtype_for<bool>;
    case PNANOVDB_GRID_TYPE_VEC4F:
        return dtype_for<Vec4>;
    case PNANOVDB_GRID_TYPE_VEC4D:
        return dtype_for<Vec4d>;
    case PNANOVDB_GRID_TYPE_VEC3U8:
        return dtype_for<Vector<uint8_t, 3>>;
    case PNANOVDB_GRID_TYPE_VEC3U16:
        return dtype_for<Vector<uint16_t, 3>>;
    case PNANOVDB_GRID_TYPE_UINT8:
        return dtype_for<uint8_t>;
    default:
        return std::nullopt;
    }
}

bool HasValidGridMetadata(const pnanovdb_grid_t& grid, uint64_t available_size)
{
    const bool fits = grid.grid_size >= PNANOVDB_GRID_SIZE + PNANOVDB_TREE_SIZE &&
                      grid.grid_size <= available_size;
    if (!fits || !HasNameEnd(grid.grid_name) || grid.blind_metadata_offset < 0)
        return false;

    const uint64_t table_offset = static_cast<uint64_t>(grid.blind_metadata_offset);
    if (table_offset > grid.grid_size)
        return false;
    return grid.blind_metadata_count <=
           (grid.grid_size - table_offset) / PNANOVDB_GRIDBLINDMETADATA_SIZE;
}

bool HasValidFeatureMetadata(const VolumeGridHeader& header)
{
    const pnanovdb_grid_t& grid = header.grid;
    const uint64_t table_offset = static_cast<uint64_t>(grid.blind_metadata_offset);
    for (size_t index = 0; index < header.features.size(); ++index)
    {
        const pnanovdb_gridblindmetadata_t& feature = header.features[index];
        if (!HasNameEnd(feature.name))
            return false;

        const uint64_t entry_offset = table_offset + index * PNANOVDB_GRIDBLINDMETADATA_SIZE;
        const std::optional<uint64_t> data_offset =
            ResolveRelativeOffset(entry_offset, feature.data_offset, grid.grid_size);
        if (!data_offset)
            return false;

        const bool fits =
            feature.value_size == 0 ||
            feature.value_count <= (grid.grid_size - *data_offset) / feature.value_size;
        if (!fits)
            return false;
    }
    return true;
}

void RequireValidGrids(const std::vector<uint8_t>& grids)
{
    if (grids.empty())
        throw ArgumentError("NanoVDB data needs at least one grid");

    bool is_supported = true;
    uint64_t offset = 0;
    for (int32_t index = 0; offset < grids.size(); ++index)
    {
        const CheckedGrid grid = CheckGrid(grids.data() + offset, grids.size() - offset);
        if (grid.check == GridCheck::Invalid)
            throw ArgumentError("Grid {} of the NanoVDB data has an invalid structure", index);

        is_supported = is_supported && grid.check == GridCheck::Valid;
        offset += grid.size;
    }

    if (!is_supported)
        throw UnsupportedError("Volumes read NanoVDB grids whose trees are breadth first");
}

bool ListsActiveVoxels(uint32_t grid_type)
{
    return grid_type == PNANOVDB_GRID_TYPE_ONINDEX;
}

VolumeTransform ReadTransform(const pnanovdb_grid_t& grid)
{
    const float* matrix = grid.map.matf;
    const float* translation = grid.map.vecf;

    VolumeTransform transform;
    transform.matrix.rows[0] = {matrix[0], matrix[1], matrix[2]};
    transform.matrix.rows[1] = {matrix[3], matrix[4], matrix[5]};
    transform.matrix.rows[2] = {matrix[6], matrix[7], matrix[8]};
    transform.translation = {translation[0], translation[1], translation[2]};
    return transform;
}

}  // namespace chrono_compute
