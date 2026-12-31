// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/spatial/volume/Volume.slang"

namespace chrono_compute {

static const uint leaf_table_count = 512u;

pnanovdb_leaf_handle_t GetVolumeLeaf(pnanovdb_buf_t buf, uint index)
{
    pnanovdb_tree_handle_t tree = GetVolumeTree(buf);
    uint64_t first_leaf = pnanovdb_tree_get_node_offset_leaf(buf, tree);
    uint64_t leaf_size = PNANOVDB_GRID_TYPE_GET(GetVolumeGridType(buf), leaf_size);
    pnanovdb_leaf_handle_t leaf;
    leaf.address = pnanovdb_address_offset64(tree.address, first_leaf + uint64_t(index) * leaf_size);
    return leaf;
}

}  // namespace chrono_compute

[shader("compute")]
[numthreads(256, 1, 1)]
void ListTiles(uniform uint64_t volume, uniform DevicePointer<Vec3i> tiles, uniform uint count, uint3 thread: SV_DispatchThreadID)
{
    static const int origin_mask = ~7;

    uint index = thread.x;
    pnanovdb_buf_t buf = MakeNanoVdbBuffer(volume);
    if (index >= count || index >= pnanovdb_tree_get_node_count_leaf(buf, GetVolumeTree(buf)))
        return;

    tiles[index] = pnanovdb_leaf_get_bbox_min(buf, GetVolumeLeaf(buf, index)) & origin_mask;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ListVoxels(uniform uint64_t volume,
                uniform DevicePointer<Vec3i> voxels,
                uniform uint count,
                uniform uint thread_count,
                uint3 thread: SV_DispatchThreadID)
{
    static const int origin_mask = ~7;

    pnanovdb_buf_t buf = MakeNanoVdbBuffer(volume);
    uint grid_type = GetVolumeGridType(buf);
    uint64_t entry_count = uint64_t(pnanovdb_tree_get_node_count_leaf(buf, GetVolumeTree(buf))) * leaf_table_count;
    for (uint64_t entry = thread.x; entry < entry_count; entry += thread_count)
    {
        pnanovdb_leaf_handle_t leaf = GetVolumeLeaf(buf, uint(entry / leaf_table_count));
        uint slot = uint(entry % leaf_table_count);
        int3 ijk = (pnanovdb_leaf_get_bbox_min(buf, leaf) & origin_mask)
            + int3(int((slot >> 6u) & 7u), int((slot >> 3u) & 7u), int(slot & 7u));
        pnanovdb_address_t address = pnanovdb_leaf_get_value_address(grid_type, buf, leaf, ijk);
        uint64_t voxel = FindVolumeVoxelIndex(grid_type, buf, address, ijk) - 1u;
        if (voxel < uint64_t(count))
            voxels[int(voxel)] = ijk;
    }
}

void StoreDenseValue<T : IVolumeValue>(uint64_t volume, ArrayView<T, 3> values, uint3 voxel)
{
    bool is_inside = all(voxel < uint3(values.shape[0], values.shape[1], values.shape[2]));
    if (is_inside)
        VolumeStore<T>(volume, int(voxel.x), int(voxel.y), int(voxel.z), values[voxel.x, voxel.y, voxel.z]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void StoreDenseFloats(uniform uint64_t volume, uniform ArrayView<float, 3> values, uint3 thread: SV_DispatchThreadID)
{
    StoreDenseValue(volume, values, thread);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void StoreDenseInts(uniform uint64_t volume, uniform ArrayView<int32_t, 3> values, uint3 thread: SV_DispatchThreadID)
{
    StoreDenseValue(volume, values, thread);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void StoreDenseVectors(uniform uint64_t volume, uniform ArrayView<Vec3, 3> values, uint3 thread: SV_DispatchThreadID)
{
    StoreDenseValue(volume, values, thread);
}
