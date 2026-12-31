// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/spatial/volume/kernels/VolumeTopology.slang"

[shader("compute")]
[numthreads(256, 1, 1)]
void LocateWorldPoints(uniform VolumeInverseMap map,
                       uniform DevicePointer<Vec3> points,
                       uniform DevicePointer<Vec3i> coords,
                       uniform int count,
                       uniform int thread_count,
                       uint3 thread: SV_DispatchThreadID)
{
    Vec3 translation = Vec3(map.translation[0], map.translation[1], map.translation[2]);
    for (int point = int(thread.x); point < count; point += thread_count)
    {
        Vec3 shifted = points[point] - translation;
        Vec3 index;
        for (int row = 0; row < 3; ++row)
            index[row] = shifted.x * map.matrix[3 * row]
                + (shifted.y * map.matrix[3 * row + 1] + shifted.z * map.matrix[3 * row + 2]);
        coords[point] = Vec3i(RoundHalfUp(index.x), RoundHalfUp(index.y), RoundHalfUp(index.z));
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void EmitUpperKeys(uniform VolumePoints points,
                   uniform int thread_count,
                   uniform DevicePointer<uint64_t> keys,
                   uint3 thread: SV_DispatchThreadID)
{
    for (int point = int(thread.x); point < points.count; point += thread_count)
        keys[point] = points.IsMaskedOut(point) ? missing_key : MakeUpperKey(points.coords[point]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void EmitHierarchyKeys(uniform VolumePoints points,
                       uniform int thread_count,
                       uniform VolumeKeys found,
                       uniform DevicePointer<uint> status,
                       uniform DevicePointer<uint64_t> keys,
                       uint3 thread: SV_DispatchThreadID)
{
    uint upper_count = uint(found.counts[volume_upper_count_slot]);
    for (int point = int(thread.x); point < points.count; point += thread_count)
    {
        if (points.IsMaskedOut(point))
        {
            keys[point] = missing_key;
            continue;
        }

        int3 ijk = points.coords[point];
        int upper = FindKey(found.uppers, upper_count, MakeUpperKey(ijk));
        bool is_unplaced = upper < 0 || uint(upper) >= largest_upper_index;
        if (is_unplaced)
            InterlockedOr(status[0], volume_rebuild_invalid_input);
        keys[point] = is_unplaced ? missing_key : MakeHierarchyKey(uint(upper), ijk);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ShiftKeys(uniform DevicePointer<uint64_t> keys,
               uniform DevicePointer<uint64_t> shifted,
               uniform int count,
               uniform int thread_count,
               uniform uint shift,
               uint3 thread: SV_DispatchThreadID)
{
    for (int key = int(thread.x); key < count; key += thread_count)
        shifted[key] = keys[key] == missing_key ? missing_key : keys[key] >> shift;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void FinishCounts(uniform VolumeKeys found,
                  uniform VolumeCapacity capacity,
                  uniform uint grid_type,
                  uniform DevicePointer<uint> status)
{
    uint leaves = DropMissingKey(found.leaves, uint(found.counts[volume_leaf_count_slot]));
    uint lowers = DropMissingKey(found.lowers, uint(found.counts[volume_lower_count_slot]));
    uint uppers = DropMissingKey(found.uppers, uint(found.counts[volume_upper_count_slot]));
    found.counts[volume_leaf_count_slot] = int(ClampCount(leaves, capacity.leaves, volume_rebuild_leaf_capacity_exceeded, status));
    found.counts[volume_lower_count_slot] = int(ClampCount(lowers, capacity.lowers, volume_rebuild_lower_capacity_exceeded, status));
    found.counts[volume_upper_count_slot] = int(ClampCount(uppers, capacity.uppers, volume_rebuild_upper_capacity_exceeded, status));

    if (grid_type != PNANOVDB_GRID_TYPE_ONINDEX)
        return;

    uint voxels = DropMissingKey(found.voxels, uint(found.counts[volume_voxel_count_slot]));
    found.counts[volume_voxel_count_slot] = int(ClampCount(voxels, capacity.voxels, volume_rebuild_voxel_capacity_exceeded, status));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ClearNodes(uniform VolumeBuildData build, uniform uint thread_count, uint3 thread: SV_DispatchThreadID)
{
    pnanovdb_buf_t buf = build.GetBuffer();
    pnanovdb_tree_handle_t tree = GetVolumeTree(buf);
    uint grid_type = build.grid_type;
    uint uppers = max(pnanovdb_tree_get_node_count_upper(buf, tree), build.CountUppers());
    uint lowers = max(pnanovdb_tree_get_node_count_lower(buf, tree), build.CountLowers());
    uint leaves = max(pnanovdb_tree_get_node_count_leaf(buf, tree), build.CountLeaves());

    uint64_t first_tile = build.root_offset + PNANOVDB_GRID_TYPE_GET(grid_type, root_size);
    build.Clear(first_tile, uint64_t(uppers) * PNANOVDB_GRID_TYPE_GET(grid_type, root_tile_size), thread.x, thread_count);
    build.Clear(build.upper_offset, uint64_t(uppers) * PNANOVDB_GRID_TYPE_GET(grid_type, upper_size), thread.x, thread_count);
    build.Clear(build.lower_offset, uint64_t(lowers) * PNANOVDB_GRID_TYPE_GET(grid_type, lower_size), thread.x, thread_count);
    build.Clear(build.leaf_offset, uint64_t(leaves) * PNANOVDB_GRID_TYPE_GET(grid_type, leaf_size), thread.x, thread_count);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void BuildRoot(uniform VolumeBuildData build)
{
    pnanovdb_buf_t buf = build.GetBuffer();
    pnanovdb_root_handle_t root = build.GetRoot();
    uint grid_type = build.grid_type;

    build.SetEmptyBox(root.address);
    pnanovdb_root_set_tile_count(buf, root, build.CountUppers());
    if (build.HoldsValues())
        build.WriteBackground(pnanovdb_address_offset(root.address, PNANOVDB_GRID_TYPE_GET(grid_type, root_off_background)));

    pnanovdb_tree_handle_t tree = GetVolumeTree(buf);
    pnanovdb_tree_set_node_count_upper(buf, tree, build.CountUppers());
    pnanovdb_tree_set_node_count_lower(buf, tree, build.CountLowers());
    pnanovdb_tree_set_node_count_leaf(buf, tree, build.CountLeaves());
    pnanovdb_tree_set_voxel_count(buf, tree, build.CountVoxels());

    bool is_index = !build.HoldsValues();
    pnanovdb_write_uint64(buf, build.Locate(PNANOVDB_GRID_OFF_DATA1), is_index ? build.CountVoxels() + 1u : 0u);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void BuildUpperNodes(uniform VolumeBuildData build, uint3 thread: SV_DispatchThreadID)
{
    uint index = thread.x;
    if (index >= build.CountUppers())
        return;

    pnanovdb_buf_t buf = build.GetBuffer();
    pnanovdb_root_handle_t root = build.GetRoot();
    pnanovdb_upper_handle_t upper = build.GetUpper(index);
    int3 origin = FindUpperOrigin(build.keys.uppers[index]);
    pnanovdb_root_tile_handle_t tile = pnanovdb_root_get_tile(build.grid_type, root, index);

    pnanovdb_root_tile_set_key(buf, tile, pnanovdb_coord_to_key(origin));
    pnanovdb_root_tile_set_child(buf, tile, int64_t(upper.address.byte_offset) - int64_t(root.address.byte_offset));

    build.SetBox(upper.address, origin, int3(-2147483647 - 1));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void FillUpperTables(uniform VolumeBuildData build, uniform uint thread_count, uint3 thread: SV_DispatchThreadID)
{
    if (!build.HoldsValues())
        return;

    uint64_t entry_count = uint64_t(build.CountUppers()) * upper_table_count;
    for (uint64_t entry = thread.x; entry < entry_count; entry += thread_count)
    {
        pnanovdb_upper_handle_t upper = build.GetUpper(uint(entry / upper_table_count));
        uint slot = uint(entry % upper_table_count);
        build.WriteBackground(pnanovdb_upper_get_table_address(build.grid_type, build.GetBuffer(), upper, slot));
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void BuildLowerNodes(uniform VolumeBuildData build, uint3 thread: SV_DispatchThreadID)
{
    uint index = thread.x;
    if (index >= build.CountLowers())
        return;

    pnanovdb_buf_t buf = build.GetBuffer();
    uint64_t lower_key = build.keys.lowers[index];
    uint upper_index = uint(lower_key >> 15u);
    if (upper_index >= build.CountUppers())
    {
        build.Report(volume_rebuild_upper_capacity_exceeded);
        return;
    }

    pnanovdb_upper_handle_t upper = build.GetUpper(upper_index);
    pnanovdb_lower_handle_t lower = build.GetLower(index);
    uint slot = uint(lower_key & 32767u);
    build.SetMaskBit(upper.address, PNANOVDB_UPPER_OFF_CHILD_MASK, slot);
    pnanovdb_upper_set_table_child(build.grid_type, buf, upper, slot,
                                   int64_t(lower.address.byte_offset) - int64_t(upper.address.byte_offset));

    int3 slot_origin = int3(int((slot >> 10u) & 31u), int((slot >> 5u) & 31u), int(slot & 31u)) << 7;
    int3 origin = pnanovdb_upper_get_bbox_min(buf, upper) + slot_origin;
    build.SetBox(lower.address, origin, int3(-2147483647 - 1));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void FillLowerTables(uniform VolumeBuildData build, uniform uint thread_count, uint3 thread: SV_DispatchThreadID)
{
    if (!build.HoldsValues())
        return;

    uint64_t entry_count = uint64_t(build.CountLowers()) * lower_table_count;
    for (uint64_t entry = thread.x; entry < entry_count; entry += thread_count)
    {
        pnanovdb_lower_handle_t lower = build.GetLower(uint(entry / lower_table_count));
        uint slot = uint(entry % lower_table_count);
        build.WriteBackground(pnanovdb_lower_get_table_address(build.grid_type, build.GetBuffer(), lower, slot));
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void BuildLeafNodes(uniform VolumeBuildData build, uint3 thread: SV_DispatchThreadID)
{
    uint index = thread.x;
    if (index >= build.CountLeaves())
        return;

    pnanovdb_buf_t buf = build.GetBuffer();
    uint64_t leaf_key = build.keys.leaves[index];
    int lower_index = FindKey(build.keys.lowers, build.CountLowers(), leaf_key >> 12u);
    if (lower_index < 0)
    {
        build.Report(volume_rebuild_lower_capacity_exceeded);
        return;
    }

    pnanovdb_lower_handle_t lower = build.GetLower(uint(lower_index));
    pnanovdb_leaf_handle_t leaf = build.GetLeaf(index);
    uint slot = uint(leaf_key & 4095u);
    build.SetMaskBit(lower.address, PNANOVDB_LOWER_OFF_CHILD_MASK, slot);
    pnanovdb_lower_set_table_child(build.grid_type, buf, lower, slot,
                                   int64_t(leaf.address.byte_offset) - int64_t(lower.address.byte_offset));

    int3 slot_origin = int3(int((slot >> 8u) & 15u), int((slot >> 4u) & 15u), int(slot & 15u)) << 3;
    pnanovdb_leaf_set_bbox_min(buf, leaf, pnanovdb_lower_get_bbox_min(buf, lower) + slot_origin);
    pnanovdb_leaf_set_bbox_dif_and_flags(buf, leaf, active_leaf_flag);

    if (build.grid_type == PNANOVDB_GRID_TYPE_ONINDEX)
    {
        pnanovdb_write_uint64(buf, build.LocateLeafIndexOffset(leaf), 1u);
        return;
    }

    build.FillMask(leaf.address, PNANOVDB_LEAF_OFF_VALUE_MASK, leaf_table_count);
    pnanovdb_leaf_set_bbox_dif_and_flags(buf, leaf, full_leaf_extent | active_leaf_flag);
    if (build.grid_type == PNANOVDB_GRID_TYPE_INDEX)
        pnanovdb_write_uint64(buf, build.LocateLeafIndexOffset(leaf), uint64_t(index) * leaf_table_count + 1u);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void FillLeafValues(uniform VolumeBuildData build, uniform uint thread_count, uint3 thread: SV_DispatchThreadID)
{
    if (!build.HoldsValues())
        return;

    uint64_t entry_count = uint64_t(build.CountLeaves()) * leaf_table_count;
    for (uint64_t entry = thread.x; entry < entry_count; entry += thread_count)
    {
        pnanovdb_leaf_handle_t leaf = build.GetLeaf(uint(entry / leaf_table_count));
        uint slot = uint(entry % leaf_table_count);
        build.WriteBackground(pnanovdb_leaf_get_table_address(build.grid_type, build.GetBuffer(), leaf, slot));
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ActivateVoxels(uniform VolumeBuildData build, uniform uint thread_count, uint3 thread: SV_DispatchThreadID)
{
    uint64_t voxel_count = build.CountVoxels();
    for (uint64_t index = thread.x; index < voxel_count; index += thread_count)
    {
        uint64_t voxel_key = build.keys.voxels[index];
        int leaf_index = FindKey(build.keys.leaves, build.CountLeaves(), voxel_key >> 9u);
        if (leaf_index < 0)
        {
            build.Report(volume_rebuild_leaf_capacity_exceeded);
            continue;
        }

        pnanovdb_leaf_handle_t leaf = build.GetLeaf(uint(leaf_index));
        build.SetMaskBit(leaf.address, PNANOVDB_LEAF_OFF_VALUE_MASK, uint(voxel_key & 511u));
        InterlockedAdd(build.leaf_active_counts[leaf_index], 1);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void FinishActiveLeaves(uniform VolumeBuildData build, uint3 thread: SV_DispatchThreadID)
{
    static const uint mask_words = 8u;
    static const uint prefix_bits = 9u;

    uint index = thread.x;
    if (index >= build.CountLeaves())
        return;

    pnanovdb_leaf_handle_t leaf = build.GetLeaf(index);
    pnanovdb_buf_t buf = build.GetBuffer();
    pnanovdb_write_uint64(buf, build.LocateLeafIndexOffset(leaf), 1u + uint64_t(build.leaf_active_starts[index]));

    uint64_t sum = CountBits(build.ReadLeafMaskWord(leaf, 0u));
    uint64_t prefix = sum;
    for (uint word = 1u; word < mask_words - 1u; ++word)
    {
        sum += CountBits(build.ReadLeafMaskWord(leaf, word));
        prefix |= sum << (prefix_bits * word);
    }
    pnanovdb_write_uint64(buf, build.LocateLeafIndexPrefix(leaf), prefix);
    FitLeafBox(build, leaf);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ResetBoxes(uniform VolumeBuildData build, uint3 thread: SV_DispatchThreadID)
{
    uint index = thread.x;
    if (index == 0u)
        build.SetEmptyBox(build.GetRoot().address);
    if (index < build.CountLowers())
        build.SetEmptyBox(build.GetLower(index).address);
    if (index < build.CountUppers())
        build.SetEmptyBox(build.GetUpper(index).address);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void GrowLowerBoxes(uniform VolumeBuildData build, uint3 thread: SV_DispatchThreadID)
{
    uint index = thread.x;
    if (index >= build.CountLeaves())
        return;

    pnanovdb_leaf_handle_t leaf = build.GetLeaf(index);
    if (build.grid_type != PNANOVDB_GRID_TYPE_ONINDEX)
        FitLeafBox(build, leaf);

    int lower_index = FindKey(build.keys.lowers, build.CountLowers(), build.keys.leaves[index] >> 12u);
    if (lower_index < 0)
        return;

    pnanovdb_buf_t buf = build.GetBuffer();
    build.GrowBox(build.GetLower(uint(lower_index)).address, pnanovdb_leaf_get_bbox_min(buf, leaf),
                  FindLeafBoxHigh(buf, leaf));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void GrowUpperBoxes(uniform VolumeBuildData build, uint3 thread: SV_DispatchThreadID)
{
    uint index = thread.x;
    if (index >= build.CountLowers())
        return;

    uint upper_index = uint(build.keys.lowers[index] >> 15u);
    if (upper_index >= build.CountUppers())
        return;

    pnanovdb_buf_t buf = build.GetBuffer();
    pnanovdb_lower_handle_t lower = build.GetLower(index);
    build.GrowBox(build.GetUpper(upper_index).address,
                  pnanovdb_lower_get_bbox_min(buf, lower), pnanovdb_lower_get_bbox_max(buf, lower));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void GrowRootBox(uniform VolumeBuildData build, uint3 thread: SV_DispatchThreadID)
{
    uint index = thread.x;
    if (index >= build.CountUppers())
        return;

    pnanovdb_buf_t buf = build.GetBuffer();
    pnanovdb_upper_handle_t upper = build.GetUpper(index);
    build.GrowBox(build.GetRoot().address, pnanovdb_upper_get_bbox_min(buf, upper),
                  pnanovdb_upper_get_bbox_max(buf, upper));
}

[shader("compute")]
[numthreads(1, 1, 1)]
void FinishWorldBox(uniform VolumeBuildData build)
{
    double largest_double = asdouble(0xffffffffu, 0x7fefffffu);
    static const int corner_count = 8;

    Vec3d low = Vec3d(largest_double);
    Vec3d high = Vec3d(-largest_double);
    if (build.CountUppers() > 0u)
    {
        pnanovdb_buf_t buf = build.GetBuffer();
        pnanovdb_root_handle_t root = build.GetRoot();
        Vec3d box[2] = { Vec3d(pnanovdb_root_get_bbox_min(buf, root)), Vec3d(pnanovdb_root_get_bbox_max(buf, root)) };
        for (int corner = 0; corner < corner_count; ++corner)
        {
            Vec3d point = Vec3d(box[(corner >> 2) & 1].x, box[(corner >> 1) & 1].y, box[corner & 1].z);
            Vec3d world = VolumeIndexToWorld(build.grid, point);
            low = min(low, world);
            high = max(high, world);
        }
    }

    pnanovdb_buf_t buf = build.GetBuffer();
    pnanovdb_grid_handle_t grid = GetVolumeGrid();
    for (uint axis = 0; axis < 3u; ++axis)
    {
        pnanovdb_grid_set_world_bbox(buf, grid, axis, low[axis]);
        pnanovdb_grid_set_world_bbox(buf, grid, 3u + axis, high[axis]);
    }
}
