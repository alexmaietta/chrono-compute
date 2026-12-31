// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/spatial/volume/VolumeData.h"
#include "chrono_compute/spatial/volume/VolumeValues.slang"

namespace chrono_compute {

pnanovdb_grid_handle_t GetVolumeGrid()
{
    pnanovdb_grid_handle_t grid;
    grid.address.byte_offset = 0;
    return grid;
}

uint GetVolumeGridType(pnanovdb_buf_t buf)
{
    return pnanovdb_grid_get_grid_type(buf, GetVolumeGrid());
}

pnanovdb_tree_handle_t GetVolumeTree(pnanovdb_buf_t buf)
{
    return pnanovdb_grid_get_tree(buf, GetVolumeGrid());
}

pnanovdb_root_handle_t GetVolumeRoot(pnanovdb_buf_t buf)
{
    return pnanovdb_tree_get_root(buf, GetVolumeTree(buf));
}

uint64_t FindRegularVoxelIndex(pnanovdb_buf_t buf, pnanovdb_address_t value_address, pnanovdb_coord_t ijk)
{
    uint grid_type = GetVolumeGridType(buf);
    uint offset = pnanovdb_leaf_coord_to_offset(ijk);
    uint value_offset = PNANOVDB_GRID_TYPE_GET(grid_type, leaf_off_table)
        + ((PNANOVDB_GRID_TYPE_GET(grid_type, value_stride_bits) * offset) >> 3u);
    pnanovdb_address_t leaf_address = pnanovdb_address_offset_neg(value_address, value_offset);

    uint64_t first_leaf = pnanovdb_tree_get_node_offset_leaf(buf, GetVolumeTree(buf));
    uint64_t leaf_size = PNANOVDB_GRID_TYPE_GET(grid_type, leaf_size);
    uint64_t leaf = (leaf_address.byte_offset - first_leaf) / leaf_size;
    return leaf * PNANOVDB_LEAF_TABLE_COUNT + offset + 1;
}

uint64_t FindVolumeVoxelIndex(uint grid_type, pnanovdb_buf_t buf, pnanovdb_address_t value_address, pnanovdb_coord_t ijk)
{
    if (grid_type == PNANOVDB_GRID_TYPE_INDEX)
        return pnanovdb_leaf_index_get_value_index(buf, value_address, ijk);
    if (grid_type == PNANOVDB_GRID_TYPE_ONINDEX)
        return pnanovdb_leaf_onindex_get_value_index(buf, value_address, ijk);
    return FindRegularVoxelIndex(buf, value_address, ijk);
}

bool IsIndexableVoxel(uint64_t voxel_index)
{
    return voxel_index > 0 && voxel_index <= uint64_t(volume_max_indexable_voxel_count);
}

int32_t FindIndexedVoxel(uint grid_type, pnanovdb_buf_t buf, uint level, pnanovdb_address_t value_address,
                         pnanovdb_coord_t ijk)
{
    if (level != 0)
        return -1;

    uint64_t voxel_index = FindVolumeVoxelIndex(grid_type, buf, value_address, ijk);
    return IsIndexableVoxel(voxel_index) ? int32_t(voxel_index) - 1 : -1;
}

interface IVolumeAccessor
{
    associatedtype Value : IVolumeValue;

    bool IsValid();
    Value ReadSingle(pnanovdb_coord_t ijk);
    [mutating] void InitCache();
    [mutating] Value ReadCached(pnanovdb_coord_t ijk);
}

struct VolumeValueAccessor<T : IVolumeValue> : IVolumeAccessor {
    typealias Value = T;

    pnanovdb_buf_t buf;
    pnanovdb_root_handle_t root;
    pnanovdb_readaccessor_t cache;

    __init(uint64_t id)
    {
        buf = MakeNanoVdbBuffer(id);
        root = GetVolumeRoot(buf);
        pnanovdb_readaccessor_init(cache, root);
    }

    bool IsValid()
    {
        return GetVolumeGridType(buf) == T.GetGridType();
    }

    T ReadSingle(pnanovdb_coord_t ijk)
    {
        return T.Read(buf, pnanovdb_root_get_value_address(T.GetGridType(), buf, root, ijk));
    }

    [mutating] void InitCache()
    {
        pnanovdb_readaccessor_init(cache, root);
    }

    [mutating] T ReadCached(pnanovdb_coord_t ijk)
    {
        return T.Read(buf, pnanovdb_readaccessor_get_value_address(T.GetGridType(), buf, cache, ijk));
    }
}

struct VolumeIndexAccessor<T : IVolumeValue> : IVolumeAccessor {
    typealias Value = T;

    pnanovdb_buf_t buf;
    pnanovdb_root_handle_t root;
    pnanovdb_readaccessor_t cache;
    uint grid_type;
    ArrayView<T> voxel_data;
    T background;

    __init(uint64_t id, ArrayView<T> data, T background_value)
    {
        buf = MakeNanoVdbBuffer(id);
        root = GetVolumeRoot(buf);
        pnanovdb_readaccessor_init(cache, root);
        grid_type = GetVolumeGridType(buf);
        voxel_data = data;
        background = background_value;
    }

    bool IsValid()
    {
        return true;
    }

    T ReadSingle(pnanovdb_coord_t ijk)
    {
        uint level = 0;
        pnanovdb_address_t address = pnanovdb_root_get_value_address_and_level(grid_type, buf, root, ijk, level);
        return ReadVoxel(FindIndexedVoxel(grid_type, buf, level, address, ijk));
    }

    [mutating] void InitCache()
    {
        pnanovdb_readaccessor_init(cache, root);
    }

    [mutating] T ReadCached(pnanovdb_coord_t ijk)
    {
        return ReadVoxel(FindVoxelCached(ijk));
    }

    [mutating] int32_t FindVoxelCached(pnanovdb_coord_t ijk)
    {
        uint level = 0;
        pnanovdb_address_t address =
            pnanovdb_readaccessor_get_value_address_and_level(grid_type, buf, cache, ijk, level);
        return FindIndexedVoxel(grid_type, buf, level, address, ijk);
    }

    T ReadVoxel(int32_t voxel)
    {
        return voxel >= 0 ? voxel_data[voxel] : background;
    }
}

int RoundHalfAwayFromZero(float value)
{
    float whole = trunc(value);
    return int(abs(value - whole) >= 0.5f ? whole + sign(value) : whole);
}

pnanovdb_coord_t RoundToVoxel(Vec3 uvw)
{
    return int3(RoundHalfAwayFromZero(uvw.x), RoundHalfAwayFromZero(uvw.y), RoundHalfAwayFromZero(uvw.z));
}

static const int volume_corner_count = 8;

struct VolumeCorner {
    int3 offset;
    Vec3 axis_weights;
    float weight;
    Vec3 weight_gradient;

    __init(int corner, Vec3 fraction)
    {
        offset = int3((corner >> 2) & 1, (corner >> 1) & 1, corner & 1);
        Vec3 weights = select(offset == 1, fraction, 1.0f - fraction);
        Vec3 signs = Vec3(offset * 2 - 1);
        axis_weights = weights;
        weight = weights.x * weights.y * weights.z;
        weight_gradient = Vec3(signs.x * weights.y * weights.z,
                               signs.y * weights.x * weights.z,
                               signs.z * weights.x * weights.y);
    }
}

A.Value SampleVolume<A : IVolumeAccessor>(inout A accessor, Vec3 uvw, int sampling_mode)
{
    if (!accessor.IsValid())
        return A.Value.MakeZero();
    if (sampling_mode == volume_closest)
        return accessor.ReadSingle(RoundToVoxel(uvw));
    if (sampling_mode != volume_linear)
        return A.Value.MakeZero();

    Vec3 base = floor(uvw);
    int3 ijk = int3(base);
    accessor.InitCache();
    A.Value value = A.Value.MakeZero();
    for (int corner_index = 0; corner_index < volume_corner_count; ++corner_index)
    {
        VolumeCorner corner = VolumeCorner(corner_index, uvw - base);
        value = A.Value.AddWeighted(value, accessor.ReadCached(ijk + corner.offset), corner.weight);
    }
    return value;
}

A.Value SampleVolumeGradient<A : IVolumeAccessor>(
    inout A accessor, Vec3 uvw, int sampling_mode, out A.Value.Gradient gradient)
{
    gradient = A.Value.MakeZeroGradient();
    if (!accessor.IsValid())
        return A.Value.MakeZero();
    if (sampling_mode == volume_closest)
        return accessor.ReadSingle(RoundToVoxel(uvw));
    if (sampling_mode != volume_linear)
        return A.Value.MakeZero();

    Vec3 base = floor(uvw);
    int3 ijk = int3(base);
    accessor.InitCache();
    A.Value value = A.Value.MakeZero();
    for (int corner_index = 0; corner_index < volume_corner_count; ++corner_index)
    {
        VolumeCorner corner = VolumeCorner(corner_index, uvw - base);
        A.Value corner_value = accessor.ReadCached(ijk + corner.offset);
        value = A.Value.AddWeighted(value, corner_value, corner.weight);
        gradient = A.Value.AddOuter(gradient, corner_value, corner.weight_gradient);
    }
    return value;
}

}  // namespace chrono_compute
