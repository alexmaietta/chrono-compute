// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/spatial/volume/VolumeGradients.slang"
#include "chrono_compute/spatial/volume/VolumeMap.slang"
#include "chrono_compute/spatial/volume/VolumeSampling.slang"

namespace chrono_compute {

T VolumeSample<T : IVolumeValue>(uint64_t id, Vec3 uvw, int sampling_mode)
{
    VolumeValueAccessor<T> accessor = VolumeValueAccessor<T>(id);
    return SampleVolume(accessor, uvw, sampling_mode);
}

T VolumeSampleGrad<T : IVolumeValue>(uint64_t id, Vec3 uvw, int sampling_mode, out T.Gradient grad)
{
    VolumeValueAccessor<T> accessor = VolumeValueAccessor<T>(id);
    return SampleVolumeGradient(accessor, uvw, sampling_mode, grad);
}

[Differentiable]
float VolumeSampleF(uint64_t id, Vec3 uvw, int sampling_mode)
{
    return VolumeSample<float>(id, uvw, sampling_mode);
}

int32_t VolumeSampleI(uint64_t id, Vec3 uvw)
{
    return VolumeSample<int32_t>(id, uvw, volume_closest);
}

[Differentiable]
Vec3 VolumeSampleV(uint64_t id, Vec3 uvw, int sampling_mode)
{
    return VolumeSample<Vec3>(id, uvw, sampling_mode);
}

[Differentiable]
float VolumeSampleGradF(uint64_t id, Vec3 uvw, int sampling_mode, out Vec3 grad)
{
    return VolumeSampleGrad<float>(id, uvw, sampling_mode, grad);
}

T VolumeSampleIndex<T : IVolumeValue>(uint64_t id, Vec3 uvw, int sampling_mode, ArrayView<T> voxel_data, T background)
{
    VolumeIndexAccessor<T> accessor = VolumeIndexAccessor<T>(id, voxel_data, background);
    return SampleVolume(accessor, uvw, sampling_mode);
}

T VolumeSampleGradIndex<T : IVolumeValue>(
    uint64_t id, Vec3 uvw, int sampling_mode, ArrayView<T> voxel_data, T background, out T.Gradient grad)
{
    VolumeIndexAccessor<T> accessor = VolumeIndexAccessor<T>(id, voxel_data, background);
    return SampleVolumeGradient(accessor, uvw, sampling_mode, grad);
}

T VolumeLookup<T : IVolumeValue>(uint64_t id, int i, int j, int k)
{
    VolumeValueAccessor<T> accessor = VolumeValueAccessor<T>(id);
    return accessor.IsValid() ? accessor.ReadSingle(int3(i, j, k)) : T.MakeZero();
}

float VolumeLookupF(uint64_t id, int i, int j, int k)
{
    return VolumeLookup<float>(id, i, j, k);
}

int32_t VolumeLookupI(uint64_t id, int i, int j, int k)
{
    return VolumeLookup<int32_t>(id, i, j, k);
}

Vec3 VolumeLookupV(uint64_t id, int i, int j, int k)
{
    return VolumeLookup<Vec3>(id, i, j, k);
}

int32_t VolumeLookupIndex(uint64_t id, int i, int j, int k)
{
    pnanovdb_buf_t buf = MakeNanoVdbBuffer(id);
    uint grid_type = GetVolumeGridType(buf);
    pnanovdb_coord_t ijk = int3(i, j, k);
    uint level = 0;
    pnanovdb_address_t address =
        pnanovdb_root_get_value_address_and_level(grid_type, buf, GetVolumeRoot(buf), ijk, level);
    return FindIndexedVoxel(grid_type, buf, level, address, ijk);
}

int32_t VolumeVoxelCount(uint64_t id)
{
    pnanovdb_buf_t buf = MakeNanoVdbBuffer(id);
    pnanovdb_tree_handle_t tree = GetVolumeTree(buf);
    bool counts_active_voxels = GetVolumeGridType(buf) == PNANOVDB_GRID_TYPE_ONINDEX;
    uint64_t count = counts_active_voxels
        ? pnanovdb_tree_get_voxel_count(buf, tree)
        : uint64_t(pnanovdb_tree_get_node_count_leaf(buf, tree)) * PNANOVDB_LEAF_TABLE_COUNT;
    return int32_t(min(count, uint64_t(volume_max_indexable_voxel_count)));
}

void VolumeStore<T : IVolumeValue>(uint64_t id, int i, int j, int k, T value)
{
    pnanovdb_buf_t buf = MakeNanoVdbBuffer(id);
    if (GetVolumeGridType(buf) != T.GetGridType())
        return;

    uint level = 0;
    pnanovdb_address_t address = pnanovdb_root_get_value_address_and_level(
        T.GetGridType(), buf, GetVolumeRoot(buf), int3(i, j, k), level);
    if (level == 0)
        value.Write(buf, address);
}

void VolumeStoreF(uint64_t id, int i, int j, int k, float value)
{
    VolumeStore<float>(id, i, j, k, value);
}

void VolumeStoreI(uint64_t id, int i, int j, int k, int32_t value)
{
    VolumeStore<int32_t>(id, i, j, k, value);
}

void VolumeStoreV(uint64_t id, int i, int j, int k, Vec3 value)
{
    VolumeStore<Vec3>(id, i, j, k, value);
}

}  // namespace chrono_compute
