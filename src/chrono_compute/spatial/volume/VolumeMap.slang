// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Matrix.h"
#include "chrono_compute/spatial/volume/VolumeSampling.slang"

namespace chrono_compute {

interface IVolumeMapScalar
{
    static This ReadMatrix(pnanovdb_buf_t buf, pnanovdb_map_handle_t map, uint index);
    static This ReadInverseMatrix(pnanovdb_buf_t buf, pnanovdb_map_handle_t map, uint index);
    static This ReadTranslation(pnanovdb_buf_t buf, pnanovdb_map_handle_t map, uint index);
}

// clang-format off
extension float : IVolumeMapScalar
{
    static float ReadMatrix(pnanovdb_buf_t buf, pnanovdb_map_handle_t map, uint index) { return pnanovdb_map_get_matf(buf, map, index); }
    static float ReadInverseMatrix(pnanovdb_buf_t buf, pnanovdb_map_handle_t map, uint index) { return pnanovdb_map_get_invmatf(buf, map, index); }
    static float ReadTranslation(pnanovdb_buf_t buf, pnanovdb_map_handle_t map, uint index) { return pnanovdb_map_get_vecf(buf, map, index); }
}

extension double : IVolumeMapScalar
{
    static double ReadMatrix(pnanovdb_buf_t buf, pnanovdb_map_handle_t map, uint index) { return pnanovdb_map_get_matd(buf, map, index); }
    static double ReadInverseMatrix(pnanovdb_buf_t buf, pnanovdb_map_handle_t map, uint index) { return pnanovdb_map_get_invmatd(buf, map, index); }
    static double ReadTranslation(pnanovdb_buf_t buf, pnanovdb_map_handle_t map, uint index) { return pnanovdb_map_get_vecd(buf, map, index); }
}
// clang-format on

struct VolumeMap<S : IVolumeMapScalar & __BuiltinFloatingPointType> {
    matrix<S, 3, 3> linear;
    vector<S, 3> translation;

    static VolumeMap<S> LoadIndexToWorld(uint64_t id)
    {
        pnanovdb_buf_t buf = MakeNanoVdbBuffer(id);
        pnanovdb_map_handle_t map = pnanovdb_grid_get_map(buf, GetVolumeGrid());

        VolumeMap<S> loaded;
        for (uint row = 0; row < 3; ++row)
        {
            loaded.translation[row] = S.ReadTranslation(buf, map, row);
            for (uint column = 0; column < 3; ++column)
                loaded.linear[row][column] = S.ReadMatrix(buf, map, 3 * row + column);
        }
        return loaded;
    }

    static VolumeMap<S> LoadWorldToIndex(uint64_t id)
    {
        pnanovdb_buf_t buf = MakeNanoVdbBuffer(id);
        pnanovdb_map_handle_t map = pnanovdb_grid_get_map(buf, GetVolumeGrid());

        VolumeMap<S> loaded;
        for (uint row = 0; row < 3; ++row)
        {
            loaded.translation[row] = S.ReadTranslation(buf, map, row);
            for (uint column = 0; column < 3; ++column)
                loaded.linear[row][column] = S.ReadInverseMatrix(buf, map, 3 * row + column);
        }
        return loaded;
    }

    matrix<S, 3, 3> GetLinear()
    {
        return linear;
    }

    vector<S, 3> GetTranslation()
    {
        return translation;
    }
}

[Differentiable]
Vec3 VolumeIndexToWorld(uint64_t id, Vec3 uvw)
{
    VolumeMap<float> map = VolumeMap<float>.LoadIndexToWorld(id);
    return mul(no_diff map.GetLinear(), uvw) + no_diff map.GetTranslation();
}

[Differentiable]
Vec3 VolumeWorldToIndex(uint64_t id, Vec3 xyz)
{
    VolumeMap<float> map = VolumeMap<float>.LoadWorldToIndex(id);
    return mul(no_diff map.GetLinear(), xyz - no_diff map.GetTranslation());
}

[Differentiable]
Vec3 VolumeIndexToWorldDir(uint64_t id, Vec3 uvw)
{
    return mul(no_diff VolumeMap<float>.LoadIndexToWorld(id).GetLinear(), uvw);
}

[Differentiable]
Vec3 VolumeWorldToIndexDir(uint64_t id, Vec3 xyz)
{
    return mul(no_diff VolumeMap<float>.LoadWorldToIndex(id).GetLinear(), xyz);
}

[Differentiable]
Vec3d VolumeIndexToWorld(uint64_t id, Vec3d uvw)
{
    VolumeMap<double> map = VolumeMap<double>.LoadIndexToWorld(id);
    return mul(no_diff map.GetLinear(), uvw) + no_diff map.GetTranslation();
}

[Differentiable]
Vec3d VolumeWorldToIndex(uint64_t id, Vec3d xyz)
{
    VolumeMap<double> map = VolumeMap<double>.LoadWorldToIndex(id);
    return mul(no_diff map.GetLinear(), xyz - no_diff map.GetTranslation());
}

[Differentiable]
Vec3d VolumeIndexToWorldDir(uint64_t id, Vec3d uvw)
{
    return mul(no_diff VolumeMap<double>.LoadIndexToWorld(id).GetLinear(), uvw);
}

[Differentiable]
Vec3d VolumeWorldToIndexDir(uint64_t id, Vec3d xyz)
{
    return mul(no_diff VolumeMap<double>.LoadWorldToIndex(id).GetLinear(), xyz);
}

}  // namespace chrono_compute
