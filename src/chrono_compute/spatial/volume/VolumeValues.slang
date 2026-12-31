// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Vector.h"
#include "chrono_compute/spatial/volume/NanoVdb.slang"

namespace chrono_compute {

interface IVolumeValue
{
    associatedtype Gradient;

    static uint GetGridType();
    static This Read(pnanovdb_buf_t buf, pnanovdb_address_t address);
    void Write(pnanovdb_buf_t buf, pnanovdb_address_t address);

    static This MakeZero();
    static Gradient MakeZeroGradient();
    static This AddWeighted(This sum, This value, float weight);
    static Gradient AddOuter(Gradient sum, This value, Vec3 weight_gradient);
}

interface IVolumeScalar : IVolumeValue
{
    static uint GetVectorGridType(int length);
}

extension float : IVolumeScalar
{
    typealias Gradient = vector<float, 3>;

    static uint GetGridType() { return PNANOVDB_GRID_TYPE_FLOAT; }
    static uint GetVectorGridType(int length)
    {
        if (length == 3)
            return PNANOVDB_GRID_TYPE_VEC3F;
        return length == 4 ? PNANOVDB_GRID_TYPE_VEC4F : PNANOVDB_GRID_TYPE_UNKNOWN;
    }
    static float Read(pnanovdb_buf_t buf, pnanovdb_address_t address) { return pnanovdb_read_float(buf, address); }
    void Write(pnanovdb_buf_t buf, pnanovdb_address_t address) { pnanovdb_write_float(buf, address, this); }

    static float MakeZero() { return 0.0f; }
    static Gradient MakeZeroGradient() { return Gradient(0.0f); }
    static float AddWeighted(float sum, float value, float weight) { return sum + weight * value; }
    static Gradient AddOuter(Gradient sum, float value, Vec3 weight_gradient) { return sum + value * weight_gradient; }
}

extension double : IVolumeScalar
{
    typealias Gradient = vector<double, 3>;

    static uint GetGridType() { return PNANOVDB_GRID_TYPE_DOUBLE; }
    static uint GetVectorGridType(int length)
    {
        if (length == 3)
            return PNANOVDB_GRID_TYPE_VEC3D;
        return length == 4 ? PNANOVDB_GRID_TYPE_VEC4D : PNANOVDB_GRID_TYPE_UNKNOWN;
    }
    static double Read(pnanovdb_buf_t buf, pnanovdb_address_t address) { return pnanovdb_read_double(buf, address); }
    void Write(pnanovdb_buf_t buf, pnanovdb_address_t address) { pnanovdb_write_double(buf, address, this); }

    static double MakeZero() { return 0.0; }
    static Gradient MakeZeroGradient() { return Gradient(0.0); }
    static double AddWeighted(double sum, double value, float weight) { return sum + double(weight) * value; }
    static Gradient AddOuter(Gradient sum, double value, Vec3 weight_gradient) { return sum + value * Gradient(weight_gradient); }
}

extension int32_t : IVolumeScalar
{
    typealias Gradient = vector<int32_t, 3>;

    static uint GetGridType() { return PNANOVDB_GRID_TYPE_INT32; }
    static uint GetVectorGridType(int length) { return PNANOVDB_GRID_TYPE_UNKNOWN; }
    static int32_t Read(pnanovdb_buf_t buf, pnanovdb_address_t address) { return pnanovdb_read_int32(buf, address); }
    void Write(pnanovdb_buf_t buf, pnanovdb_address_t address) { pnanovdb_write_int32(buf, address, this); }

    static int32_t MakeZero() { return 0; }
    static Gradient MakeZeroGradient() { return Gradient(0); }
    static int32_t AddWeighted(int32_t sum, int32_t value, float weight) { return sum + int32_t(weight) * value; }
    static Gradient AddOuter(Gradient sum, int32_t value, Vec3 weight_gradient)
    {
        return sum + value * Gradient(int32_t(weight_gradient.x), int32_t(weight_gradient.y), int32_t(weight_gradient.z));
    }
}

extension int64_t : IVolumeScalar
{
    typealias Gradient = vector<int64_t, 3>;

    static uint GetGridType() { return PNANOVDB_GRID_TYPE_INT64; }
    static uint GetVectorGridType(int length) { return PNANOVDB_GRID_TYPE_UNKNOWN; }
    static int64_t Read(pnanovdb_buf_t buf, pnanovdb_address_t address) { return pnanovdb_read_int64(buf, address); }
    void Write(pnanovdb_buf_t buf, pnanovdb_address_t address) { pnanovdb_write_int64(buf, address, this); }

    static int64_t MakeZero() { return 0; }
    static Gradient MakeZeroGradient() { return Gradient(0); }
    static int64_t AddWeighted(int64_t sum, int64_t value, float weight) { return sum + int64_t(weight) * value; }
    static Gradient AddOuter(Gradient sum, int64_t value, Vec3 weight_gradient)
    {
        return sum + value * Gradient(int64_t(weight_gradient.x), int64_t(weight_gradient.y), int64_t(weight_gradient.z));
    }
}

extension uint32_t : IVolumeScalar
{
    typealias Gradient = vector<uint32_t, 3>;

    static uint GetGridType() { return PNANOVDB_GRID_TYPE_UINT32; }
    static uint GetVectorGridType(int length) { return PNANOVDB_GRID_TYPE_UNKNOWN; }
    static uint32_t Read(pnanovdb_buf_t buf, pnanovdb_address_t address) { return pnanovdb_read_uint32(buf, address); }
    void Write(pnanovdb_buf_t buf, pnanovdb_address_t address) { pnanovdb_write_uint32(buf, address, this); }

    static uint32_t MakeZero() { return 0; }
    static Gradient MakeZeroGradient() { return Gradient(0); }
    static uint32_t AddWeighted(uint32_t sum, uint32_t value, float weight) { return sum + uint32_t(weight) * value; }
    static Gradient AddOuter(Gradient sum, uint32_t value, Vec3 weight_gradient)
    {
        return sum + value * Gradient(uint32_t(weight_gradient.x), uint32_t(weight_gradient.y), uint32_t(weight_gradient.z));
    }
}

extension<S : IVolumeScalar, let N : int> vector<S, N> : IVolumeValue
{
    typealias Gradient = matrix<S, N, 3>;

    static uint GetGridType() { return S.GetVectorGridType(N); }

    static vector<S, N> Read(pnanovdb_buf_t buf, pnanovdb_address_t address)
    {
        vector<S, N> value;
        for (int i = 0; i < N; ++i)
            value[i] = S.Read(buf, pnanovdb_address_offset(address, uint(i * sizeof(S))));
        return value;
    }

    void Write(pnanovdb_buf_t buf, pnanovdb_address_t address)
    {
        for (int i = 0; i < N; ++i)
            this[i].Write(buf, pnanovdb_address_offset(address, uint(i * sizeof(S))));
    }

    static vector<S, N> MakeZero() { return vector<S, N>(S.MakeZero()); }
    static Gradient MakeZeroGradient() { return Gradient(S.MakeZero()); }

    static vector<S, N> AddWeighted(vector<S, N> sum, vector<S, N> value, float weight)
    {
        for (int i = 0; i < N; ++i)
            sum[i] = S.AddWeighted(sum[i], value[i], weight);
        return sum;
    }

    static Gradient AddOuter(Gradient sum, vector<S, N> value, Vec3 weight_gradient)
    {
        for (int i = 0; i < N; ++i)
            for (int axis = 0; axis < 3; ++axis)
                sum[i][axis] = S.AddWeighted(sum[i][axis], value[i], weight_gradient[axis]);
        return sum;
    }
}

}  // namespace chrono_compute
