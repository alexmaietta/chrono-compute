// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "chrono_compute/device/kernels/ptr.h"
#include "chrono_compute/device/kernels/shared.h"
#include "chrono_compute/tensor/kernels/elements.h"

namespace chrono_compute::tensor {

CHRONO_COMPUTE_GENERIC(typename T, int N) struct TensorView {
    chrono_compute::device::Ptr<T> data;
    uint shape[N];
    int64_t strides[N];

    bool Contains(const uint index[N]) CHRONO_COMPUTE_CONST {
        bool inside = true;
        for (int axis = 0; axis < N; ++axis) {
            inside = inside && index[axis] < shape[axis];
        }
        return inside;
    }

    int64_t Offset(const uint index[N]) CHRONO_COMPUTE_CONST {
        int64_t offset = 0;
        for (int axis = 0; axis < N; ++axis) {
            offset += int64_t(index[axis]) * strides[axis];
        }
        return offset;
    }

    T Load(const uint index[N]) CHRONO_COMPUTE_CONST {
        return chrono_compute::device::Load(data, Offset(index));
    }

    void Store(const uint index[N], T value) CHRONO_COMPUTE_CONST {
        chrono_compute::device::Store(data, Offset(index), value);
    }

    bool Contains(uint i) CHRONO_COMPUTE_CONST {
        static_assert(N == 1, "one index addresses a rank-1 view");
        return i < shape[0];
    }

    bool Contains(uint i, uint j) CHRONO_COMPUTE_CONST {
        static_assert(N == 2, "two indices address a rank-2 view");
        return i < shape[0] && j < shape[1];
    }

    bool Contains(uint i, uint j, uint k) CHRONO_COMPUTE_CONST {
        static_assert(N == 3, "three indices address a rank-3 view");
        return i < shape[0] && j < shape[1] && k < shape[2];
    }

    bool Contains(uint i, uint j, uint k, uint l) CHRONO_COMPUTE_CONST {
        static_assert(N == 4, "four indices address a rank-4 view");
        return i < shape[0] && j < shape[1] && k < shape[2] && l < shape[3];
    }

    int64_t Offset(uint i) CHRONO_COMPUTE_CONST {
        static_assert(N == 1, "one index addresses a rank-1 view");
        return int64_t(i) * strides[0];
    }

    int64_t Offset(uint i, uint j) CHRONO_COMPUTE_CONST {
        static_assert(N == 2, "two indices address a rank-2 view");
        return int64_t(i) * strides[0] + int64_t(j) * strides[1];
    }

    int64_t Offset(uint i, uint j, uint k) CHRONO_COMPUTE_CONST {
        static_assert(N == 3, "three indices address a rank-3 view");
        return int64_t(i) * strides[0] + int64_t(j) * strides[1] + int64_t(k) * strides[2];
    }

    int64_t Offset(uint i, uint j, uint k, uint l) CHRONO_COMPUTE_CONST {
        static_assert(N == 4, "four indices address a rank-4 view");
        return int64_t(i) * strides[0] + int64_t(j) * strides[1] + int64_t(k) * strides[2] +
               int64_t(l) * strides[3];
    }

    T Load(uint i) CHRONO_COMPUTE_CONST {
        return chrono_compute::device::Load(data, Offset(i));
    }

    T Load(uint i, uint j) CHRONO_COMPUTE_CONST {
        return chrono_compute::device::Load(data, Offset(i, j));
    }

    T Load(uint i, uint j, uint k) CHRONO_COMPUTE_CONST {
        return chrono_compute::device::Load(data, Offset(i, j, k));
    }

    T Load(uint i, uint j, uint k, uint l) CHRONO_COMPUTE_CONST {
        return chrono_compute::device::Load(data, Offset(i, j, k, l));
    }

    void Store(uint i, T value) CHRONO_COMPUTE_CONST {
        chrono_compute::device::Store(data, Offset(i), value);
    }

    void Store(uint i, uint j, T value) CHRONO_COMPUTE_CONST {
        chrono_compute::device::Store(data, Offset(i, j), value);
    }

    void Store(uint i, uint j, uint k, T value) CHRONO_COMPUTE_CONST {
        chrono_compute::device::Store(data, Offset(i, j, k), value);
    }

    void Store(uint i, uint j, uint k, uint l, T value) CHRONO_COMPUTE_CONST {
        chrono_compute::device::Store(data, Offset(i, j, k, l), value);
    }
};

CHRONO_COMPUTE_GENERIC(int N) struct ScalarView {
    TensorView<uint8_t, N> elements;
    DType type;
    uint padding;

    bool Contains(const uint index[N]) CHRONO_COMPUTE_CONST {
        return elements.Contains(index);
    }

    float Load(const uint index[N]) CHRONO_COMPUTE_CONST {
        return LoadAt(elements.Offset(index));
    }

    void Store(const uint index[N], float value) CHRONO_COMPUTE_CONST {
        StoreAt(elements.Offset(index), value);
    }

    bool Contains(uint i) CHRONO_COMPUTE_CONST {
        return elements.Contains(i);
    }

    bool Contains(uint i, uint j) CHRONO_COMPUTE_CONST {
        return elements.Contains(i, j);
    }

    bool Contains(uint i, uint j, uint k) CHRONO_COMPUTE_CONST {
        return elements.Contains(i, j, k);
    }

    bool Contains(uint i, uint j, uint k, uint l) CHRONO_COMPUTE_CONST {
        return elements.Contains(i, j, k, l);
    }

    float Load(uint i) CHRONO_COMPUTE_CONST {
        return LoadAt(elements.Offset(i));
    }

    float Load(uint i, uint j) CHRONO_COMPUTE_CONST {
        return LoadAt(elements.Offset(i, j));
    }

    float Load(uint i, uint j, uint k) CHRONO_COMPUTE_CONST {
        return LoadAt(elements.Offset(i, j, k));
    }

    float Load(uint i, uint j, uint k, uint l) CHRONO_COMPUTE_CONST {
        return LoadAt(elements.Offset(i, j, k, l));
    }

    void Store(uint i, float value) CHRONO_COMPUTE_CONST {
        StoreAt(elements.Offset(i), value);
    }

    void Store(uint i, uint j, float value) CHRONO_COMPUTE_CONST {
        StoreAt(elements.Offset(i, j), value);
    }

    void Store(uint i, uint j, uint k, float value) CHRONO_COMPUTE_CONST {
        StoreAt(elements.Offset(i, j, k), value);
    }

    void Store(uint i, uint j, uint k, uint l, float value) CHRONO_COMPUTE_CONST {
        StoreAt(elements.Offset(i, j, k, l), value);
    }

    float LoadAt(int64_t offset) CHRONO_COMPUTE_CONST {
        const uint64_t bits = kernels::LoadBits(elements.data, offset, DTypeBytes(type));
        return kernels::FloatFromBits(uint32_t(ConvertElement(bits, type, DType::Float32)));
    }

    void StoreAt(int64_t offset, float value) CHRONO_COMPUTE_CONST {
        const uint64_t bits = uint64_t(kernels::BitsFromFloat(value));
        kernels::StoreBits(elements.data, offset, DTypeBytes(type),
                           ConvertElement(bits, DType::Float32, type));
    }
};

} // namespace chrono_compute::tensor
