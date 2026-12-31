// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/DevicePointer.h"
#include "chrono_compute/runtime/types/IndexFault.h"
#include "chrono_compute/runtime/types/Prelude.h"

namespace chrono_compute {

static const int32_t indexed_array_dimension_count = 4;

#ifdef __SLANG__
// clang-format off
[ForceInline]
void WriteElement<T>(Ptr<T> address, T value)
{
    if (!is_backward_pass)
        *address = value;
}

struct ArrayView<T, let N : int = 1> {
    Ptr<T> data;
    int shape[N];
    int strides[N];

    Ptr<T> Locate<let K : int>(int position[K])
    {
        static_assert(K == N, "Index an array with one index per dimension");
#ifdef CHRONO_COMPUTE_DEBUG
        int stray_axis = FindStrayAxis(position, shape);
        if (stray_axis >= 0)
        {
            RaiseIndexFault(stray_axis, position[stray_axis], shape[stray_axis]);
            return Ptr<T>(GetIndexFaultScratch());
        }
#endif
        return Offset(MeasureOffset(position));
    }

    Ptr<T> Locate(int i)
    {
        int position[1] = { i };
        return Locate(position);
    }

    Ptr<T> Locate(int i, int j)
    {
        int position[2] = { i, j };
        return Locate(position);
    }

    Ptr<T> Locate(int i, int j, int k)
    {
        int position[3] = { i, j, k };
        return Locate(position);
    }

    Ptr<T> Locate(int i, int j, int k, int l)
    {
        int position[4] = { i, j, k, l };
        return Locate(position);
    }

    ArrayView<T, N - K> KeepTrailingAxes<let K : int>(int position[K])
    {
        static_assert(K < N, "Index an array with at most one index per dimension");
        ArrayView<T, N - K> trailing;
        trailing.data = Offset(MeasureOffset(position));
        [ForceUnroll]
        for (int axis = 0; axis < N - K; ++axis)
        {
            trailing.shape[axis] = shape[K + axis];
            trailing.strides[axis] = strides[K + axis];
        }
#ifdef CHRONO_COMPUTE_DEBUG
        int stray_axis = FindStrayAxis(position, shape);
        if (stray_axis >= 0)
        {
            RaiseIndexFault(stray_axis, position[stray_axis], shape[stray_axis]);
            trailing.data = Ptr<T>(GetIndexFaultScratch());
            [ForceUnroll]
            for (int axis = 0; axis < N - K; ++axis)
                trailing.shape[axis] = 0;
        }
#endif
        return trailing;
    }

    int64_t MeasureOffset<let K : int>(int position[K])
    {
        int64_t offset = 0;
        [ForceUnroll]
        for (int axis = 0; axis < K; ++axis)
            offset += int64_t(position[axis]) * strides[axis];
        return offset;
    }

    Ptr<T> Offset(int64_t bytes)
    {
        return Ptr<T>(uint64_t(data) + uint64_t(bytes));
    }
};

extension<T, let N : int> ArrayView<T, N>
{
    __subscript(int i)->ArrayView<T, N - 1>
    {
        get
        {
            int position[1] = { i };
            return KeepTrailingAxes<1>(position);
        }
    }

    __subscript(int i, int j)->ArrayView<T, N - 2>
    {
        get
        {
            int position[2] = { i, j };
            return KeepTrailingAxes<2>(position);
        }
    }

    __subscript(int i, int j, int k)->ArrayView<T, N - 3>
    {
        get
        {
            int position[3] = { i, j, k };
            return KeepTrailingAxes<3>(position);
        }
    }
}

extension<T> ArrayView<T, 1>
{
    __subscript(int i)->T
    {
        get
        {
            return *Locate(i);
        }
        [nonmutating] set
        {
            WriteElement(Locate(i), newValue);
        }
    }
}

extension<T> ArrayView<T, 2>
{
    __subscript(int i, int j)->T
    {
        get
        {
            return *Locate(i, j);
        }
        [nonmutating] set
        {
            WriteElement(Locate(i, j), newValue);
        }
    }
}

extension<T> ArrayView<T, 3>
{
    __subscript(int i, int j, int k)->T
    {
        get
        {
            return *Locate(i, j, k);
        }
        [nonmutating] set
        {
            WriteElement(Locate(i, j, k), newValue);
        }
    }
}

extension<T> ArrayView<T, 4>
{
    __subscript(int i, int j, int k, int l)->T
    {
        get
        {
            return *Locate(i, j, k, l);
        }
        [nonmutating] set
        {
            WriteElement(Locate(i, j, k, l), newValue);
        }
    }
}

int Length<T, let N : int>(ArrayView<T, N> array)
{
    return array.shape[0];
}

struct IndexedArrayView<T, let N : int = 1> {
    ArrayView<T, N> data;
    uint64_t indices[indexed_array_dimension_count];
    int shape[indexed_array_dimension_count];

    __subscript(int i)->T
    {
        get
        {
            int position[1] = { i };
            return *Locate(position);
        }
        [nonmutating] set
        {
            int position[1] = { i };
            WriteElement(Locate(position), newValue);
        }
    }

    __subscript(int i, int j)->T
    {
        get
        {
            int position[2] = { i, j };
            return *Locate(position);
        }
        [nonmutating] set
        {
            int position[2] = { i, j };
            WriteElement(Locate(position), newValue);
        }
    }

    __subscript(int i, int j, int k)->T
    {
        get
        {
            int position[3] = { i, j, k };
            return *Locate(position);
        }
        [nonmutating] set
        {
            int position[3] = { i, j, k };
            WriteElement(Locate(position), newValue);
        }
    }

    __subscript(int i, int j, int k, int l)->T
    {
        get
        {
            int position[4] = { i, j, k, l };
            return *Locate(position);
        }
        [nonmutating] set
        {
            int position[4] = { i, j, k, l };
            WriteElement(Locate(position), newValue);
        }
    }

    Ptr<T> Locate<let K : int>(int position[K])
    {
        static_assert(K == N, "Index an array with one index per dimension");
#ifdef CHRONO_COMPUTE_DEBUG
        int stray_axis = FindStrayAxis(position, shape);
        if (stray_axis >= 0)
        {
            RaiseIndexFault(stray_axis, position[stray_axis], shape[stray_axis]);
            return Ptr<T>(GetIndexFaultScratch());
        }
#endif
        int mapped[K];
        [ForceUnroll]
        for (int axis = 0; axis < K; ++axis)
            mapped[axis] = Ptr<int>(indices[axis])[position[axis]];
        return data.Locate(mapped);
    }
};

int Length<T, let N : int>(IndexedArrayView<T, N> array)
{
    return array.shape[0];
}
// clang-format on
#else
template <typename T, int N = 1>
struct ArrayView {
    DevicePointer<T> data;
    int32_t shape[N];
    int32_t strides[N];
};

template <typename T, int N = 1>
struct IndexedArrayView {
    ArrayView<T, N> data;
    uint64_t indices[indexed_array_dimension_count];
    int32_t shape[indexed_array_dimension_count];
};
#endif

}  // namespace chrono_compute
