// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/array/OverwriteRecord.h"
#include "chrono_compute/runtime/types/ArrayView.h"

#ifdef __SLANG__
#include "chrono_compute/runtime/atomics/Atomics.slang"
#include "chrono_compute/runtime/types/Spatial.h"
#endif

namespace chrono_compute {

static const uint64_t retained_grad_tag = 1;

#ifdef __SLANG__
// clang-format off
interface IGradientElement : IDifferentiable, IAtomicElement {
    static void AddSlope(uint64_t address, Differential slope);
    static Differential NegateSlope(Differential slope);
    static Differential ReadSlope(uint64_t address);
    static void ClearSlope(uint64_t address);
}

void AddComponents<T : IAtomicElement>(uint64_t address, T value)
{
    Ptr<T.Scalar> components = Ptr<T.Scalar>(address);
    for (int component = 0; component < T.CountComponents(); ++component)
    {
        T.Scalar slope = value.GetComponent(component);
        if (!slope.equals(T.Scalar(0)))
            AddOperation.Apply(components + component, slope);
    }
}

#ifdef CHRONO_COMPUTE_DETERMINISTIC
T ReadComponents<T : IAtomicElement>(uint64_t address)
{
    Ptr<T.Scalar> components = Ptr<T.Scalar>(address);
    T value = *Ptr<T>(address);
    for (int component = 0; component < T.CountComponents(); ++component)
        value.SetComponent(component, ReadWithOwnAdds<T.Scalar>(components + component));
    return value;
}
#else
T ReadComponents<T : IAtomicElement>(uint64_t address)
{
    return *Ptr<T>(address);
}
#endif

void ClearComponents<T : IAtomicElement>(uint64_t address)
{
    Ptr<T.Scalar> components = Ptr<T.Scalar>(address);
    for (int component = 0; component < T.CountComponents(); ++component)
        ClearWithOwnAdds<T.Scalar>(components + component);
}

T NegateComponents<T : IAtomicElement>(T value)
{
    T negated = value;
    for (int component = 0; component < T.CountComponents(); ++component)
        negated.SetComponent(component, value.GetComponent(component).neg());
    return negated;
}

#define CHRONO_COMPUTE_GRADIENT_ELEMENT \
    : IGradientElement \
    { \
        static void AddSlope(uint64_t address, Differential slope) \
        { \
            AddComponents<Differential>(address, slope); \
        } \
        static Differential NegateSlope(Differential slope) \
        { \
            return NegateComponents<Differential>(slope); \
        } \
        static Differential ReadSlope(uint64_t address) \
        { \
            return ReadComponents<Differential>(address); \
        } \
        static void ClearSlope(uint64_t address) \
        { \
            ClearComponents<Differential>(address); \
        } \
    }

extension float CHRONO_COMPUTE_GRADIENT_ELEMENT
extension double CHRONO_COMPUTE_GRADIENT_ELEMENT
extension<let N : int> vector<float, N> CHRONO_COMPUTE_GRADIENT_ELEMENT
extension<let N : int> vector<double, N> CHRONO_COMPUTE_GRADIENT_ELEMENT
extension<let R : int, let C : int> matrix<float, R, C> CHRONO_COMPUTE_GRADIENT_ELEMENT
extension<let R : int, let C : int> matrix<double, R, C> CHRONO_COMPUTE_GRADIENT_ELEMENT
extension Quaternion<float> CHRONO_COMPUTE_GRADIENT_ELEMENT
extension Quaternion<double> CHRONO_COMPUTE_GRADIENT_ELEMENT
extension Transformation<float> CHRONO_COMPUTE_GRADIENT_ELEMENT
extension Transformation<double> CHRONO_COMPUTE_GRADIENT_ELEMENT
extension<let N : int> Vector<float, N> CHRONO_COMPUTE_GRADIENT_ELEMENT
extension<let N : int> Vector<double, N> CHRONO_COMPUTE_GRADIENT_ELEMENT

#undef CHRONO_COMPUTE_GRADIENT_ELEMENT

struct GradArrayView<T, let N : int = 1> {
    ArrayView<T, N> values;
    ArrayView<T, N> grads;

    property int shape[N]
    {
        get
        {
            return values.shape;
        }
    }

    bool IsWatched()
    {
        return is_backward_pass && grads.shape[0] < 0;
    }

    Ptr<OverwriteRecord> GetRecord()
    {
        return Ptr<OverwriteRecord>(uint64_t(grads.data) & ~retained_grad_tag);
    }

    bool RetainsGrad()
    {
        return (uint64_t(grads.data) & retained_grad_tag) != 0;
    }

    bool HasGrads()
    {
        return uint64_t(grads.data) != 0 && grads.shape[0] != watched_gradless_extent;
    }

    int FindElement<let K : int>(int position[K])
    {
        int element = 0;
        [ForceUnroll]
        for (int axis = 0; axis < N; ++axis)
            element = element * values.shape[axis] + (axis < K ? position[min(axis, K - 1)] : 0);

        return grads.strides[0] + element;
    }

    uint64_t LocateGrad(int position[N])
    {
        if (IsWatched())
            return LocateElement(GetRecord().grads, FindElement(position));

        return uint64_t(grads.Locate(position)) & ~retained_grad_tag;
    }

    GradArrayView<T, N - K> KeepTrailingAxes<let K : int>(int position[K])
    {
        GradArrayView<T, N - K> trailing;
        trailing.values = values.KeepTrailingAxes(position);

        trailing.grads = trailing.values;
        trailing.grads.data = nullptr;

        if (IsWatched())
        {
            trailing.grads.data = Ptr<T>(uint64_t(grads.data));
            trailing.grads.shape[0] = grads.shape[0];
            trailing.grads.strides[0] = FindElement(position);
        }
        else if (is_backward_pass && HasGrads())
            trailing.grads = grads.KeepTrailingAxes(position);

        return trailing;
    }
};

extension<T : IGradientElement, let N : int> GradArrayView<T, N>
{
    void AddGrad(int position[N], T.Differential slope)
    {
        if (HasGrads())
            T.AddSlope(LocateGrad(position), slope);
    }

    T.Differential ReadGrad(int position[N])
    {
        return HasGrads() ? T.ReadSlope(LocateGrad(position)) : T.dzero();
    }

    [BackwardDerivative(LoadBackward)]
    T Load(int position[N])
    {
        Ptr<T> element = values.Locate(position);
        if (IsWatched())
            CompareWithRecord(GetRecord(), FindElement(position), uint64_t(element), sizeof(T) / sizeof(uint));

        return *element;
    }

    void LoadBackward(int position[N], T.Differential slope)
    {
        AddGrad(position, slope);
    }

    [BackwardDerivative(StoreBackward)]
    void Store(int position[N], T value)
    {
        WriteElement(values.Locate(position), value);
    }

    void StoreBackward(int position[N], inout DifferentialPair<T> value)
    {
        value = diffPair(value.p, ReadGrad(position));
        if (HasGrads() && !RetainsGrad())
            T.ClearSlope(LocateGrad(position));
    }

    [BackwardDerivative(AccumulateBackward)]
    void Accumulate(int position[N], T value)
    {
        AtomicAdd(values.Locate(position), value);
    }

    void AccumulateBackward(int position[N], inout DifferentialPair<T> value)
    {
        value = diffPair(value.p, ReadGrad(position));
    }

    [BackwardDerivative(DeductBackward)]
    void Deduct(int position[N], T value)
    {
        AtomicSub(values.Locate(position), value);
    }

    void DeductBackward(int position[N], inout DifferentialPair<T> value)
    {
        value = diffPair(value.p, T.NegateSlope(ReadGrad(position)));
    }
}

extension<T : IGradientElement> GradArrayView<T, 1>
{
    __subscript(int i)->T
    {
        [Differentiable] get
        {
            int position[1] = { i };
            return Load(position);
        }
        [Differentiable] [nonmutating] set
        {
            int position[1] = { i };
            Store(position, newValue);
        }
    }
}

[Differentiable]
void AtomicAdd<T : IGradientElement>(no_diff GradArrayView<T, 1> array, int i, T value)
{
    int position[1] = { i };
    array.Accumulate(position, value);
}

[Differentiable]
void AtomicSub<T : IGradientElement>(no_diff GradArrayView<T, 1> array, int i, T value)
{
    int position[1] = { i };
    array.Deduct(position, value);
}

extension<T : IGradientElement> GradArrayView<T, 2>
{
    __subscript(int i, int j)->T
    {
        [Differentiable] get
        {
            int position[2] = { i, j };
            return Load(position);
        }
        [Differentiable] [nonmutating] set
        {
            int position[2] = { i, j };
            Store(position, newValue);
        }
    }
}

[Differentiable]
void AtomicAdd<T : IGradientElement>(no_diff GradArrayView<T, 2> array, int i, int j, T value)
{
    int position[2] = { i, j };
    array.Accumulate(position, value);
}

[Differentiable]
void AtomicSub<T : IGradientElement>(no_diff GradArrayView<T, 2> array, int i, int j, T value)
{
    int position[2] = { i, j };
    array.Deduct(position, value);
}

extension<T : IGradientElement> GradArrayView<T, 3>
{
    __subscript(int i, int j, int k)->T
    {
        [Differentiable] get
        {
            int position[3] = { i, j, k };
            return Load(position);
        }
        [Differentiable] [nonmutating] set
        {
            int position[3] = { i, j, k };
            Store(position, newValue);
        }
    }
}

[Differentiable]
void AtomicAdd<T : IGradientElement>(no_diff GradArrayView<T, 3> array, int i, int j, int k, T value)
{
    int position[3] = { i, j, k };
    array.Accumulate(position, value);
}

[Differentiable]
void AtomicSub<T : IGradientElement>(no_diff GradArrayView<T, 3> array, int i, int j, int k, T value)
{
    int position[3] = { i, j, k };
    array.Deduct(position, value);
}

extension<T : IGradientElement> GradArrayView<T, 4>
{
    __subscript(int i, int j, int k, int l)->T
    {
        [Differentiable] get
        {
            int position[4] = { i, j, k, l };
            return Load(position);
        }
        [Differentiable] [nonmutating] set
        {
            int position[4] = { i, j, k, l };
            Store(position, newValue);
        }
    }
}

[Differentiable]
void AtomicAdd<T : IGradientElement>(no_diff GradArrayView<T, 4> array, int i, int j, int k, int l, T value)
{
    int position[4] = { i, j, k, l };
    array.Accumulate(position, value);
}

[Differentiable]
void AtomicSub<T : IGradientElement>(no_diff GradArrayView<T, 4> array, int i, int j, int k, int l, T value)
{
    int position[4] = { i, j, k, l };
    array.Deduct(position, value);
}

int Length<T, let N : int>(GradArrayView<T, N> array)
{
    return array.shape[0];
}
// clang-format on
#else
template <typename T, int N = 1>
struct GradArrayView {
    ArrayView<T, N> values;
    ArrayView<T, N> grads;
};
#endif

}  // namespace chrono_compute
