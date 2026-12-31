// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/atomics/AtomicElements.slang"
#include "chrono_compute/runtime/atomics/AtomicOperations.slang"

namespace chrono_compute {

T UpdateComponents<T : IAtomicElement, Operation : IAtomicOperation>(Ptr<T> address, T value)
{
    if (is_backward_pass)
        return *address;

    Ptr<T.Scalar> components = Ptr<T.Scalar>(uint64_t(address));
    T old = value;
    for (int component = 0; component < T.CountComponents(); ++component)
    {
        T.Scalar update = value.GetComponent(component);
        old.SetComponent(component, Operation.Apply(components + component, update));
    }
    return old;
}

T UpdateBitComponents<T : IAtomicElement, Operation : IAtomicBitOperation>(Ptr<T> address, T value)
    where T.Scalar : IBitAtomicable
{
    if (is_backward_pass)
        return *address;

    Ptr<T.Scalar> components = Ptr<T.Scalar>(uint64_t(address));
    T old = value;
    for (int component = 0; component < T.CountComponents(); ++component)
    {
        T.Scalar update = value.GetComponent(component);
        old.SetComponent(component, Operation.Apply(components + component, update));
    }
    return old;
}

T CompareExchangeComponents<T : IAtomicElement>(Ptr<T> address, T compare, T value)
{
    if (is_backward_pass)
        return *address;

    Ptr<T.Scalar> components = Ptr<T.Scalar>(uint64_t(address));
    T old = value;
    for (int component = 0; component < T.CountComponents(); ++component)
    {
        T.Scalar expected = compare.GetComponent(component);
        T.Scalar update = value.GetComponent(component);
        old.SetComponent(component, CompareExchange(components + component, expected, update));
    }
    return old;
}

T AtomicAdd<T : IAtomicElement>(Ptr<T> address, T value)
{
    return UpdateComponents<T, AddOperation>(address, value);
}

T AtomicAdd<T : IAtomicElement>(ArrayView<T> array, int i, T value)
{
    return AtomicAdd(array.Locate(i), value);
}

T AtomicAdd<T : IAtomicElement>(ArrayView<T, 2> array, int i, int j, T value)
{
    return AtomicAdd(array.Locate(i, j), value);
}

T AtomicAdd<T : IAtomicElement>(ArrayView<T, 3> array, int i, int j, int k, T value)
{
    return AtomicAdd(array.Locate(i, j, k), value);
}

T AtomicAdd<T : IAtomicElement>(ArrayView<T, 4> array, int i, int j, int k, int l, T value)
{
    return AtomicAdd(array.Locate(i, j, k, l), value);
}

T AtomicSub<T : IAtomicElement>(Ptr<T> address, T value)
{
    return UpdateComponents<T, SubOperation>(address, value);
}

T AtomicSub<T : IAtomicElement>(ArrayView<T> array, int i, T value)
{
    return AtomicSub(array.Locate(i), value);
}

T AtomicSub<T : IAtomicElement>(ArrayView<T, 2> array, int i, int j, T value)
{
    return AtomicSub(array.Locate(i, j), value);
}

T AtomicSub<T : IAtomicElement>(ArrayView<T, 3> array, int i, int j, int k, T value)
{
    return AtomicSub(array.Locate(i, j, k), value);
}

T AtomicSub<T : IAtomicElement>(ArrayView<T, 4> array, int i, int j, int k, int l, T value)
{
    return AtomicSub(array.Locate(i, j, k, l), value);
}

T AtomicMin<T : IAtomicElement>(Ptr<T> address, T value)
{
    return UpdateComponents<T, MinOperation>(address, value);
}

T AtomicMin<T : IAtomicElement>(ArrayView<T> array, int i, T value)
{
    return AtomicMin(array.Locate(i), value);
}

T AtomicMin<T : IAtomicElement>(ArrayView<T, 2> array, int i, int j, T value)
{
    return AtomicMin(array.Locate(i, j), value);
}

T AtomicMin<T : IAtomicElement>(ArrayView<T, 3> array, int i, int j, int k, T value)
{
    return AtomicMin(array.Locate(i, j, k), value);
}

T AtomicMin<T : IAtomicElement>(ArrayView<T, 4> array, int i, int j, int k, int l, T value)
{
    return AtomicMin(array.Locate(i, j, k, l), value);
}

T AtomicMax<T : IAtomicElement>(Ptr<T> address, T value)
{
    return UpdateComponents<T, MaxOperation>(address, value);
}

T AtomicMax<T : IAtomicElement>(ArrayView<T> array, int i, T value)
{
    return AtomicMax(array.Locate(i), value);
}

T AtomicMax<T : IAtomicElement>(ArrayView<T, 2> array, int i, int j, T value)
{
    return AtomicMax(array.Locate(i, j), value);
}

T AtomicMax<T : IAtomicElement>(ArrayView<T, 3> array, int i, int j, int k, T value)
{
    return AtomicMax(array.Locate(i, j, k), value);
}

T AtomicMax<T : IAtomicElement>(ArrayView<T, 4> array, int i, int j, int k, int l, T value)
{
    return AtomicMax(array.Locate(i, j, k, l), value);
}

T AtomicExch<T : IAtomicElement>(Ptr<T> address, T value)
{
    return UpdateComponents<T, ExchOperation>(address, value);
}

T AtomicExch<T : IAtomicElement>(ArrayView<T> array, int i, T value)
{
    return AtomicExch(array.Locate(i), value);
}

T AtomicExch<T : IAtomicElement>(ArrayView<T, 2> array, int i, int j, T value)
{
    return AtomicExch(array.Locate(i, j), value);
}

T AtomicExch<T : IAtomicElement>(ArrayView<T, 3> array, int i, int j, int k, T value)
{
    return AtomicExch(array.Locate(i, j, k), value);
}

T AtomicExch<T : IAtomicElement>(ArrayView<T, 4> array, int i, int j, int k, int l, T value)
{
    return AtomicExch(array.Locate(i, j, k, l), value);
}

T AtomicCas<T : IAtomicElement>(Ptr<T> address, T compare, T value)
{
    return CompareExchangeComponents(address, compare, value);
}

T AtomicCas<T : IAtomicElement>(ArrayView<T> array, int i, T compare, T value)
{
    return AtomicCas(array.Locate(i), compare, value);
}

T AtomicCas<T : IAtomicElement>(ArrayView<T, 2> array, int i, int j, T compare, T value)
{
    return AtomicCas(array.Locate(i, j), compare, value);
}

T AtomicCas<T : IAtomicElement>(ArrayView<T, 3> array, int i, int j, int k, T compare, T value)
{
    return AtomicCas(array.Locate(i, j, k), compare, value);
}

T AtomicCas<T : IAtomicElement>(
    ArrayView<T, 4> array,
    int i,
    int j,
    int k,
    int l,
    T compare,
    T value)
{
    return AtomicCas(array.Locate(i, j, k, l), compare, value);
}

T AtomicAnd<T : IAtomicElement>(Ptr<T> address, T value)
    where T.Scalar : IBitAtomicable
{
    return UpdateBitComponents<T, AndOperation>(address, value);
}

T AtomicAnd<T : IAtomicElement>(ArrayView<T> array, int i, T value)
    where T.Scalar : IBitAtomicable
{
    return AtomicAnd(array.Locate(i), value);
}

T AtomicAnd<T : IAtomicElement>(ArrayView<T, 2> array, int i, int j, T value)
    where T.Scalar : IBitAtomicable
{
    return AtomicAnd(array.Locate(i, j), value);
}

T AtomicAnd<T : IAtomicElement>(ArrayView<T, 3> array, int i, int j, int k, T value)
    where T.Scalar : IBitAtomicable
{
    return AtomicAnd(array.Locate(i, j, k), value);
}

T AtomicAnd<T : IAtomicElement>(ArrayView<T, 4> array, int i, int j, int k, int l, T value)
    where T.Scalar : IBitAtomicable
{
    return AtomicAnd(array.Locate(i, j, k, l), value);
}

T AtomicOr<T : IAtomicElement>(Ptr<T> address, T value)
    where T.Scalar : IBitAtomicable
{
    return UpdateBitComponents<T, OrOperation>(address, value);
}

T AtomicOr<T : IAtomicElement>(ArrayView<T> array, int i, T value)
    where T.Scalar : IBitAtomicable
{
    return AtomicOr(array.Locate(i), value);
}

T AtomicOr<T : IAtomicElement>(ArrayView<T, 2> array, int i, int j, T value)
    where T.Scalar : IBitAtomicable
{
    return AtomicOr(array.Locate(i, j), value);
}

T AtomicOr<T : IAtomicElement>(ArrayView<T, 3> array, int i, int j, int k, T value)
    where T.Scalar : IBitAtomicable
{
    return AtomicOr(array.Locate(i, j, k), value);
}

T AtomicOr<T : IAtomicElement>(ArrayView<T, 4> array, int i, int j, int k, int l, T value)
    where T.Scalar : IBitAtomicable
{
    return AtomicOr(array.Locate(i, j, k, l), value);
}

T AtomicXor<T : IAtomicElement>(Ptr<T> address, T value)
    where T.Scalar : IBitAtomicable
{
    return UpdateBitComponents<T, XorOperation>(address, value);
}

T AtomicXor<T : IAtomicElement>(ArrayView<T> array, int i, T value)
    where T.Scalar : IBitAtomicable
{
    return AtomicXor(array.Locate(i), value);
}

T AtomicXor<T : IAtomicElement>(ArrayView<T, 2> array, int i, int j, T value)
    where T.Scalar : IBitAtomicable
{
    return AtomicXor(array.Locate(i, j), value);
}

T AtomicXor<T : IAtomicElement>(ArrayView<T, 3> array, int i, int j, int k, T value)
    where T.Scalar : IBitAtomicable
{
    return AtomicXor(array.Locate(i, j, k), value);
}

T AtomicXor<T : IAtomicElement>(ArrayView<T, 4> array, int i, int j, int k, int l, T value)
    where T.Scalar : IBitAtomicable
{
    return AtomicXor(array.Locate(i, j, k, l), value);
}

}  // namespace chrono_compute
