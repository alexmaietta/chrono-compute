// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Transform.h"

namespace chrono_compute {

interface IAtomicElement {
    associatedtype Scalar : IArithmeticAtomicable;

    static int CountComponents();
    Scalar GetComponent(int component);
    [mutating]
    void SetComponent(int component, Scalar value);
}

__generic<S : IArithmeticAtomicable, let N : int>
extension vector<S, N> : IAtomicElement {
    typealias Scalar = S;

    static int CountComponents()
    {
        return N;
    }

    S GetComponent(int component)
    {
        return this[component];
    }

    [mutating]
    void SetComponent(int component, S value)
    {
        this[component] = value;
    }
}

__generic<S : IArithmeticAtomicable, let R : int, let C : int, let L : MatrixLayoutMode>
extension matrix<S, R, C, L> : IAtomicElement {
    typealias Scalar = S;

    static int CountComponents()
    {
        return R * C;
    }

    S GetComponent(int component)
    {
        return this[component / C][component % C];
    }

    [mutating]
    void SetComponent(int component, S value)
    {
        this[component / C][component % C] = value;
    }
}

__generic<S : IArithmeticAtomicable, let N : int>
extension Vector<S, N> : IAtomicElement {
    typealias Scalar = S;

    static int CountComponents()
    {
        return N;
    }

    S GetComponent(int component)
    {
        return components[component];
    }

    [mutating]
    void SetComponent(int component, S value)
    {
        components[component] = value;
    }
}

__generic<S : __BuiltinFloatingPointType>
extension Quaternion<S> : IAtomicElement where S : IArithmeticAtomicable
{
    typealias Scalar = S;
    static const int component_count = 4;

    static int CountComponents()
    {
        return component_count;
    }

    S GetComponent(int component)
    {
        return reinterpret<S[component_count]>(this)[component];
    }

    [mutating]
    void SetComponent(int component, S value)
    {
        S components[component_count] = reinterpret<S[component_count]>(this);
        components[component] = value;
        this = reinterpret<Quaternion<S>>(components);
    }
}

__generic<S : __BuiltinFloatingPointType>
extension Transformation<S> : IAtomicElement where S : IArithmeticAtomicable
{
    typealias Scalar = S;
    static const int component_count = 7;

    static int CountComponents()
    {
        return component_count;
    }

    S GetComponent(int component)
    {
        return reinterpret<S[component_count]>(this)[component];
    }

    [mutating]
    void SetComponent(int component, S value)
    {
        S components[component_count] = reinterpret<S[component_count]>(this);
        components[component] = value;
        this = reinterpret<Transformation<S>>(components);
    }
}

#define CHRONO_COMPUTE_ATOMIC_SCALAR(Type) \
    extension Type : IAtomicElement { \
        typealias Scalar = Type; \
        static int CountComponents() { return 1; } \
        Type GetComponent(int component) { return this; } \
        [mutating] void SetComponent(int component, Type value) { this = value; } \
    }

CHRONO_COMPUTE_ATOMIC_SCALAR(int)
CHRONO_COMPUTE_ATOMIC_SCALAR(uint)
CHRONO_COMPUTE_ATOMIC_SCALAR(int64_t)
CHRONO_COMPUTE_ATOMIC_SCALAR(uint64_t)
CHRONO_COMPUTE_ATOMIC_SCALAR(float)
CHRONO_COMPUTE_ATOMIC_SCALAR(double)

#undef CHRONO_COMPUTE_ATOMIC_SCALAR

}  // namespace chrono_compute
