// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Vector.h"

namespace chrono_compute {

int Argmin<T : __BuiltinArithmeticType, let N : int>(vector<T, N> v)
{
    int smallest = 0;
    [ForceUnroll]
    for (int i = 1; i < N; ++i)
        smallest = v[i] < v[smallest] ? i : smallest;
    return smallest;
}

int Argmax<T : __BuiltinArithmeticType, let N : int>(vector<T, N> v)
{
    int largest = 0;
    [ForceUnroll]
    for (int i = 1; i < N; ++i)
        largest = v[i] > v[largest] ? i : largest;
    return largest;
}

[Differentiable]
T NormL1<T : __BuiltinFloatingPointType, let N : int>(vector<T, N> v)
{
    return dot(abs(v), vector<T, N>(T(1.0)));
}

[Differentiable]
T NormHuber<T : __BuiltinFloatingPointType, let N : int>(vector<T, N> v, no_diff T delta)
{
    T square = dot(v, v);
    if (square <= delta * delta)
        return T(0.5) * square;
    return delta * (sqrt(square) - T(0.5) * delta);
}

[Differentiable]
T NormPseudoHuber<T : __BuiltinFloatingPointType, let N : int>(vector<T, N> v, no_diff T delta)
{
    return delta * sqrt(T(1.0) + dot(v, v) / (delta * delta));
}

[Differentiable]
vector<T, N> SmoothNormalize<T : __BuiltinFloatingPointType, let N : int>(vector<T, N> v, no_diff T delta)
{
    return v / NormPseudoHuber(v, delta);
}

}  // namespace chrono_compute
