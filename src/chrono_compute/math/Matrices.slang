// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Matrix.h"
#include "chrono_compute/runtime/types/Vector.h"

namespace chrono_compute {

[Differentiable]
matrix<T, 2, 2> MatrixFromCols<T : __BuiltinFloatingPointType>(vector<T, 2> a, vector<T, 2> b)
{
    return transpose(matrix<T, 2, 2>(a, b));
}

[Differentiable]
matrix<T, 3, 3> MatrixFromCols<T : __BuiltinFloatingPointType>(vector<T, 3> a, vector<T, 3> b, vector<T, 3> c)
{
    return transpose(matrix<T, 3, 3>(a, b, c));
}

[Differentiable]
matrix<T, 4, 4> MatrixFromCols<T : __BuiltinFloatingPointType>(vector<T, 4> a, vector<T, 4> b, vector<T, 4> c, vector<T, 4> d)
{
    return transpose(matrix<T, 4, 4>(a, b, c, d));
}

[Differentiable]
matrix<T, R, C> Outer<T : __BuiltinFloatingPointType, let R : int, let C : int>(vector<T, R> a, vector<T, C> b)
{
    matrix<T, R, C> result;
    [ForceUnroll]
    for (int row = 0; row < R; ++row)
        result[row] = a[row] * b;
    return result;
}

[Differentiable]
matrix<T, 3, 3> Skew<T : __BuiltinFloatingPointType>(vector<T, 3> v)
{
    return matrix<T, 3, 3>(vector<T, 3>(T(0.0), -v.z, v.y),
                           vector<T, 3>(v.z, T(0.0), -v.x),
                           vector<T, 3>(-v.y, v.x, T(0.0)));
}

[Differentiable]
matrix<T, N, N> Diag<T : __BuiltinFloatingPointType, let N : int>(vector<T, N> diagonal)
{
    matrix<T, N, N> result = matrix<T, N, N>(T(0.0));
    [ForceUnroll]
    for (int i = 0; i < N; ++i)
        result[i][i] = diagonal[i];
    return result;
}

[Differentiable]
vector<T, N> GetDiag<T : __BuiltinFloatingPointType, let N : int>(matrix<T, N, N> m)
{
    vector<T, N> diagonal;
    [ForceUnroll]
    for (int i = 0; i < N; ++i)
        diagonal[i] = m[i][i];
    return diagonal;
}

[Differentiable]
T Trace<T : __BuiltinFloatingPointType, let N : int>(matrix<T, N, N> m)
{
    return dot(GetDiag(m), vector<T, N>(T(1.0)));
}

[Differentiable]
T Ddot<T : __BuiltinFloatingPointType, let R : int, let C : int>(matrix<T, R, C> a, matrix<T, R, C> b)
{
    T sum = T(0.0);
    [ForceUnroll]
    for (int row = 0; row < R; ++row)
        sum += dot(a[row], b[row]);
    return sum;
}

[Differentiable]
T InvertOrZero<T : __BuiltinFloatingPointType>(T value)
{
    return value == T(0.0) ? T(0.0) : T(1.0) / value;
}

[Differentiable]
matrix<T, 2, 2> Inverse<T : __BuiltinFloatingPointType>(matrix<T, 2, 2> m)
{
    T scale = InvertOrZero(m[0][0] * m[1][1] - m[0][1] * m[1][0]);
    return matrix<T, 2, 2>(vector<T, 2>(m[1][1], -m[0][1]) * scale, vector<T, 2>(-m[1][0], m[0][0]) * scale);
}

[Differentiable]
matrix<T, 3, 3> Inverse<T : __BuiltinFloatingPointType>(matrix<T, 3, 3> m)
{
    vector<T, 3> first = cross(m[1], m[2]);
    vector<T, 3> second = cross(m[2], m[0]);
    vector<T, 3> third = cross(m[0], m[1]);
    T scale = InvertOrZero(dot(m[0], first));
    return MatrixFromCols(first * scale, second * scale, third * scale);
}

[Differentiable]
matrix<T, 4, 4> Inverse<T : __BuiltinFloatingPointType>(matrix<T, 4, 4> m)
{
    vector<T, 3> a = m[0].xyz;
    vector<T, 3> b = m[1].xyz;
    vector<T, 3> c = m[2].xyz;
    vector<T, 3> d = m[3].xyz;

    vector<T, 3> s = cross(a, b);
    vector<T, 3> t = cross(c, d);
    vector<T, 3> u = a * m[1].w - b * m[0].w;
    vector<T, 3> v = c * m[3].w - d * m[2].w;

    T scale = InvertOrZero(dot(s, v) + dot(t, u));
    vector<T, 3> first = cross(b, v) + t * m[1].w;
    vector<T, 3> second = cross(v, a) - t * m[0].w;
    vector<T, 3> third = cross(d, u) + s * m[3].w;
    vector<T, 3> fourth = cross(u, c) - s * m[2].w;

    return MatrixFromCols(vector<T, 4>(first, -dot(b, t)) * scale,
                          vector<T, 4>(second, dot(a, t)) * scale,
                          vector<T, 4>(third, -dot(d, s)) * scale,
                          vector<T, 4>(fourth, dot(c, s)) * scale);
}

}  // namespace chrono_compute
