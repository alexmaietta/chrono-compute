// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/math/Matrices.slang"
#include "chrono_compute/runtime/types/Quaternion.h"
#include "chrono_compute/runtime/types/Transform.h"

namespace chrono_compute {

struct TransformParts<T : __BuiltinFloatingPointType> : IDifferentiable
{
    vector<T, 3> position;
    Quaternion<T> rotation;
    vector<T, 3> scale;
}

vector<T, 3> MakeAxis<T : __BuiltinFloatingPointType>(int axis)
{
    return vector<T, 3>(T(axis == 0), T(axis == 1), T(axis == 2));
}

[Differentiable]
vector<T, 3> FindPerpendicular<T : __BuiltinFloatingPointType>(vector<T, 3> unit)
{
    bool is_mostly_x = abs(unit.x) > T(0.7);
    return normalize(cross(unit, MakeAxis<T>(is_mostly_x ? 1 : 0)));
}

[Differentiable]
Quaternion<T> QuatBetweenVectors<T : __BuiltinFloatingPointType>(vector<T, 3> a, vector<T, 3> b)
{
    vector<T, 3> first = normalize(a);
    vector<T, 3> second = normalize(b);
    vector<T, 3> middle = first + second;
    if (dot(middle, middle) <= T(1e-6))
        return Quaternion<T>(FindPerpendicular(first), T(0.0));

    vector<T, 3> halfway = normalize(middle);
    return Quaternion<T>(cross(first, halfway), dot(first, halfway));
}

[Differentiable]
Quaternion<T> QuatTwist<T : __BuiltinFloatingPointType>(vector<T, 3> axis, Quaternion<T> q)
{
    return QuatNormalize(Quaternion<T>(axis * dot(q.GetImaginary(), axis), q.w));
}

[Differentiable]
T QuatTwistAngleSigned<T : __BuiltinFloatingPointType>(vector<T, 3> axis, Quaternion<T> q)
{
    return T(2.0) * atan2(dot(axis, q.GetImaginary()), q.w);
}

[Differentiable]
T QuatTwistAngle<T : __BuiltinFloatingPointType>(vector<T, 3> axis, Quaternion<T> q)
{
    return T(2.0) * atan2(abs(dot(axis, q.GetImaginary())), q.w);
}

[Differentiable]
Quaternion<T> QuatFromEuler<T : __BuiltinFloatingPointType>(vector<T, 3> e, no_diff int i, no_diff int j, no_diff int k)
{
    vector<T, 3> first = no_diff MakeAxis<T>(i);
    vector<T, 3> second = no_diff MakeAxis<T>(j);
    vector<T, 3> third = no_diff MakeAxis<T>(k);
    return QuatFromAxisAngle(third, dot(e, third)) * QuatFromAxisAngle(second, dot(e, second)) *
           QuatFromAxisAngle(first, dot(e, first));
}

[Differentiable]
vector<T, 3> QuatToEuler<T : __BuiltinFloatingPointType>(Quaternion<T> q, no_diff int i, no_diff int j, no_diff int k)
{
    static const T locked_tilt = T(1e-6);
    bool is_proper = i == k;
    vector<T, 3> first = no_diff MakeAxis<T>(i);
    vector<T, 3> second = no_diff MakeAxis<T>(j);
    vector<T, 3> third = no_diff MakeAxis<T>(is_proper ? 3 - i - j : k);
    T handedness = no_diff dot(cross(first, second), third);

    vector<T, 3> imaginary = q.GetImaginary();
    vector<T, 2> upright = vector<T, 2>(q.w, dot(imaginary, first));
    vector<T, 2> tilted = vector<T, 2>(dot(imaginary, second), dot(imaginary, third) * handedness);
    if (!is_proper)
    {
        vector<T, 2> mixed = tilted;
        tilted = mixed + vector<T, 2>(upright.x, -upright.y);
        upright = upright + vector<T, 2>(-mixed.x, mixed.y);
    }

    T tilt = T(2.0) * atan2(length(tilted), length(upright));
    T half_sum = FindTurnAngle(upright);
    T half_difference = FindTurnAngle(tilted);

    T start_angle = T(0.0);
    T end_angle = T(0.0);
    if (tilt < locked_tilt)
        end_angle = T(2.0) * half_sum;
    else if (T.getPi() - tilt < locked_tilt)
        end_angle = T(2.0) * half_difference;
    else
    {
        start_angle = half_sum - half_difference;
        end_angle = half_sum + half_difference;
    }

    if (!is_proper)
    {
        tilt = tilt - T(0.5) * T.getPi();
        end_angle = end_angle * handedness;
    }
    return start_angle * first + tilt * second + end_angle * third;
}

[Differentiable]
matrix<T, 4, 4> TransformCompose<T : __BuiltinFloatingPointType>(vector<T, 3> position,
                                                                Quaternion<T> rotation,
                                                                vector<T, 3> scale)
{
    matrix<T, 3, 3> turn = QuatToMatrix(rotation);
    return matrix<T, 4, 4>(vector<T, 4>(turn[0] * scale, position.x),
                           vector<T, 4>(turn[1] * scale, position.y),
                           vector<T, 4>(turn[2] * scale, position.z),
                           vector<T, 4>(T(0.0), T(0.0), T(0.0), T(1.0)));
}

[Differentiable]
TransformParts<T> TransformDecompose<T : __BuiltinFloatingPointType>(matrix<T, 4, 4> m)
{
    matrix<T, 3, 3> columns = transpose(matrix<T, 3, 3>(m[0].xyz, m[1].xyz, m[2].xyz));
    vector<T, 3> scale = vector<T, 3>(length(columns[0]), length(columns[1]), length(columns[2]));
    matrix<T, 3, 3> turn = MatrixFromCols(columns[0] * InvertOrZero(scale.x),
                                          columns[1] * InvertOrZero(scale.y),
                                          columns[2] * InvertOrZero(scale.z));
    return {vector<T, 3>(m[0].w, m[1].w, m[2].w), QuatFromMatrix(turn), scale};
}

}  // namespace chrono_compute
