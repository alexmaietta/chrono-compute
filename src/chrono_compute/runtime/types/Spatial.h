// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Matrix.h"
#include "chrono_compute/runtime/types/Transform.h"
#include "chrono_compute/runtime/types/Vector.h"

namespace chrono_compute {

#ifdef __SLANG__
[Differentiable] Vector<T, 6> MakeSpatialVector<T : __BuiltinFloatingPointType>(
    vector<T, 3> top,
    vector<T, 3> bottom
)
{
    Vector<T, 6> result;
    [ForceUnroll] for (int i = 0; i < 3; ++i)
    {
        result[i] = top[i];
        result[i + 3] = bottom[i];
    }
    return result;
}

[Differentiable] vector<T, 3> SpatialTop<T : __BuiltinFloatingPointType>(Vector<T, 6> a)
{
    return vector<T, 3>(a[0], a[1], a[2]);
}

[Differentiable] vector<T, 3> SpatialBottom<T : __BuiltinFloatingPointType>(Vector<T, 6> a)
{
    return vector<T, 3>(a[3], a[4], a[5]);
}

[Differentiable] Vector<T, 6> operator+
    <T : __BuiltinFloatingPointType>(Vector<T, 6> a, Vector<T, 6> b)
{
    return MakeSpatialVector(SpatialTop(a) + SpatialTop(b), SpatialBottom(a) + SpatialBottom(b));
}

[Differentiable] Vector<T, 6> operator-
    <T : __BuiltinFloatingPointType>(Vector<T, 6> a, Vector<T, 6> b)
{
    return MakeSpatialVector(SpatialTop(a) - SpatialTop(b), SpatialBottom(a) - SpatialBottom(b));
}

[Differentiable] Vector<T, 6> operator- <T : __BuiltinFloatingPointType>(Vector<T, 6> a)
{
    return MakeSpatialVector(-SpatialTop(a), -SpatialBottom(a));
}

[Differentiable] Vector<T, 6> operator* <T : __BuiltinFloatingPointType>(Vector<T, 6> a, T scale)
{
    return MakeSpatialVector(SpatialTop(a) * scale, SpatialBottom(a) * scale);
}

[Differentiable] Vector<T, 6> operator* <T : __BuiltinFloatingPointType>(T scale, Vector<T, 6> a)
{
    return a * scale;
}

[Differentiable] T SpatialDot<T : __BuiltinFloatingPointType>(Vector<T, 6> a, Vector<T, 6> b)
{
    return dot(SpatialTop(a), SpatialTop(b)) + dot(SpatialBottom(a), SpatialBottom(b));
}

[Differentiable] Vector<T, 6> operator*
    <T : __BuiltinFloatingPointType>(Matrix<T, 6, 6> m, Vector<T, 6> a)
{
    Vector<T, 6> result;
    [ForceUnroll] for (int row = 0; row < 6; ++row) result[row] = SpatialDot(m[row], a);
    return result;
}

[Differentiable] Vector<T, 6> SpatialCross<T : __BuiltinFloatingPointType>(
    Vector<T, 6> a,
    Vector<T, 6> b
)
{
    vector<T, 3> top = cross(SpatialTop(a), SpatialTop(b));
    vector<T, 3> bottom =
        cross(SpatialBottom(a), SpatialTop(b)) + cross(SpatialTop(a), SpatialBottom(b));
    return MakeSpatialVector(top, bottom);
}

[Differentiable] Vector<T, 6> SpatialCrossDual<T : __BuiltinFloatingPointType>(
    Vector<T, 6> a,
    Vector<T, 6> b
)
{
    vector<T, 3> top =
        cross(SpatialTop(a), SpatialTop(b)) + cross(SpatialBottom(a), SpatialBottom(b));
    vector<T, 3> bottom = cross(SpatialTop(a), SpatialBottom(b));
    return MakeSpatialVector(top, bottom);
}

Matrix<T, 6, 6> SpatialAdjoint<T : __BuiltinFloatingPointType>(matrix<T, 3, 3> r, matrix<T, 3, 3> s)
{
    Matrix<T, 6, 6> result;
    [ForceUnroll] for (int row = 0; row < 3; ++row)
    {
        result[row] = MakeSpatialVector(r[row], vector<T, 3>(T(0.0)));
        result[row + 3] = MakeSpatialVector(s[row], r[row]);
    }
    return result;
}

[Differentiable] vector<T, 3> VelocityAtPoint<T : __BuiltinFloatingPointType>(
    Vector<T, 6> twist,
    vector<T, 3> offset
)
{
    return SpatialBottom(twist) + cross(SpatialTop(twist), offset);
}

[Differentiable] Vector<T, 6> TransformTwist<T : __BuiltinFloatingPointType>(
    Transformation<T> t,
    Vector<T, 6> twist
)
{
    vector<T, 3> angular = QuatRotate(t.q, SpatialTop(twist));
    vector<T, 3> linear = QuatRotate(t.q, SpatialBottom(twist)) + cross(t.p, angular);
    return MakeSpatialVector(angular, linear);
}

[Differentiable] Vector<T, 6> TransformWrench<T : __BuiltinFloatingPointType>(
    Transformation<T> t,
    Vector<T, 6> wrench
)
{
    vector<T, 3> force = QuatRotate(t.q, SpatialBottom(wrench));
    vector<T, 3> torque = QuatRotate(t.q, SpatialTop(wrench)) + cross(t.p, force);
    return MakeSpatialVector(torque, force);
}
#endif

}  // namespace chrono_compute
