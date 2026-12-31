// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#ifndef __SLANG__
#include <algorithm>
#include <cmath>

#include "chrono_compute/runtime/types/Matrix.h"
#endif

#include "chrono_compute/runtime/types/Vector.h"

namespace chrono_compute {

#ifdef __SLANG__
struct Quaternion<T : __BuiltinFloatingPointType> : IDifferentiable {
    typealias Differential = Quaternion<T>;

    T x;
    T y;
    T z;
    T w;

    [Differentiable] __init(T x, T y, T z, T w) {
        this.x = x;
        this.y = y;
        this.z = z;
        this.w = w;
    }

        [Differentiable] __init(vector<T, 3> imaginary, T real)
    {
        this.x = imaginary.x;
        this.y = imaginary.y;
        this.z = imaginary.z;
        this.w = real;
    }

    [Differentiable] __init<U : __BuiltinFloatingPointType>(Quaternion<U> other)
    {
        this.x = __realCast<T>(other.x);
        this.y = __realCast<T>(other.y);
        this.z = __realCast<T>(other.z);
        this.w = __realCast<T>(other.w);
    }

    [Differentiable] vector<T, 3> GetImaginary() { return vector<T, 3>(x, y, z); }

        [Differentiable] static Quaternion<T> dzero()
    {
        return Quaternion<T>(T(0.0), T(0.0), T(0.0), T(0.0));
    }

    [Differentiable] static Quaternion<T> dadd(Quaternion<T> a, Quaternion<T> b) {
        return Quaternion<T>(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
};

struct AxisAngle<T : __BuiltinFloatingPointType> : IDifferentiable {
    vector<T, 3> axis;
    T angle;
};

typealias Quat = Quaternion<float>;
typealias Quath = Quaternion<half>;
typealias Quatf = Quaternion<float>;
typealias Quatd = Quaternion<double>;

[Differentiable] Quaternion<T> QuatIdentity<T : __BuiltinFloatingPointType = float>()
{
    return Quaternion<T>(T(0.0), T(0.0), T(0.0), T(1.0));
}

[Differentiable] T QuatDot<T : __BuiltinFloatingPointType>(Quaternion<T> a, Quaternion<T> b)
{
    return dot(vector<T, 4>(a.x, a.y, a.z, a.w), vector<T, 4>(b.x, b.y, b.z, b.w));
}

[Differentiable] Quaternion<T> QuatNormalize<T : __BuiltinFloatingPointType>(Quaternion<T> q)
{
    vector<T, 4> unit = normalize(vector<T, 4>(q.x, q.y, q.z, q.w));
    return Quaternion<T>(unit.xyz, unit.w);
}

[Differentiable] Quaternion<T> QuatFromAxisAngle<T : __BuiltinFloatingPointType>(
    vector<T, 3> axis,
    T angle
)
{
    T half_angle = T(0.5) * angle;
    return Quaternion<T>(axis * sin(half_angle), cos(half_angle));
}

[Differentiable] AxisAngle<T> QuatToAxisAngle<T : __BuiltinFloatingPointType>(Quaternion<T> q)
{
    vector<T, 3> imaginary = q.w < T(0.0) ? -q.GetImaginary() : q.GetImaginary();
    T sine = length(imaginary);
    if (sine == T(0.0))
        return {vector<T, 3>(T(0.0)), T(0.0)};
    return {imaginary / sine, T(2.0) * atan2(sine, abs(q.w))};
}

[Differentiable] Quaternion<T> QuatInverse<T : __BuiltinFloatingPointType>(Quaternion<T> q)
{
    return Quaternion<T>(-q.GetImaginary(), q.w);
}

[Differentiable] vector<T, 3> QuatRotate<T : __BuiltinFloatingPointType>(
    Quaternion<T> q,
    vector<T, 3> v
)
{
    vector<T, 3> imaginary = q.GetImaginary();
    return v * (T(2.0) * q.w * q.w - T(1.0)) + cross(imaginary, v) * (T(2.0) * q.w) +
           imaginary * (T(2.0) * dot(imaginary, v));
}

[Differentiable] vector<T, 3> QuatRotateInverse<T : __BuiltinFloatingPointType>(
    Quaternion<T> q,
    vector<T, 3> v
)
{
    return QuatRotate(QuatInverse(q), v);
}

[Differentiable] matrix<T, 3, 3> QuatToMatrix<T : __BuiltinFloatingPointType>(Quaternion<T> q)
{
    T xx = q.x * q.x;
    T yy = q.y * q.y;
    T zz = q.z * q.z;
    T xy = q.x * q.y;
    T xz = q.x * q.z;
    T yz = q.y * q.z;
    T wx = q.w * q.x;
    T wy = q.w * q.y;
    T wz = q.w * q.z;

    return matrix<T, 3, 3>(
        vector<T, 3>(T(1.0) - T(2.0) * (yy + zz), T(2.0) * (xy - wz), T(2.0) * (xz + wy)),
        vector<T, 3>(T(2.0) * (xy + wz), T(1.0) - T(2.0) * (xx + zz), T(2.0) * (yz - wx)),
        vector<T, 3>(T(2.0) * (xz - wy), T(2.0) * (yz + wx), T(1.0) - T(2.0) * (xx + yy))
    );
}

[Differentiable] Quaternion<T> operator*
    <T : __BuiltinFloatingPointType>(Quaternion<T> a, Quaternion<T> b)
{
    vector<T, 3> first = a.GetImaginary();
    vector<T, 3> second = b.GetImaginary();
    return Quaternion<T>(
        a.w * second + b.w * first + cross(first, second), a.w * b.w - dot(first, second)
    );
}

[Differentiable] Quaternion<T> QuatFromMatrix<T : __BuiltinFloatingPointType>(matrix<T, 3, 3> m)
{
    T trace = m[0][0] + m[1][1] + m[2][2];
    T four_xx = T(1.0) + T(2.0) * m[0][0] - trace;
    T four_yy = T(1.0) + T(2.0) * m[1][1] - trace;
    T four_zz = T(1.0) + T(2.0) * m[2][2] - trace;
    T four_ww = T(1.0) + trace;

    T four_xy = m[1][0] + m[0][1];
    T four_xz = m[0][2] + m[2][0];
    T four_yz = m[2][1] + m[1][2];
    T four_xw = m[2][1] - m[1][2];
    T four_yw = m[0][2] - m[2][0];
    T four_zw = m[1][0] - m[0][1];

    T largest = max(max(four_xx, four_yy), max(four_zz, four_ww));
    vector<T, 4> scaled;
    if (largest == four_ww)
        scaled = vector<T, 4>(four_xw, four_yw, four_zw, four_ww);
    else if (largest == four_xx)
        scaled = vector<T, 4>(four_xx, four_xy, four_xz, four_xw);
    else if (largest == four_yy)
        scaled = vector<T, 4>(four_xy, four_yy, four_yz, four_yw);
    else
        scaled = vector<T, 4>(four_xz, four_yz, four_zz, four_zw);

    return QuatNormalize(Quaternion<T>(scaled.xyz, scaled.w));
}

[Differentiable] Quaternion<T> QuatFromRpy<T : __BuiltinFloatingPointType>(
    vector<T, 3> roll_pitch_yaw
)
{
    Quaternion<T> roll = QuatFromAxisAngle(vector<T, 3>(T(1.0), T(0.0), T(0.0)), roll_pitch_yaw.x);
    Quaternion<T> pitch = QuatFromAxisAngle(vector<T, 3>(T(0.0), T(1.0), T(0.0)), roll_pitch_yaw.y);
    Quaternion<T> yaw = QuatFromAxisAngle(vector<T, 3>(T(0.0), T(0.0), T(1.0)), roll_pitch_yaw.z);
    return yaw * pitch * roll;
}

[Differentiable] T FindTurnAngle<T : __BuiltinFloatingPointType>(vector<T, 2> direction)
{
    return all(direction == vector<T, 2>(T(0.0))) ? T(0.0) : atan2(direction.y, direction.x);
}

[Differentiable] T WrapTurnAngle<T : __BuiltinFloatingPointType>(T angle)
{
    T full_turn = T(2.0) * T.getPi();
    if (angle > T.getPi())
        return angle - full_turn;
    return angle < -T.getPi() ? angle + full_turn : angle;
}

[Differentiable] vector<T, 3> QuatToRpy<T : __BuiltinFloatingPointType>(Quaternion<T> q)
{
    vector<T, 2> sum_direction = vector<T, 2>(q.w - q.y, q.x + q.z);
    vector<T, 2> difference_direction = vector<T, 2>(q.w + q.y, q.z - q.x);
    T half_sum = FindTurnAngle(sum_direction);
    T half_difference = FindTurnAngle(difference_direction);

    T roll = WrapTurnAngle(half_sum - half_difference);
    T tilt = T(2.0) * atan2(length(difference_direction), length(sum_direction));
    T yaw = WrapTurnAngle(half_sum + half_difference);
    return vector<T, 3>(roll, tilt - T(0.5) * T.getPi(), yaw);
}

[Differentiable] Quaternion<T> QuatSlerp<T : __BuiltinFloatingPointType>(
    Quaternion<T> a,
    Quaternion<T> b,
    T t
)
{
    AxisAngle<T> turn = QuatToAxisAngle(QuatInverse(a) * b);
    return a * QuatFromAxisAngle(turn.axis, t * turn.angle);
}
#else
template <typename T>
struct Quaternion {
    template <typename U>
    constexpr explicit operator Quaternion<U>() const
    {
        return {static_cast<U>(x), static_cast<U>(y), static_cast<U>(z), static_cast<U>(w)};
    }

    T x;
    T y;
    T z;
    T w;
};

template <typename T>
constexpr bool operator==(const Quaternion<T>& first, const Quaternion<T>& second)
{
    return first.x == second.x && first.y == second.y && first.z == second.z && first.w == second.w;
}

template <typename T>
constexpr Quaternion<T> operator*(const Quaternion<T>& a, const Quaternion<T>& b)
{
    return {
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    };
}

template <typename T>
struct AxisAngle {
    Vector<T, 3> axis;
    T angle;
};

template <typename T = float>
constexpr Quaternion<T> QuatIdentity()
{
    return {T(0), T(0), T(0), T(1)};
}

template <typename T>
constexpr T QuatDot(const Quaternion<T>& a, const Quaternion<T>& b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

template <typename T>
constexpr Quaternion<T> QuatInverse(const Quaternion<T>& q)
{
    return {-q.x, -q.y, -q.z, q.w};
}

template <typename T>
Quaternion<T> QuatNormalize(const Quaternion<T>& q)
{
    const T length = std::sqrt(QuatDot(q, q));
    return {q.x / length, q.y / length, q.z / length, q.w / length};
}

template <typename T>
constexpr Vector<T, 3> QuatRotate(const Quaternion<T>& q, const Vector<T, 3>& v)
{
    const Vector<T, 3> imaginary = {q.x, q.y, q.z};
    return (T(2) * q.w * q.w - T(1)) * v + (T(2) * q.w) * Cross(imaginary, v) +
           (T(2) * Dot(imaginary, v)) * imaginary;
}

template <typename T>
constexpr Vector<T, 3> QuatRotateInverse(const Quaternion<T>& q, const Vector<T, 3>& v)
{
    return QuatRotate(QuatInverse(q), v);
}

template <typename T>
Quaternion<T> QuatFromAxisAngle(const Vector<T, 3>& axis, T angle)
{
    const Vector<T, 3> imaginary = std::sin(T(0.5) * angle) * axis;
    return {imaginary.x, imaginary.y, imaginary.z, std::cos(T(0.5) * angle)};
}

template <typename T>
AxisAngle<T> QuatToAxisAngle(const Quaternion<T>& q)
{
    const T side = q.w < T(0) ? T(-1) : T(1);
    const Vector<T, 3> imaginary = {side * q.x, side * q.y, side * q.z};
    const T sine = Length(imaginary);
    if (sine == T(0))
        return {{T(0), T(0), T(0)}, T(0)};
    return {(T(1) / sine) * imaginary, T(2) * std::atan2(sine, std::abs(q.w))};
}

template <typename T>
Quaternion<T> QuatSlerp(const Quaternion<T>& a, const Quaternion<T>& b, T t)
{
    const AxisAngle<T> turn = QuatToAxisAngle(QuatInverse(a) * b);
    return a * QuatFromAxisAngle(turn.axis, t * turn.angle);
}

template <typename T>
constexpr Matrix<T, 3, 3> QuatToMatrix(const Quaternion<T>& q)
{
    const T xx = q.x * q.x;
    const T yy = q.y * q.y;
    const T zz = q.z * q.z;
    const T xy = q.x * q.y;
    const T xz = q.x * q.z;
    const T yz = q.y * q.z;
    const T wx = q.w * q.x;
    const T wy = q.w * q.y;
    const T wz = q.w * q.z;

    return {{
        {T(1) - T(2) * (yy + zz), T(2) * (xy - wz), T(2) * (xz + wy)},
        {T(2) * (xy + wz), T(1) - T(2) * (xx + zz), T(2) * (yz - wx)},
        {T(2) * (xz - wy), T(2) * (yz + wx), T(1) - T(2) * (xx + yy)},
    }};
}

template <typename T>
Quaternion<T> QuatFromMatrix(const Matrix<T, 3, 3>& m)
{
    const Vector<T, 3>& x = m.rows[0];
    const Vector<T, 3>& y = m.rows[1];
    const Vector<T, 3>& z = m.rows[2];
    const T trace = x.x + y.y + z.z;
    const T four_xx = T(1) + T(2) * x.x - trace;
    const T four_yy = T(1) + T(2) * y.y - trace;
    const T four_zz = T(1) + T(2) * z.z - trace;
    const T four_ww = T(1) + trace;

    const T four_xy = y.x + x.y;
    const T four_xz = x.z + z.x;
    const T four_yz = z.y + y.z;
    const T four_xw = z.y - y.z;
    const T four_yw = x.z - z.x;
    const T four_zw = y.x - x.y;

    const T largest = std::max({four_xx, four_yy, four_zz, four_ww});
    if (largest == four_ww)
        return QuatNormalize(Quaternion<T>{four_xw, four_yw, four_zw, four_ww});
    if (largest == four_xx)
        return QuatNormalize(Quaternion<T>{four_xx, four_xy, four_xz, four_xw});
    if (largest == four_yy)
        return QuatNormalize(Quaternion<T>{four_xy, four_yy, four_yz, four_yw});
    return QuatNormalize(Quaternion<T>{four_xz, four_yz, four_zz, four_zw});
}

template <typename T>
Quaternion<T> QuatFromRpy(const Vector<T, 3>& roll_pitch_yaw)
{
    const Quaternion<T> roll = QuatFromAxisAngle({T(1), T(0), T(0)}, roll_pitch_yaw.x);
    const Quaternion<T> pitch = QuatFromAxisAngle({T(0), T(1), T(0)}, roll_pitch_yaw.y);
    const Quaternion<T> yaw = QuatFromAxisAngle({T(0), T(0), T(1)}, roll_pitch_yaw.z);
    return yaw * pitch * roll;
}

template <typename T>
Vector<T, 3> QuatToRpy(const Quaternion<T>& q)
{
    constexpr T pi = T(3.14159265358979323846);
    const auto wrap = [](T angle) {
        if (angle > pi)
            return angle - T(2) * pi;
        return angle < -pi ? angle + T(2) * pi : angle;
    };

    const T half_sum = std::atan2(q.x + q.z, q.w - q.y);
    const T half_difference = std::atan2(q.z - q.x, q.w + q.y);
    const T tilt = T(2) * std::atan2(
                              std::hypot(q.w + q.y, q.z - q.x), std::hypot(q.w - q.y, q.x + q.z)
                          );
    return {wrap(half_sum - half_difference), tilt - T(0.5) * pi, wrap(half_sum + half_difference)};
}

using Quat = Quaternion<float>;
using Quath = Quaternion<Half>;
using Quatf = Quaternion<float>;
using Quatd = Quaternion<double>;
#endif

}  // namespace chrono_compute
