// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#ifndef __SLANG__
#include <cmath>
#include <type_traits>
#endif

#include "chrono_compute/runtime/types/Prelude.h"
#include "chrono_compute/runtime/types/Scalar.h"

namespace chrono_compute {

#ifdef __SLANG__
struct Vector<T, let N : int> {
    T components[N];
};

// clang-format off
#define CHRONO_COMPUTE_PLAIN_COMPONENTS \
    { \
        __subscript(int i)->T \
        { \
            get \
            { \
                return components[i]; \
            } \
            set \
            { \
                components[i] = newValue; \
            } \
        } \
    }

extension<T : __BuiltinIntegerType, let N : int> Vector<T, N> CHRONO_COMPUTE_PLAIN_COMPONENTS
extension<T, let N : int> Vector<T, N> where T == Bool CHRONO_COMPUTE_PLAIN_COMPONENTS

#undef CHRONO_COMPUTE_PLAIN_COMPONENTS
        // clang-format on

        extension<T : __BuiltinFloatingPointType, let N : int>
            Vector<T, N> : IDifferentiable
{
    typealias Differential = Vector<T, N>;

    [Differentiable] static Vector<T, N> dzero() { return no_diff MakeZero(); }

        [Differentiable] static Vector<T, N>
            dadd(Vector<T, N> a, Vector<T, N> b)
    {
        return no_diff AddComponents(a, b);
    }

    static Vector<T, N> MakeZero()
    {
        Vector<T, N> zero;
        [ForceUnroll] for (int i = 0; i < N; ++i) zero.components[i] = T(0.0);
        return zero;
    }

    static Vector<T, N> AddComponents(Vector<T, N> a, Vector<T, N> b)
    {
        Vector<T, N> sum;
        [ForceUnroll] for (int i = 0; i < N; ++i) sum.components[i] =
            a.components[i] + b.components[i];
        return sum;
    }
}

[BackwardDerivative(PickComponentBackward)] T PickComponent<
    T : __BuiltinFloatingPointType,
    let N : int>(Vector<T, N> a, no_diff int i)
{
    return a.components[i];
}

void PickComponentBackward<T : __BuiltinFloatingPointType, let N : int>(
    inout DifferentialPair<Vector<T, N>> a,
    int i,
    T.Differential slope
)
{
    Vector<T, N> slopes = Vector<T, N>.MakeZero();
    slopes.components[i] = reinterpret<T>(slope);
    a = diffPair(a.p, slopes);
}

[BackwardDerivative(ReplaceComponentBackward)] Vector<T, N> ReplaceComponent<
    T : __BuiltinFloatingPointType,
    let N : int>(Vector<T, N> a, no_diff int i, T value)
{
    Vector<T, N> replaced = a;
    replaced.components[i] = value;
    return replaced;
}

void ReplaceComponentBackward<T : __BuiltinFloatingPointType, let N : int>(
    inout DifferentialPair<Vector<T, N>> a,
    int i,
    inout DifferentialPair<T> value,
    Vector<T, N> slopes
)
{
    value = diffPair(value.p, reinterpret<T.Differential>(slopes.components[i]));
    slopes.components[i] = T(0.0);
    a = diffPair(a.p, slopes);
}

extension<T : __BuiltinFloatingPointType, let N : int> Vector<T, N>
{
    __subscript(int i)->T
    {
        [Differentiable] get { return PickComponent(this, i); }[Differentiable] set
        {
            this = ReplaceComponent(this, i, newValue);
        }
    }
}

typealias Vec2 = vector<float, 2>;
typealias Vec3 = vector<float, 3>;
typealias Vec4 = vector<float, 4>;

typealias Vec2b = vector<int8_t, 2>;
typealias Vec3b = vector<int8_t, 3>;
typealias Vec4b = vector<int8_t, 4>;

typealias Vec2ub = vector<uint8_t, 2>;
typealias Vec3ub = vector<uint8_t, 3>;
typealias Vec4ub = vector<uint8_t, 4>;

typealias Vec2s = vector<int16_t, 2>;
typealias Vec3s = vector<int16_t, 3>;
typealias Vec4s = vector<int16_t, 4>;

typealias Vec2us = vector<uint16_t, 2>;
typealias Vec3us = vector<uint16_t, 3>;
typealias Vec4us = vector<uint16_t, 4>;

typealias Vec2i = vector<int, 2>;
typealias Vec3i = vector<int, 3>;
typealias Vec4i = vector<int, 4>;

typealias Vec2ui = vector<uint, 2>;
typealias Vec3ui = vector<uint, 3>;
typealias Vec4ui = vector<uint, 4>;

typealias Vec2l = vector<int64_t, 2>;
typealias Vec3l = vector<int64_t, 3>;
typealias Vec4l = vector<int64_t, 4>;

typealias Vec2ul = vector<uint64_t, 2>;
typealias Vec3ul = vector<uint64_t, 3>;
typealias Vec4ul = vector<uint64_t, 4>;

typealias Vec2h = vector<half, 2>;
typealias Vec3h = vector<half, 3>;
typealias Vec4h = vector<half, 4>;

typealias Vec2f = vector<float, 2>;
typealias Vec3f = vector<float, 3>;
typealias Vec4f = vector<float, 4>;

typealias Vec2d = vector<double, 2>;
typealias Vec3d = vector<double, 3>;
typealias Vec4d = vector<double, 4>;

typealias SpatialVector = Vector<float, 6>;
typealias SpatialVectorh = Vector<half, 6>;
typealias SpatialVectorf = Vector<float, 6>;
typealias SpatialVectord = Vector<double, 6>;
#else
template <typename T, int N>
struct Vector {
    template <typename U>
    constexpr explicit operator Vector<U, N>() const
    {
        Vector<U, N> converted = {};
        for (int i = 0; i < N; ++i)
            converted.components[i] = static_cast<U>(components[i]);
        return converted;
    }

    T components[N];
};

template <typename T>
struct Vector<T, 2> {
    template <typename U>
    constexpr explicit operator Vector<U, 2>() const
    {
        return {static_cast<U>(x), static_cast<U>(y)};
    }

    T x;
    T y;
};

template <typename T>
struct Vector<T, 3> {
    template <typename U>
    constexpr explicit operator Vector<U, 3>() const
    {
        return {static_cast<U>(x), static_cast<U>(y), static_cast<U>(z)};
    }

    T x;
    T y;
    T z;
};

template <typename T>
struct Vector<T, 4> {
    template <typename U>
    constexpr explicit operator Vector<U, 4>() const
    {
        return {static_cast<U>(x), static_cast<U>(y), static_cast<U>(z), static_cast<U>(w)};
    }

    T x;
    T y;
    T z;
    T w;
};

template <typename T>
constexpr bool operator==(const Vector<T, 2>& first, const Vector<T, 2>& second)
{
    return first.x == second.x && first.y == second.y;
}

template <typename T>
constexpr bool operator==(const Vector<T, 3>& first, const Vector<T, 3>& second)
{
    return first.x == second.x && first.y == second.y && first.z == second.z;
}

template <typename T>
constexpr bool operator==(const Vector<T, 4>& first, const Vector<T, 4>& second)
{
    return first.x == second.x && first.y == second.y && first.z == second.z && first.w == second.w;
}

template <typename T>
constexpr Vector<T, 2> operator-(const Vector<T, 2>& v)
{
    return {-v.x, -v.y};
}

template <typename T>
constexpr Vector<T, 2> operator+(const Vector<T, 2>& a, const Vector<T, 2>& b)
{
    return {a.x + b.x, a.y + b.y};
}

template <typename T>
constexpr Vector<T, 2> operator-(const Vector<T, 2>& a, const Vector<T, 2>& b)
{
    return {a.x - b.x, a.y - b.y};
}

template <typename T>
constexpr Vector<T, 2> operator*(const Vector<T, 2>& a, const Vector<T, 2>& b)
{
    return {a.x * b.x, a.y * b.y};
}

template <typename T>
constexpr Vector<T, 2> operator/(const Vector<T, 2>& a, const Vector<T, 2>& b)
{
    return {a.x / b.x, a.y / b.y};
}

template <typename T>
constexpr Vector<T, 2> operator*(T factor, const Vector<T, 2>& v)
{
    return {factor * v.x, factor * v.y};
}

template <typename T>
constexpr Vector<T, 3> operator-(const Vector<T, 3>& v)
{
    return {-v.x, -v.y, -v.z};
}

template <typename T>
constexpr Vector<T, 3> operator+(const Vector<T, 3>& a, const Vector<T, 3>& b)
{
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

template <typename T>
constexpr Vector<T, 3> operator-(const Vector<T, 3>& a, const Vector<T, 3>& b)
{
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

template <typename T>
constexpr Vector<T, 3> operator*(const Vector<T, 3>& a, const Vector<T, 3>& b)
{
    return {a.x * b.x, a.y * b.y, a.z * b.z};
}

template <typename T>
constexpr Vector<T, 3> operator/(const Vector<T, 3>& a, const Vector<T, 3>& b)
{
    return {a.x / b.x, a.y / b.y, a.z / b.z};
}

template <typename T>
constexpr Vector<T, 3> operator*(T factor, const Vector<T, 3>& v)
{
    return {factor * v.x, factor * v.y, factor * v.z};
}

template <typename T>
constexpr Vector<T, 4> operator-(const Vector<T, 4>& v)
{
    return {-v.x, -v.y, -v.z, -v.w};
}

template <typename T>
constexpr Vector<T, 4> operator+(const Vector<T, 4>& a, const Vector<T, 4>& b)
{
    return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
}

template <typename T>
constexpr Vector<T, 4> operator-(const Vector<T, 4>& a, const Vector<T, 4>& b)
{
    return {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w};
}

template <typename T>
constexpr Vector<T, 4> operator*(const Vector<T, 4>& a, const Vector<T, 4>& b)
{
    return {a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w};
}

template <typename T>
constexpr Vector<T, 4> operator/(const Vector<T, 4>& a, const Vector<T, 4>& b)
{
    return {a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w};
}

template <typename T>
constexpr Vector<T, 4> operator*(T factor, const Vector<T, 4>& v)
{
    return {factor * v.x, factor * v.y, factor * v.z, factor * v.w};
}

template <typename T>
constexpr T Dot(const Vector<T, 2>& a, const Vector<T, 2>& b)
{
    return a.x * b.x + a.y * b.y;
}

template <typename T>
constexpr T Dot(const Vector<T, 3>& a, const Vector<T, 3>& b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

template <typename T>
constexpr T Dot(const Vector<T, 4>& a, const Vector<T, 4>& b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

template <typename T>
constexpr Vector<T, 3> Cross(const Vector<T, 3>& a, const Vector<T, 3>& b)
{
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

template <typename T>
T Length(const Vector<T, 2>& v)
{
    return std::hypot(v.x, v.y);
}

template <typename T>
T Length(const Vector<T, 3>& v)
{
    return std::hypot(v.x, v.y, v.z);
}

template <typename T>
T Length(const Vector<T, 4>& v)
{
    return std::hypot(std::hypot(v.x, v.y, v.z), v.w);
}

template <typename T, int N>
Vector<T, N> Normalize(const Vector<T, N>& v)
{
    const T length = Length(v);
    return length > T(0) ? (T(1) / length) * v : v;
}

template <typename T, typename = std::enable_if_t<std::is_floating_point_v<T>>>
constexpr T Lerp(T a, T b, T t)
{
    return (T(1) - t) * a + t * b;
}

template <typename T, int N>
constexpr Vector<T, N> Lerp(const Vector<T, N>& a, const Vector<T, N>& b, T t)
{
    return (T(1) - t) * a + t * b;
}

template <typename T>
constexpr Vector<T, 2> Min(const Vector<T, 2>& a, const Vector<T, 2>& b)
{
    return {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y};
}

template <typename T>
constexpr Vector<T, 2> Max(const Vector<T, 2>& a, const Vector<T, 2>& b)
{
    return {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y};
}

template <typename T>
constexpr Vector<T, 3> Min(const Vector<T, 3>& a, const Vector<T, 3>& b)
{
    return {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z};
}

template <typename T>
constexpr Vector<T, 3> Max(const Vector<T, 3>& a, const Vector<T, 3>& b)
{
    return {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z};
}

template <typename T>
constexpr Vector<T, 4> Min(const Vector<T, 4>& a, const Vector<T, 4>& b)
{
    return {
        a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z, a.w < b.w ? a.w : b.w
    };
}

template <typename T>
constexpr Vector<T, 4> Max(const Vector<T, 4>& a, const Vector<T, 4>& b)
{
    return {
        a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z, a.w > b.w ? a.w : b.w
    };
}

template <typename T>
constexpr T Degrees(T radians)
{
    return T(57.29577951308232) * radians;
}

template <typename T>
constexpr T Radians(T degrees)
{
    return T(0.017453292519943295) * degrees;
}

template <typename T>
constexpr Vector<T, 3> Degrees(const Vector<T, 3>& radians)
{
    return {Degrees(radians.x), Degrees(radians.y), Degrees(radians.z)};
}

template <typename T>
constexpr Vector<T, 3> Radians(const Vector<T, 3>& degrees)
{
    return {Radians(degrees.x), Radians(degrees.y), Radians(degrees.z)};
}

using Vec2 = Vector<float, 2>;
using Vec3 = Vector<float, 3>;
using Vec4 = Vector<float, 4>;

using Vec2b = Vector<int8_t, 2>;
using Vec3b = Vector<int8_t, 3>;
using Vec4b = Vector<int8_t, 4>;

using Vec2ub = Vector<uint8_t, 2>;
using Vec3ub = Vector<uint8_t, 3>;
using Vec4ub = Vector<uint8_t, 4>;

using Vec2s = Vector<int16_t, 2>;
using Vec3s = Vector<int16_t, 3>;
using Vec4s = Vector<int16_t, 4>;

using Vec2us = Vector<uint16_t, 2>;
using Vec3us = Vector<uint16_t, 3>;
using Vec4us = Vector<uint16_t, 4>;

using Vec2i = Vector<int32_t, 2>;
using Vec3i = Vector<int32_t, 3>;
using Vec4i = Vector<int32_t, 4>;

using Vec2ui = Vector<uint32_t, 2>;
using Vec3ui = Vector<uint32_t, 3>;
using Vec4ui = Vector<uint32_t, 4>;

using Vec2l = Vector<int64_t, 2>;
using Vec3l = Vector<int64_t, 3>;
using Vec4l = Vector<int64_t, 4>;

using Vec2ul = Vector<uint64_t, 2>;
using Vec3ul = Vector<uint64_t, 3>;
using Vec4ul = Vector<uint64_t, 4>;

using Vec2h = Vector<Half, 2>;
using Vec3h = Vector<Half, 3>;
using Vec4h = Vector<Half, 4>;

using Vec2f = Vector<float, 2>;
using Vec3f = Vector<float, 3>;
using Vec4f = Vector<float, 4>;

using Vec2d = Vector<double, 2>;
using Vec3d = Vector<double, 3>;
using Vec4d = Vector<double, 4>;

using SpatialVector = Vector<float, 6>;
using SpatialVectorh = Vector<Half, 6>;
using SpatialVectorf = Vector<float, 6>;
using SpatialVectord = Vector<double, 6>;
#endif

}  // namespace chrono_compute
