// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Quaternion.h"
#include "chrono_compute/runtime/types/Vector.h"

namespace chrono_compute {

#ifdef __SLANG__
struct Transformation<T : __BuiltinFloatingPointType> : IDifferentiable {
    typealias Differential = Transformation<T>;

    vector<T, 3> p;
    Quaternion<T> q;

    [Differentiable] __init(vector<T, 3> p, Quaternion<T> q) {
        this.p = p;
        this.q = q;
    }

        [Differentiable] __init<U : __BuiltinFloatingPointType>(Transformation<U> other)
    {
        this.p = vector<T, 3>(
            __realCast<T>(other.p.x), __realCast<T>(other.p.y), __realCast<T>(other.p.z)
        );
        this.q = Quaternion<T>(other.q);
    }

    [Differentiable] static Transformation<T> dzero() {
        return Transformation<T>(vector<T, 3>(T(0.0)), Quaternion<T>.dzero());
    }

        [Differentiable] static Transformation<T> dadd(Transformation<T> a, Transformation<T> b)
    {
        return Transformation<T>(a.p + b.p, Quaternion<T>.dadd(a.q, b.q));
    }
};

typealias Transform = Transformation<float>;
typealias Transformh = Transformation<half>;
typealias Transformf = Transformation<float>;
typealias Transformd = Transformation<double>;

[Differentiable] Transformation<T> TransformIdentity<T : __BuiltinFloatingPointType = float>()
{
    return Transformation<T>(vector<T, 3>(T(0.0)), QuatIdentity<T>());
}

[Differentiable] vector<T, 3> TransformPoint<T : __BuiltinFloatingPointType>(
    Transformation<T> t,
    vector<T, 3> point
)
{
    return QuatRotate(t.q, point) + t.p;
}

[Differentiable] vector<T, 3> TransformVector<T : __BuiltinFloatingPointType>(
    Transformation<T> t,
    vector<T, 3> vector
)
{
    return QuatRotate(t.q, vector);
}

[Differentiable] matrix<T, 4, 4> TransformToMatrix<T : __BuiltinFloatingPointType>(
    Transformation<T> t
)
{
    matrix<T, 3, 3> rotation = QuatToMatrix(t.q);
    return matrix<T, 4, 4>(
        vector<T, 4>(rotation[0], t.p.x),
        vector<T, 4>(rotation[1], t.p.y),
        vector<T, 4>(rotation[2], t.p.z),
        vector<T, 4>(T(0.0), T(0.0), T(0.0), T(1.0))
    );
}

[Differentiable] Transformation<T> TransformFromMatrix<T : __BuiltinFloatingPointType>(
    matrix<T, 4, 4> m
)
{
    matrix<T, 3, 3> rotation = matrix<T, 3, 3>(m[0].xyz, m[1].xyz, m[2].xyz);
    return Transformation<T>(vector<T, 3>(m[0].w, m[1].w, m[2].w), QuatFromMatrix(rotation));
}

[Differentiable] Transformation<T> TransformInverse<T : __BuiltinFloatingPointType>(
    Transformation<T> t
)
{
    Quaternion<T> inverse = QuatInverse(t.q);
    return Transformation<T>(-QuatRotate(inverse, t.p), inverse);
}

[Differentiable] Transformation<T> operator*
    <T : __BuiltinFloatingPointType>(Transformation<T> a, Transformation<T> b)
{
    return Transformation<T>(TransformPoint(a, b.p), a.q * b.q);
}
#else
template <typename T>
struct Transformation {
    template <typename U>
    constexpr explicit operator Transformation<U>() const
    {
        return {Vector<U, 3>(p), Quaternion<U>(q)};
    }

    Vector<T, 3> p;
    Quaternion<T> q;
};

template <typename T>
constexpr bool operator==(const Transformation<T>& first, const Transformation<T>& second)
{
    return first.p == second.p && first.q == second.q;
}

template <typename T>
constexpr Vector<T, 3> TransformPoint(const Transformation<T>& t, const Vector<T, 3>& point)
{
    return QuatRotate(t.q, point) + t.p;
}

template <typename T>
constexpr Vector<T, 3> TransformVector(const Transformation<T>& t, const Vector<T, 3>& vector)
{
    return QuatRotate(t.q, vector);
}

template <typename T>
constexpr Matrix<T, 4, 4> TransformToMatrix(const Transformation<T>& t)
{
    const Matrix<T, 3, 3> rotation = QuatToMatrix(t.q);
    const auto& [x, y, z] = rotation.rows;
    return {{
        {x.x, x.y, x.z, t.p.x},
        {y.x, y.y, y.z, t.p.y},
        {z.x, z.y, z.z, t.p.z},
        {T(0), T(0), T(0), T(1)},
    }};
}

template <typename T>
Transformation<T> TransformFromMatrix(const Matrix<T, 4, 4>& m)
{
    const auto& [x, y, z, w] = m.rows;
    const Matrix<T, 3, 3> rotation = {{{x.x, x.y, x.z}, {y.x, y.y, y.z}, {z.x, z.y, z.z}}};
    return {{x.w, y.w, z.w}, QuatFromMatrix(rotation)};
}

template <typename T>
constexpr Transformation<T> TransformInverse(const Transformation<T>& t)
{
    const Quaternion<T> inverse = QuatInverse(t.q);
    return {-QuatRotate(inverse, t.p), inverse};
}

template <typename T>
constexpr Transformation<T> operator*(const Transformation<T>& a, const Transformation<T>& b)
{
    return {TransformPoint(a, b.p), a.q * b.q};
}

using Transform = Transformation<float>;
using Transformh = Transformation<Half>;
using Transformf = Transformation<float>;
using Transformd = Transformation<double>;

template <typename T = float>
constexpr Transformation<T> TransformIdentity()
{
    return {{T(0), T(0), T(0)}, {T(0), T(0), T(0), T(1)}};
}
#endif

}  // namespace chrono_compute
