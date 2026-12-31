// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Matrix.h"
#include "chrono_compute/runtime/types/Vector.h"

namespace chrono_compute {

interface IJet
{
    static This MakeConstant(float value);
    static This MakeVariable(float value, int axis);

    float GetValue();
    This Add(This other);
    This Scale(float factor);
    This Multiply(This other);
    This Lift(float lifted, float slope, float curvature);
}

struct Jet<let N : int> : IJet
{
    float value;
    Vector<float, N> gradient;

    static Jet<N> MakeConstant(float value)
    {
        return { value, Vector<float, N>.MakeZero() };
    }

    static Jet<N> MakeVariable(float value, int axis)
    {
        Jet<N> variable = MakeConstant(value);
        variable.gradient.components[axis] = 1.0;
        return variable;
    }

    float GetValue()
    {
        return value;
    }

    Jet<N> Combine(Jet<N> other, float combined, float slope, float other_slope)
    {
        Jet<N> result;
        result.value = combined;
        [ForceUnroll]
        for (int i = 0; i < N; ++i)
            result.gradient.components[i] = slope * gradient.components[i] + other_slope * other.gradient.components[i];
        return result;
    }

    Jet<N> Add(Jet<N> other)
    {
        return Combine(other, value + other.value, 1.0, 1.0);
    }

    Jet<N> Multiply(Jet<N> other)
    {
        return Combine(other, value * other.value, other.value, value);
    }

    Jet<N> Scale(float factor)
    {
        return Lift(factor * value, factor, 0.0);
    }

    Jet<N> Lift(float lifted, float slope, float curvature)
    {
        Jet<N> result;
        result.value = lifted;
        [ForceUnroll]
        for (int i = 0; i < N; ++i)
            result.gradient.components[i] = slope * gradient.components[i];
        return result;
    }
}

struct Jet2<let N : int> : IJet
{
    Jet<N> first;
    Matrix<float, N, N> hessian;

    property float value
    {
        get { return first.value; }
    }

    property Vector<float, N> gradient
    {
        get { return first.gradient; }
    }

    static Jet2<N> MakeConstant(float value)
    {
        Jet2<N> constant;
        constant.first = Jet<N>.MakeConstant(value);
        [ForceUnroll]
        for (int row = 0; row < N; ++row)
            constant.hessian[row] = Vector<float, N>.MakeZero();
        return constant;
    }

    static Jet2<N> MakeVariable(float value, int axis)
    {
        Jet2<N> variable = MakeConstant(value);
        variable.first = Jet<N>.MakeVariable(value, axis);
        return variable;
    }

    float GetValue()
    {
        return first.value;
    }

    Jet2<N> Add(Jet2<N> other)
    {
        Jet2<N> sum;
        sum.first = first.Add(other.first);
        [ForceUnroll]
        for (int row = 0; row < N; ++row)
            [ForceUnroll]
            for (int column = 0; column < N; ++column)
                sum.hessian[row, column] = hessian[row, column] + other.hessian[row, column];
        return sum;
    }

    Jet2<N> Multiply(Jet2<N> other)
    {
        Jet2<N> product;
        product.first = first.Multiply(other.first);
        [ForceUnroll]
        for (int row = 0; row < N; ++row)
            [ForceUnroll]
            for (int column = 0; column < N; ++column)
            {
                float own = other.value * hessian[row, column] + value * other.hessian[row, column];
                float mixed = first.gradient.components[row] * other.first.gradient.components[column] +
                              other.first.gradient.components[row] * first.gradient.components[column];
                product.hessian[row, column] = own + mixed;
            }
        return product;
    }

    Jet2<N> Scale(float factor)
    {
        Jet2<N> scaled;
        scaled.first = first.Scale(factor);
        [ForceUnroll]
        for (int row = 0; row < N; ++row)
            [ForceUnroll]
            for (int column = 0; column < N; ++column)
                scaled.hessian[row, column] = factor * hessian[row, column];
        return scaled;
    }

    Jet2<N> Lift(float lifted, float slope, float curvature)
    {
        Jet2<N> result;
        result.first = first.Lift(lifted, slope, curvature);
        [ForceUnroll]
        for (int row = 0; row < N; ++row)
            [ForceUnroll]
            for (int column = 0; column < N; ++column)
            {
                float outer = first.gradient.components[row] * first.gradient.components[column];
                result.hessian[row, column] = slope * hessian[row, column] + curvature * outer;
            }
        return result;
    }
}

J operator+<J : IJet>(J a, J b)
{
    return a.Add(b);
}

J operator+<J : IJet>(J a, float b)
{
    return a.Lift(a.GetValue() + b, 1.0, 0.0);
}

J operator+<J : IJet>(float a, J b)
{
    return b + a;
}

J operator-<J : IJet>(J a)
{
    return a.Scale(-1.0);
}

J operator-<J : IJet>(J a, J b)
{
    return a.Add(-b);
}

J operator-<J : IJet>(J a, float b)
{
    return a + -b;
}

J operator-<J : IJet>(float a, J b)
{
    return -b + a;
}

J operator*<J : IJet>(J a, J b)
{
    return a.Multiply(b);
}

J operator*<J : IJet>(J a, float b)
{
    return a.Scale(b);
}

J operator*<J : IJet>(float a, J b)
{
    return b.Scale(a);
}

J operator/<J : IJet>(float a, J b)
{
    float inverse = 1.0 / b.GetValue();
    float quotient = a * inverse;
    return b.Lift(quotient, -quotient * inverse, 2.0 * quotient * inverse * inverse);
}

J operator/<J : IJet>(J a, J b)
{
    return a.Multiply(1.0 / b);
}

J operator/<J : IJet>(J a, float b)
{
    return a.Scale(1.0 / b);
}

J Sqrt<J : IJet>(J x)
{
    float root = sqrt(x.GetValue());
    float slope = 0.5 / root;
    return x.Lift(root, slope, -0.5 * slope / x.GetValue());
}

J Exp<J : IJet>(J x)
{
    float power = exp(x.GetValue());
    return x.Lift(power, power, power);
}

J Log<J : IJet>(J x)
{
    float inverse = 1.0 / x.GetValue();
    return x.Lift(log(x.GetValue()), inverse, -inverse * inverse);
}

J Sin<J : IJet>(J x)
{
    float sine = sin(x.GetValue());
    return x.Lift(sine, cos(x.GetValue()), -sine);
}

J Cos<J : IJet>(J x)
{
    float cosine = cos(x.GetValue());
    return x.Lift(cosine, -sin(x.GetValue()), -cosine);
}

J Tan<J : IJet>(J x)
{
    float tangent = tan(x.GetValue());
    float slope = 1.0 + tangent * tangent;
    return x.Lift(tangent, slope, 2.0 * tangent * slope);
}

J Asin<J : IJet>(J x)
{
    float value = x.GetValue();
    float slope = 1.0 / sqrt((1.0 - value) * (1.0 + value));
    return x.Lift(asin(value), slope, value * slope * slope * slope);
}

J Atan<J : IJet>(J x)
{
    float value = x.GetValue();
    float slope = 1.0 / (1.0 + value * value);
    return x.Lift(atan(value), slope, -2.0 * value * slope * slope);
}

J Abs<J : IJet>(J x)
{
    return x.Lift(abs(x.GetValue()), x.GetValue() < 0.0 ? -1.0 : 1.0, 0.0);
}

J Acos<J : IJet>(J x)
{
    return 0.5 * float.getPi() - Asin(x);
}

J Atan2<J : IJet>(J y, J x)
{
    J across = x.GetValue() * y - y.GetValue() * x;
    J along = x.GetValue() * x + y.GetValue() * y;
    return Atan(across / along) + atan2(y.GetValue(), x.GetValue());
}

J Pow<J : IJet>(J x, float exponent)
{
    float value = x.GetValue();
    float slope = exponent * pow(value, exponent - 1.0);
    float curvature = exponent * (exponent - 1.0) * pow(value, exponent - 2.0);
    return x.Lift(pow(value, exponent), slope, curvature);
}

J Min<J : IJet>(J a, J b)
{
    return b.GetValue() < a.GetValue() ? b : a;
}

J Max<J : IJet>(J a, J b)
{
    return b.GetValue() > a.GetValue() ? b : a;
}

struct JetVec3<J : IJet>
{
    J x;
    J y;
    J z;

    static JetVec3<J> MakeConstant(Vec3 value)
    {
        return { J.MakeConstant(value.x), J.MakeConstant(value.y), J.MakeConstant(value.z) };
    }

    static JetVec3<J> MakeVariable(Vec3 value, int first_axis)
    {
        return {
            J.MakeVariable(value.x, first_axis),
            J.MakeVariable(value.y, first_axis + 1),
            J.MakeVariable(value.z, first_axis + 2)
        };
    }

    Vec3 GetValue()
    {
        return Vec3(x.GetValue(), y.GetValue(), z.GetValue());
    }
}

JetVec3<J> operator+<J : IJet>(JetVec3<J> a, JetVec3<J> b)
{
    return { a.x + b.x, a.y + b.y, a.z + b.z };
}

JetVec3<J> operator-<J : IJet>(JetVec3<J> a, JetVec3<J> b)
{
    return { a.x - b.x, a.y - b.y, a.z - b.z };
}

JetVec3<J> operator*<J : IJet>(JetVec3<J> a, J b)
{
    return { a.x * b, a.y * b, a.z * b };
}

JetVec3<J> operator*<J : IJet>(JetVec3<J> a, float b)
{
    return { a.x * b, a.y * b, a.z * b };
}

J Dot<J : IJet>(JetVec3<J> a, JetVec3<J> b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

JetVec3<J> Cross<J : IJet>(JetVec3<J> a, JetVec3<J> b)
{
    return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x };
}

J Length<J : IJet>(JetVec3<J> v)
{
    return Sqrt(Dot(v, v));
}

}  // namespace chrono_compute
