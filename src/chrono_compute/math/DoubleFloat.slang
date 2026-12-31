// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/DoubleFloat.h"
#include "chrono_compute/runtime/types/Quaternion.h"
#include "chrono_compute/runtime/types/Vector.h"

namespace chrono_compute {

DoubleFloat AddExactly(float a, float b)
{
    precise float sum = a + b;
    precise float b_part = sum - a;
    precise float a_part = sum - b_part;
    precise float a_error = a - a_part;
    precise float b_error = b - b_part;
    precise float low = a_error + b_error;
    return DoubleFloat(sum, low);
}

DoubleFloat AddFast(float larger, float smaller)
{
    precise float sum = larger + smaller;
    precise float smaller_part = sum - larger;
    precise float low = smaller - smaller_part;
    return DoubleFloat(sum, low);
}

DoubleFloat SplitMantissa(float value)
{
    static const float splitter = 4097.0;
    precise float scaled = splitter * value;
    precise float excess = scaled - value;
    precise float high = scaled - excess;
    precise float low = value - high;
    return DoubleFloat(high, low);
}

DoubleFloat MultiplyExactly(float a, float b)
{
    DoubleFloat a_parts = SplitMantissa(a);
    DoubleFloat b_parts = SplitMantissa(b);
    precise float product = a * b;
    precise float high_product = a_parts.high * b_parts.high;
    precise float high_error = high_product - product;
    precise float high_low = a_parts.high * b_parts.low;
    precise float low_high = a_parts.low * b_parts.high;
    precise float low_low = a_parts.low * b_parts.low;
    precise float cross_error = high_error + high_low;
    precise float mixed_error = cross_error + low_high;
    precise float low = mixed_error + low_low;
    return DoubleFloat(product, low);
}

DoubleFloat SubtractExactly(float a, float b)
{
    precise float difference = a - b;
    precise float b_part = a - difference;
    precise float a_part = difference + b_part;
    precise float a_error = a - a_part;
    precise float b_error = b_part - b;
    precise float low = a_error + b_error;
    return DoubleFloat(difference, low);
}

DoubleFloat Add(DoubleFloat a, DoubleFloat b)
{
    DoubleFloat sum = AddExactly(a.high, b.high);
    precise float lows = a.low + b.low;
    precise float low = sum.low + lows;
    return AddFast(sum.high, low);
}

DoubleFloat Subtract(DoubleFloat a, DoubleFloat b)
{
    DoubleFloat difference = SubtractExactly(a.high, b.high);
    precise float lows = a.low - b.low;
    precise float low = difference.low + lows;
    return AddFast(difference.high, low);
}

DoubleFloat Negate(DoubleFloat value)
{
    return Subtract(DoubleFloat(0.0), value);
}

DoubleFloat Multiply(DoubleFloat a, float b)
{
    DoubleFloat product = MultiplyExactly(a.high, b);
    precise float low = product.low + a.low * b;
    return AddFast(product.high, low);
}

DoubleFloat Multiply(DoubleFloat a, DoubleFloat b)
{
    DoubleFloat product = MultiplyExactly(a.high, b.high);
    precise float high_low = a.high * b.low;
    precise float low_high = a.low * b.high;
    precise float cross = high_low + low_high;
    precise float low = product.low + cross;
    return AddFast(product.high, low);
}

DoubleFloat Divide(float numerator, float denominator)
{
    precise float quotient = numerator / denominator;
    DoubleFloat remainder = Subtract(DoubleFloat(numerator), MultiplyExactly(quotient, denominator));
    precise float low = remainder.Round() / denominator;
    return DoubleFloat(quotient, low);
}

DoubleFloat Divide(DoubleFloat numerator, DoubleFloat denominator)
{
    precise float quotient = numerator.high / denominator.high;
    DoubleFloat remainder = Subtract(numerator, Multiply(denominator, quotient));
    precise float low = remainder.Round() / denominator.high;
    return AddFast(quotient, low);
}

DoubleFloat Divide(DoubleFloat numerator, float denominator)
{
    precise float inverse = 1.0 / denominator;
    precise float quotient = numerator.high * inverse;
    DoubleFloat product = MultiplyExactly(quotient, denominator);
    precise float high_remainder = numerator.high - product.high;
    precise float lows = numerator.low - product.low;
    precise float remainder = high_remainder + lows;
    precise float low = remainder * inverse;
    return AddFast(quotient, low);
}

DoubleFloat Square(DoubleFloat value)
{
    DoubleFloat product = MultiplyExactly(value.high, value.high);
    precise float low = product.low + 2.0 * value.high * value.low;
    return AddFast(product.high, low);
}

DoubleFloat Sqrt(DoubleFloat value)
{
    precise float root = sqrt(value.high);
    if (!(value.high > 0.0))
        return DoubleFloat(root);

    DoubleFloat remainder = Subtract(value, MultiplyExactly(root, root));
    precise float low = remainder.Round() / (2.0 * root);
    return AddFast(root, low);
}

struct SineCosine
{
    DoubleFloat sine;
    DoubleFloat cosine;
}

DoubleFloat SinNearZero(DoubleFloat angle)
{
    static const DoubleFloat coefficients[] = {
        DoubleFloat(2.75573188e-06, 3.79357122e-14),
        DoubleFloat(-0.000198412701, 2.72559687e-12),
        DoubleFloat(0.00833333377, -4.34617203e-10),
        DoubleFloat(-0.166666672, 4.96705388e-09),
    };

    DoubleFloat squared = Square(angle);
    precise float tail = -7.64716361e-13 * squared.high;
    tail = tail + 1.60590444e-10;
    tail = tail * squared.high;
    tail = tail - 2.50521079e-08;

    DoubleFloat series = DoubleFloat(tail);
    [ForceUnroll]
    for (int i = 0; i < 4; ++i)
        series = Add(coefficients[i], Multiply(series, squared));
    return Add(angle, Multiply(angle, Multiply(series, squared)));
}

DoubleFloat CosNearZero(DoubleFloat angle)
{
    static const DoubleFloat coefficients[] = {
        DoubleFloat(2.48015876e-05, -3.40699609e-13),
        DoubleFloat(-0.00138888892, 3.36310944e-11),
        DoubleFloat(0.0416666679, -1.24176347e-09),
        DoubleFloat(-0.5),
        DoubleFloat(1.0),
    };

    DoubleFloat squared = Square(angle);
    precise float tail = 4.77947726e-14 * squared.high;
    tail = tail - 1.14707454e-11;
    tail = tail * squared.high;
    tail = tail + 2.08767559e-09;
    tail = tail * squared.high;
    tail = tail - 2.755732e-07;

    DoubleFloat series = DoubleFloat(tail);
    [ForceUnroll]
    for (int i = 0; i < 5; ++i)
        series = Add(coefficients[i], Multiply(series, squared));
    return series;
}

static const DoubleFloat double_float_half_pi = DoubleFloat(1.57079637, -4.37113883e-08);

SineCosine SinCos(DoubleFloat angle)
{
    static const float quarter_turns_per_radian = 0.636619747;

    precise float unrounded_turns = angle.high * quarter_turns_per_radian;
    precise float shifted_turns = unrounded_turns + 0.5;
    float quarter_turns = floor(shifted_turns);
    DoubleFloat turned = Subtract(angle, MultiplyExactly(quarter_turns, double_float_half_pi.high));
    DoubleFloat remainder = Subtract(turned, MultiplyExactly(quarter_turns, double_float_half_pi.low));
    DoubleFloat sine = SinNearZero(remainder);
    DoubleFloat cosine = CosNearZero(remainder);

    switch (int(quarter_turns) & 3)
    {
    case 0:
        return { sine, cosine };
    case 1:
        return { cosine, Negate(sine) };
    case 2:
        return { Negate(sine), Negate(cosine) };
    default:
        return { Negate(cosine), sine };
    }
}

DoubleFloat Tan(DoubleFloat angle)
{
    SineCosine turn = SinCos(angle);
    return Divide(turn.sine, turn.cosine);
}

float EstimateAtan(float slope)
{
    precise float squared = slope * slope;
    precise float series = 0.0208351 * squared;
    series = series - 0.0851330;
    series = series * squared;
    series = series + 0.1801410;
    series = series * squared;
    series = series - 0.3302995;
    series = series * squared;
    series = series + 0.9998660;
    series = series * slope;
    return series;
}

DoubleFloat AtanBelowOne(DoubleFloat rise, DoubleFloat run)
{
    precise float slope = rise.high / run.high;
    DoubleFloat estimate = DoubleFloat(EstimateAtan(slope));
    DoubleFloat sine = SinNearZero(estimate);
    DoubleFloat cosine = CosNearZero(estimate);

    DoubleFloat across = Subtract(Multiply(rise, cosine), Multiply(run, sine));
    DoubleFloat along = Add(Multiply(run, cosine), Multiply(rise, sine));
    return Add(estimate, Divide(across, along));
}

DoubleFloat Atan2(DoubleFloat y, DoubleFloat x)
{
    static const DoubleFloat pi = DoubleFloat(3.14159274, -8.74227766e-08);

    bool is_origin = x.high == 0.0 && y.high == 0.0;
    if (is_origin)
        return DoubleFloat(0.0);

    DoubleFloat width = x.high < 0.0 ? Negate(x) : x;
    DoubleFloat height = y.high < 0.0 ? Negate(y) : y;

    bool is_steep = height.high > width.high;
    DoubleFloat angle = is_steep ? AtanBelowOne(width, height) : AtanBelowOne(height, width);

    if (is_steep)
        angle = Subtract(double_float_half_pi, angle);
    if (x.high < 0.0)
        angle = Subtract(pi, angle);
    return y.high < 0.0 ? Negate(angle) : angle;
}

DoubleFloat Atan(DoubleFloat slope)
{
    return Atan2(slope, DoubleFloat(1.0));
}

struct DoubleFloat3
{
    Vec3 high;
    Vec3 low;

    __init(Vec3 high, Vec3 low)
    {
        this.high = high;
        this.low = low;
    }

    __init(DoubleFloat x, DoubleFloat y, DoubleFloat z)
    {
        this.high = Vec3(x.high, y.high, z.high);
        this.low = Vec3(x.low, y.low, z.low);
    }

    DoubleFloat GetAxis(int axis)
    {
        return DoubleFloat(high[axis], low[axis]);
    }
}

DoubleFloat3 SubtractExactly(Vec3 a, Vec3 b)
{
    return DoubleFloat3(SubtractExactly(a.x, b.x), SubtractExactly(a.y, b.y), SubtractExactly(a.z, b.z));
}

DoubleFloat3 Divide(DoubleFloat3 numerator, Vec3 denominator)
{
    return DoubleFloat3(Divide(numerator.GetAxis(0), denominator.x),
                        Divide(numerator.GetAxis(1), denominator.y),
                        Divide(numerator.GetAxis(2), denominator.z));
}

DoubleFloat Dot(DoubleFloat3 a, Vec3 b)
{
    DoubleFloat xy = Add(Multiply(a.GetAxis(0), b.x), Multiply(a.GetAxis(1), b.y));
    return Add(xy, Multiply(a.GetAxis(2), b.z));
}

DoubleFloat SumSquares(Vec3 value)
{
    DoubleFloat xy = Add(MultiplyExactly(value.x, value.x), MultiplyExactly(value.y, value.y));
    return Add(xy, MultiplyExactly(value.z, value.z));
}

DoubleFloat DotExactly(Vec3 a, Vec3 b)
{
    DoubleFloat xy = Add(MultiplyExactly(a.x, b.x), MultiplyExactly(a.y, b.y));
    return Add(xy, MultiplyExactly(a.z, b.z));
}

DoubleFloat3 CrossExactly(Vec3 a, Vec3 b)
{
    return DoubleFloat3(Subtract(MultiplyExactly(a.y, b.z), MultiplyExactly(a.z, b.y)),
                        Subtract(MultiplyExactly(a.z, b.x), MultiplyExactly(a.x, b.z)),
                        Subtract(MultiplyExactly(a.x, b.y), MultiplyExactly(a.y, b.x)));
}

DoubleFloat3 RotateInverse(Quat rotation, DoubleFloat3 vector)
{
    Vec3 axis = rotation.GetImaginary();
    bool is_unturned = all(axis == 0.0);
    if (is_unturned)
        return vector;

    DoubleFloat axis_squared = DotExactly(axis, axis);
    DoubleFloat real_squared = MultiplyExactly(rotation.w, rotation.w);
    DoubleFloat inverse_norm = Divide(DoubleFloat(1.0), Add(real_squared, axis_squared));
    DoubleFloat kept = Subtract(real_squared, axis_squared);
    DoubleFloat along_axis = DotExactly(vector.high, axis);
    DoubleFloat3 across = CrossExactly(axis, vector.high);
    Vec3 turned_low = QuatRotateInverse(rotation, vector.low);

    DoubleFloat rotated[3];
    for (int i = 0; i < 3; ++i)
    {
        DoubleFloat scaled = Multiply(kept, vector.high[i]);
        DoubleFloat projected = Multiply(along_axis, 2.0 * axis[i]);
        DoubleFloat turned = Multiply(across.GetAxis(i), 2.0 * rotation.w);
        DoubleFloat turned_high = Multiply(Subtract(Add(scaled, projected), turned), inverse_norm);
        rotated[i] = Add(turned_high, DoubleFloat(turned_low[i]));
    }
    return DoubleFloat3(rotated[0], rotated[1], rotated[2]);
}

DoubleFloat MoveAlong(DoubleFloat start, float direction, float distance)
{
    return Add(start, MultiplyExactly(direction, distance));
}

DoubleFloat3 MoveAlong(DoubleFloat3 start, Vec3 direction, float distance)
{
    return DoubleFloat3(MoveAlong(start.GetAxis(0), direction.x, distance),
                        MoveAlong(start.GetAxis(1), direction.y, distance),
                        MoveAlong(start.GetAxis(2), direction.z, distance));
}

}  // namespace chrono_compute
