// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/math/DoubleFloat.slang"

namespace chrono_compute {

static const DoubleFloat double_float_ln2 = DoubleFloat(0.693147182, -1.90465421e-09);
static const float float_infinity = asfloat(0x7F800000u);
static const float float_nan = asfloat(0x7FC00000u);

DoubleFloat FlipSign(DoubleFloat value)
{
    return isinf(value.high) ? DoubleFloat(-value.high) : Negate(value);
}

DoubleFloat Abs(DoubleFloat value)
{
    return value.high < 0.0 ? FlipSign(value) : value;
}

DoubleFloat CopySign(DoubleFloat magnitude, DoubleFloat sign)
{
    return sign.high < 0.0 ? FlipSign(magnitude) : magnitude;
}

float MakePowerOfTwo(int exponent)
{
    static const int exponent_bias = 127;
    static const int mantissa_bits = 23;
    return asfloat(uint(exponent + exponent_bias) << mantissa_bits);
}

DoubleFloat ScaleExactly(DoubleFloat value, float power_of_two)
{
    precise float high = value.high * power_of_two;
    precise float low = value.low * power_of_two;
    return DoubleFloat(high, low);
}

DoubleFloat ScaleByPowerOfTwo(DoubleFloat value, int exponent)
{
    int first = exponent / 2;
    return ScaleExactly(ScaleExactly(value, MakePowerOfTwo(first)), MakePowerOfTwo(exponent - first));
}

DoubleFloat Expm1NearZero(DoubleFloat value)
{
    static const int doubling_count = 3;
    static const float shrink = 0.125;
    static const DoubleFloat coefficients[] = {
        DoubleFloat(0.00833333377, -4.34617203e-10),
        DoubleFloat(0.0416666679, -1.24176347e-09),
        DoubleFloat(0.166666672, -4.96705388e-09),
        DoubleFloat(0.5),
    };

    DoubleFloat shrunk = ScaleExactly(value, shrink);
    precise float tail = 2.48015876e-05 * shrunk.high;
    tail = tail + 0.000198412701;
    tail = tail * shrunk.high;
    tail = tail + 0.00138888892;

    DoubleFloat series = DoubleFloat(tail);
    [ForceUnroll]
    for (int i = 0; i < 4; ++i)
        series = Add(coefficients[i], Multiply(series, shrunk));

    DoubleFloat grown = Add(shrunk, Multiply(series, Square(shrunk)));
    [ForceUnroll]
    for (int i = 0; i < doubling_count; ++i)
        grown = Add(ScaleExactly(grown, 2.0), Square(grown));
    return grown;
}

int CountDoublings(DoubleFloat exponent)
{
    static const float doublings_per_unit = 1.44269504;
    precise float doublings = exponent.high * doublings_per_unit;
    return int(floor(doublings + 0.5));
}

DoubleFloat MeasureLogOfPower(int doublings)
{
    DoubleFloat high = MultiplyExactly(float(doublings), double_float_ln2.high);
    DoubleFloat low = MultiplyExactly(float(doublings), double_float_ln2.low);
    return Add(high, low);
}

DoubleFloat Exp(DoubleFloat exponent)
{
    static const float largest_exponent = 88.7228394;
    static const float smallest_exponent = -87.3365479;

    if (isnan(exponent.high))
        return DoubleFloat(float_nan);
    if (exponent.high > largest_exponent)
        return DoubleFloat(float_infinity);
    if (exponent.high < smallest_exponent)
        return DoubleFloat(0.0);

    int doublings = CountDoublings(exponent);
    DoubleFloat rest = Subtract(exponent, MeasureLogOfPower(doublings));
    DoubleFloat fraction = Add(DoubleFloat(1.0), Expm1NearZero(rest));
    return ScaleByPowerOfTwo(fraction, doublings);
}

DoubleFloat Expm1(DoubleFloat exponent)
{
    bool is_near_zero = CountDoublings(exponent) == 0 && !isnan(exponent.high);
    if (is_near_zero)
        return Expm1NearZero(exponent);

    DoubleFloat power = Exp(exponent);
    return isinf(power.high) ? power : Subtract(power, DoubleFloat(1.0));
}

DoubleFloat Log1pNearZero(DoubleFloat value)
{
    precise float ratio = value.high / (2.0 + value.high);
    precise float squared = ratio * ratio;
    precise float series = 0.142857149 * squared;
    series = series + 0.2;
    series = series * squared;
    series = series + 0.333333343;
    series = series * squared;
    precise float correction = ratio * series;
    precise float estimate = 2.0 * (ratio + correction);

    DoubleFloat grown = Expm1NearZero(DoubleFloat(estimate));
    precise float missing = Subtract(value, grown).Round();
    precise float slope = 1.0 + grown.high;
    precise float low = missing / slope;
    return AddFast(estimate, low);
}

DoubleFloat Log(DoubleFloat value)
{
    static const float square_root_of_two = 1.41421354;
    static const uint exponent_mask = 0xFFu;
    static const int exponent_bias = 127;
    static const int mantissa_bits = 23;

    if (isnan(value.high) || value.high < 0.0)
        return DoubleFloat(float_nan);
    if (value.high == 0.0)
        return DoubleFloat(-float_infinity);
    if (isinf(value.high))
        return value;

    int doublings = int((asuint(value.high) >> mantissa_bits) & exponent_mask) - exponent_bias;
    DoubleFloat fraction = ScaleByPowerOfTwo(value, -doublings);
    if (fraction.high > square_root_of_two)
    {
        fraction = ScaleExactly(fraction, 0.5);
        doublings += 1;
    }

    DoubleFloat rest = Log1pNearZero(Subtract(fraction, DoubleFloat(1.0)));
    return doublings == 0 ? rest : Add(MeasureLogOfPower(doublings), rest);
}

DoubleFloat Log1p(DoubleFloat value)
{
    static const float lowest_near_zero = -0.25;
    static const float highest_near_zero = 0.4;

    bool is_near_zero = lowest_near_zero < value.high && value.high < highest_near_zero;
    if (is_near_zero)
        return Log1pNearZero(value);
    return isinf(value.high) ? Log(value) : Log(Add(DoubleFloat(1.0), value));
}

static const float largest_two_sided_exponent = 40.0;

DoubleFloat Sinh(DoubleFloat value)
{
    if (isinf(value.high))
        return value;

    DoubleFloat magnitude = Abs(value);
    if (magnitude.high > largest_two_sided_exponent)
        return CopySign(Exp(Subtract(magnitude, double_float_ln2)), value);

    DoubleFloat grown = Expm1(magnitude);
    DoubleFloat shrunk = Divide(grown, Add(DoubleFloat(1.0), grown));
    return CopySign(ScaleExactly(Add(grown, shrunk), 0.5), value);
}

DoubleFloat Cosh(DoubleFloat value)
{
    if (isinf(value.high))
        return Abs(value);

    DoubleFloat magnitude = Abs(value);
    if (magnitude.high > largest_two_sided_exponent)
        return Exp(Subtract(magnitude, double_float_ln2));

    DoubleFloat power = Exp(magnitude);
    return ScaleExactly(Add(power, Divide(DoubleFloat(1.0), power)), 0.5);
}

DoubleFloat Tanh(DoubleFloat value)
{
    static const float first_saturated = 20.0;

    DoubleFloat magnitude = Abs(value);
    if (magnitude.high > first_saturated)
        return CopySign(DoubleFloat(1.0), value);

    DoubleFloat grown = Expm1(ScaleExactly(magnitude, 2.0));
    return CopySign(Divide(grown, Add(DoubleFloat(2.0), grown)), value);
}

DoubleFloat Asinh(DoubleFloat value)
{
    static const float first_without_root = 1e9;

    if (isinf(value.high))
        return value;

    DoubleFloat magnitude = Abs(value);
    if (magnitude.high > first_without_root)
        return CopySign(Add(Log(magnitude), double_float_ln2), value);

    DoubleFloat one = DoubleFloat(1.0);
    DoubleFloat squared = Square(magnitude);
    DoubleFloat root = Sqrt(Add(one, squared));
    DoubleFloat excess = Add(magnitude, Divide(squared, Add(one, root)));
    return CopySign(Log1p(excess), value);
}

DoubleFloat Atanh(DoubleFloat value)
{
    DoubleFloat magnitude = Abs(value);
    DoubleFloat remaining = Subtract(DoubleFloat(1.0), magnitude);
    if (remaining.high == 0.0)
        return CopySign(DoubleFloat(float_infinity), value);

    DoubleFloat ratio = Divide(ScaleExactly(magnitude, 2.0), remaining);
    return CopySign(ScaleExactly(Log1p(ratio), 0.5), value);
}

}  // namespace chrono_compute
