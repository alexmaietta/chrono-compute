// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Prelude.h"

namespace chrono_compute {

[ForwardDerivative(ErfForward)]
[BackwardDerivative(ErfBackward)]
float Erf(float x)
{
    static const float series_limit = 0.927734375;
    float magnitude = abs(x);
    if (magnitude <= series_limit)
        return ErfNearZero(x);
    return sign(x) * (1.0 - ErfcBeyondZero(magnitude));
}

[ForwardDerivative(ErfcForward)]
[BackwardDerivative(ErfcBackward)]
float Erfc(float x)
{
    static const float series_limit = 0.5;
    if (abs(x) <= series_limit)
        return 1.0 - ErfNearZero(x);
    return x > 0.0 ? ErfcBeyondZero(x) : 2.0 - ErfcBeyondZero(-x);
}

[ForwardDerivative(ErfinvForward)]
[BackwardDerivative(ErfinvBackward)]
float Erfinv(float x)
{
    if (abs(x) == 1.0)
        return x / 0.0;
    return x * ScaleErfinv(-log((1.0 - x) * (1.0 + x)));
}

[ForwardDerivative(ErfcinvForward)]
[BackwardDerivative(ErfcinvBackward)]
float Erfcinv(float x)
{
    if (x == 0.0 || x == 2.0)
        return (1.0 - x) / 0.0;
    return (1.0 - x) * ScaleErfinv(-log(x * (2.0 - x)));
}

float ErfNearZero(float x)
{
    float square = x * x;
    float sum = -5.96761703e-4;
    sum = fma(sum, square, 4.99119423e-3);
    sum = fma(sum, square, -2.67681349e-2);
    sum = fma(sum, square, 1.12819925e-1);
    sum = fma(sum, square, -3.76125336e-1);
    sum = fma(sum, square, 1.28379166e-1);
    return fma(sum, x, x);
}

float ErfcBeyondZero(float x)
{
    static const float coefficients[] = {
        0.17087277, -0.82215223, 1.48851587, -1.13520398, 0.27886807,
        -0.18628806, 0.09678418, 0.37409196, 1.00002368, -1.26551223,
    };

    float t = 1.0 / (1.0 + 0.5 * x);
    float exponent = 0.0;
    for (int i = 0; i < 10; ++i)
        exponent = fma(exponent, t, coefficients[i]);

    float square = x * x;
    float rounding = fma(x, x, -square);
    return t * exp(-square) * exp(exponent - rounding);
}

float ScaleErfinv(float tail)
{
    static const float central_limit = 5.0;
    static const float central[] = {
        2.81022636e-08, 3.43273939e-07, -3.5233877e-06, -4.39150654e-06, 0.00021858087,
        -0.00125372503, -0.00417768164, 0.246640727, 1.50140941,
    };
    static const float outer[] = {
        -0.000200214257, 0.000100950558, 0.00134934322, -0.00367342844, 0.00573950773,
        -0.0076224613, 0.00943887047, 1.00167406, 2.83297682,
    };

    bool is_central = tail < central_limit;
    float t = is_central ? tail - 2.5 : sqrt(tail) - 3.0;
    float sum = 0.0;
    for (int i = 0; i < 9; ++i)
        sum = fma(sum, t, is_central ? central[i] : outer[i]);
    return sum;
}

[Differentiable]
float FindErfSlope(float x)
{
    static const float two_over_sqrt_pi = 1.12837916709551257390;
    return two_over_sqrt_pi * exp(-x * x);
}

[Differentiable]
DifferentialPair<float> ErfForward(DifferentialPair<float> x)
{
    return diffPair(Erf(x.p), x.d * FindErfSlope(x.p));
}

void ErfBackward(inout DifferentialPair<float> x, float slope)
{
    x = diffPair(x.p, slope * FindErfSlope(x.p));
}

[Differentiable]
DifferentialPair<float> ErfcForward(DifferentialPair<float> x)
{
    return diffPair(Erfc(x.p), -x.d * FindErfSlope(x.p));
}

void ErfcBackward(inout DifferentialPair<float> x, float slope)
{
    x = diffPair(x.p, -slope * FindErfSlope(x.p));
}

[Differentiable]
float FindInverseSlope(float root)
{
    static const float half_sqrt_pi = 0.88622692545275801365;
    return half_sqrt_pi * exp(root * root);
}

[Differentiable]
DifferentialPair<float> ErfinvForward(DifferentialPair<float> x)
{
    return diffPair(Erfinv(x.p), x.d * FindInverseSlope(Erfinv(x.p)));
}

void ErfinvBackward(inout DifferentialPair<float> x, float slope)
{
    x = diffPair(x.p, slope * FindInverseSlope(Erfinv(x.p)));
}

[Differentiable]
DifferentialPair<float> ErfcinvForward(DifferentialPair<float> x)
{
    return diffPair(Erfcinv(x.p), -x.d * FindInverseSlope(Erfcinv(x.p)));
}

void ErfcinvBackward(inout DifferentialPair<float> x, float slope)
{
    x = diffPair(x.p, -slope * FindInverseSlope(Erfcinv(x.p)));
}

}  // namespace chrono_compute
