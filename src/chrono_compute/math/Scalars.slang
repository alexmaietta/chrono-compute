// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Prelude.h"

namespace chrono_compute {

[ForwardDerivative(CbrtForward)]
[BackwardDerivative(CbrtBackward)]
float Cbrt(float x)
{
    if (x == 0.0 || !isfinite(x))
        return x;

    float magnitude = abs(x);
    float estimate = pow(magnitude, 1.0 / 3.0);
    float root = estimate - (estimate - magnitude / (estimate * estimate)) / 3.0;
    return sign(x) * root;
}

[Differentiable]
float FindCbrtSlope(float x)
{
    float root = Cbrt(x);
    return 1.0 / (3.0 * root * root);
}

[Differentiable]
DifferentialPair<float> CbrtForward(DifferentialPair<float> x)
{
    return diffPair(Cbrt(x.p), x.d * FindCbrtSlope(x.p));
}

void CbrtBackward(inout DifferentialPair<float> x, float slope)
{
    x = diffPair(x.p, slope * FindCbrtSlope(x.p));
}

}  // namespace chrono_compute
