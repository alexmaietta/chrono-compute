// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#ifndef __SLANG__
#include <cmath>
#endif

#include "chrono_compute/runtime/types/Prelude.h"

namespace chrono_compute {

static const float srgb_encoded_knee = 0.04045f;
static const float srgb_linear_knee = 0.0031308f;
static const float srgb_linear_slope = 12.92f;
static const float srgb_offset = 0.055f;
static const float srgb_gamma = 2.4f;

inline float LinearToSrgb(float linear)
{
#ifndef __SLANG__
    using std::pow;
#endif
    if (linear <= srgb_linear_knee)
        return linear * srgb_linear_slope;
    return (1.0f + srgb_offset) * pow(linear, 1.0f / srgb_gamma) - srgb_offset;
}

inline float SrgbToLinear(float encoded)
{
#ifndef __SLANG__
    using std::pow;
#endif
    if (encoded <= srgb_encoded_knee)
        return encoded / srgb_linear_slope;
    return pow((encoded + srgb_offset) / (1.0f + srgb_offset), srgb_gamma);
}

}  // namespace chrono_compute
