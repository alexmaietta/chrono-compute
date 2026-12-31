// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Prelude.h"

namespace chrono_compute {

#ifdef __SLANG__
struct DoubleFloat {
    float high;
    float low;

    __init(float high, float low)
    {
        this.high = high;
        this.low = low;
    }

    __init(float value)
    {
        this.high = value;
        this.low = 0.0;
    }

    float Round()
    {
        return high + low;
    }
};
#else
struct DoubleFloat {
    float high;
    float low;

    static DoubleFloat FromDouble(double value)
    {
        const float high = static_cast<float>(value);
        const double rest = value - static_cast<double>(high);
        const bool is_finite = rest == rest && rest - rest == 0.0;
        return {high, is_finite ? static_cast<float>(rest) : 0.0f};
    }

    double ToDouble() const
    {
        return static_cast<double>(high) + static_cast<double>(low);
    }
};
#endif

}  // namespace chrono_compute
