// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Prelude.h"

namespace chrono_compute {

#ifdef __SLANG__
typealias Half = half;

struct Bool {
    uint8_t value;

    __implicit_conversion(100) __init(bool flag)
    {
        value = flag ? uint8_t(1) : uint8_t(0);
    }
};

// clang-format off
extension bool {
    __implicit_conversion(100) __init(Bool flag)
    {
        this = flag.value != uint8_t(0);
    }
};
// clang-format on

struct BFloat16 {
    uint16_t bits;

    __implicit_conversion(100) __init(float value)
    {
        static const uint quiet_nan_bit = 0x40u;
        static const uint just_below_halfway = 0x7fffu;

        uint float_bits = asuint(value);
        uint kept = float_bits >> 16;
        bool is_nan = (float_bits & 0x7fffffffu) > 0x7f800000u;
        uint rounded = (float_bits + just_below_halfway + (kept & 1u)) >> 16;
        bits = uint16_t(is_nan ? kept | quiet_nan_bit : rounded);
    }
};

// clang-format off
extension float {
    __implicit_conversion(100) __init(BFloat16 value)
    {
        this = asfloat(uint(value.bits) << 16);
    }
};
// clang-format on

[BackwardDerivative(SubtractProductsBackward)] float SubtractProducts(
    float a,
    float b,
    float c,
    float d
) {
    float cd = c * d;
    return fma(a, b, -cd) + fma(-c, d, cd);
}

void SubtractProductsBackward(
    inout DifferentialPair<float> a,
    inout DifferentialPair<float> b,
    inout DifferentialPair<float> c,
    inout DifferentialPair<float> d,
    float slope
)
{
    a = diffPair(a.p, slope * b.p);
    b = diffPair(b.p, slope * a.p);
    c = diffPair(c.p, -slope * d.p);
    d = diffPair(d.p, -slope * c.p);
}

int FloorMod(int value, int divisor)
{
    if (uint(value) < uint(divisor))
        return value;
    if (value >= 0)
        return value % divisor;
    return divisor - 1 - ~value % divisor;
}

float NextUp(float value)
{
    static const float smallest_normal = asfloat(0x00800000u);
    bool is_unchanged = isnan(value) || (isinf(value) && value > 0.0);
    if (is_unchanged)
        return value;
    if (value == 0.0)
        return smallest_normal;

    uint bits = asuint(value);
    return asfloat(value > 0.0 ? bits + 1u : bits - 1u);
}
#else
struct Bool {
    uint8_t value;

    Bool() = default;

    constexpr Bool(bool flag)
        : value(flag ? 1 : 0)
    {
    }

    constexpr operator bool() const
    {
        return value != 0;
    }
};

struct Half {
    uint16_t bits;

    Half() = default;
    Half(float value);

    explicit operator float() const;
};

struct BFloat16 {
    uint16_t bits;

    BFloat16() = default;
    BFloat16(float value);

    explicit operator float() const;
};
#endif

}  // namespace chrono_compute
