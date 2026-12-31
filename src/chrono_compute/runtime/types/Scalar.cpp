// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/Scalar.h"

#include <cmath>
#include <cstring>

namespace chrono_compute {

namespace {

constexpr int32_t float_exponent_bias = 127;
constexpr int32_t float_mantissa_bits = 23;
constexpr uint32_t float_exponent_mask = 0xff;
constexpr uint32_t float_mantissa_mask = 0x7fffff;

constexpr int32_t half_exponent_bias = 15;
constexpr int32_t half_mantissa_bits = 10;
constexpr uint32_t half_exponent_mask = 0x1f;
constexpr uint32_t half_mantissa_mask = 0x3ff;
constexpr uint32_t half_sign_bit = 0x8000;
constexpr uint32_t half_infinity = half_exponent_mask << half_mantissa_bits;
constexpr uint32_t half_quiet_nan_bit = 0x200;

constexpr int32_t bfloat16_dropped_bits = 16;

constexpr int32_t dropped_mantissa_bits = float_mantissa_bits - half_mantissa_bits;
constexpr int32_t sign_shift = 16;

uint32_t RoundToNearestEven(uint32_t value, int32_t dropped_bits)
{
    const uint32_t kept = value >> dropped_bits;
    const uint32_t remainder = value & ((1u << dropped_bits) - 1);
    const uint32_t halfway = 1u << (dropped_bits - 1);

    const bool rounds_up = remainder > halfway || (remainder == halfway && (kept & 1) != 0);
    return rounds_up ? kept + 1 : kept;
}

uint16_t EncodeHalf(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));

    const uint32_t sign = (bits >> sign_shift) & half_sign_bit;
    const uint32_t exponent = (bits >> float_mantissa_bits) & float_exponent_mask;
    const uint32_t mantissa = bits & float_mantissa_mask;

    if (exponent == float_exponent_mask)
        return static_cast<uint16_t>(
            sign | half_infinity | (mantissa != 0 ? half_quiet_nan_bit : 0)
        );

    const int32_t half_exponent =
        static_cast<int32_t>(exponent) - float_exponent_bias + half_exponent_bias;
    if (half_exponent >= static_cast<int32_t>(half_exponent_mask))
        return static_cast<uint16_t>(sign | half_infinity);

    if (half_exponent > 0)
    {
        const uint32_t normal =
            (static_cast<uint32_t>(half_exponent) << float_mantissa_bits) | mantissa;
        return static_cast<uint16_t>(sign | RoundToNearestEven(normal, dropped_mantissa_bits));
    }

    const int32_t subnormal_shift = dropped_mantissa_bits + 1 - half_exponent;
    const bool is_below_smallest_subnormal = subnormal_shift > float_mantissa_bits + 1;
    if (is_below_smallest_subnormal)
        return static_cast<uint16_t>(sign);

    const uint32_t implicit_one = 1u << float_mantissa_bits;
    return static_cast<uint16_t>(
        sign | RoundToNearestEven(mantissa | implicit_one, subnormal_shift)
    );
}

float DecodeHalf(uint16_t bits)
{
    const bool is_negative = (bits & half_sign_bit) != 0;
    const uint32_t exponent = (bits >> half_mantissa_bits) & half_exponent_mask;
    const uint32_t mantissa = bits & half_mantissa_mask;

    if (exponent == 0)
    {
        const float subnormal =
            std::ldexp(static_cast<float>(mantissa), 1 - half_exponent_bias - half_mantissa_bits);
        return is_negative ? -subnormal : subnormal;
    }

    const uint32_t sign = static_cast<uint32_t>(bits & half_sign_bit) << sign_shift;
    const uint32_t float_exponent = exponent == half_exponent_mask
                                        ? float_exponent_mask
                                        : exponent - half_exponent_bias + float_exponent_bias;
    const uint32_t float_bits =
        sign | (float_exponent << float_mantissa_bits) | (mantissa << dropped_mantissa_bits);

    float value = 0.0f;
    std::memcpy(&value, &float_bits, sizeof(value));
    return value;
}

uint16_t EncodeBFloat16(float value)
{
    constexpr uint32_t quiet_nan_bit = 0x40;
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));

    if (std::isnan(value))
        return static_cast<uint16_t>((bits >> bfloat16_dropped_bits) | quiet_nan_bit);
    return static_cast<uint16_t>(RoundToNearestEven(bits, bfloat16_dropped_bits));
}

float DecodeBFloat16(uint16_t bits)
{
    const uint32_t float_bits = static_cast<uint32_t>(bits) << bfloat16_dropped_bits;

    float value = 0.0f;
    std::memcpy(&value, &float_bits, sizeof(value));
    return value;
}

}  // namespace

Half::Half(float value)
    : bits(EncodeHalf(value))
{
}

Half::operator float() const
{
    return DecodeHalf(bits);
}

BFloat16::BFloat16(float value)
    : bits(EncodeBFloat16(value))
{
}

BFloat16::operator float() const
{
    return DecodeBFloat16(bits);
}

}  // namespace chrono_compute
