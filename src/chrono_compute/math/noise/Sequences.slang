// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/math/random/Hash.slang"
#include "chrono_compute/math/random/Random.slang"

namespace chrono_compute {

struct ReversedDigits {
    uint digits;
    uint scale;

    __init(uint value, uint base)
    {
        static const uint float_exact_integers = 16777216u;
        uint scale_limit = float_exact_integers / base;

        digits = 0u;
        scale = 1u;
        uint rest = value;
        while (rest > 0u && (scale == 1u || scale <= scale_limit))
        {
            digits = digits * base + rest % base;
            scale *= base;
            rest /= base;
        }
    }
}

float FindRadicalInverse(uint index, uint base)
{
    if (base < 2u)
        return 0.0;

    ReversedDigits low = ReversedDigits(index, base);
    uint rest = index / low.scale;
    ReversedDigits middle = ReversedDigits(rest, base);
    rest /= middle.scale;
    ReversedDigits high = ReversedDigits(rest, base);

    float value = float(high.digits) / float(high.scale);
    value = (float(middle.digits) + value) / float(middle.scale);
    value = (float(low.digits) + value) / float(low.scale);
    return min(value, rand_largest_below_one);
}

float DivideToUnit(uint numerator, uint denominator)
{
    static const uint mantissa_limit = 0x800000u;
    if (denominator == 0u)
        return 0.0;

    uint remainder = numerator % denominator;
    uint mantissa = 0u;
    float scale = 1.0;
    while (remainder != 0u && mantissa < mantissa_limit)
    {
        bool carry = remainder >= rand_top_bit;
        remainder <<= 1u;
        mantissa <<= 1u;
        scale *= 0.5;
        if (carry || remainder >= denominator)
        {
            remainder -= denominator;
            mantissa |= 1u;
        }
    }
    return float(mantissa) * scale;
}

Vec2 SampleHammersley(uint index, uint count)
{
    return Vec2(DivideToUnit(index, count), MapBitsToUnit(reversebits(index)));
}

Vec2 SampleR2(uint index)
{
    static const uint offset = 0x80000000u;
    static const uint first_step = 3242174889u;
    static const uint second_step = 2447445414u;

    uint x = offset + index * first_step;
    uint y = offset + index * second_step;
    return Vec2(MapBitsToUnit(x), MapBitsToUnit(y));
}

uint2 FindSobolBits(uint index)
{
    uint second = 0u;
    uint direction = rand_top_bit;
    for (uint rest = index; rest != 0u; rest >>= 1u)
    {
        if ((rest & 1u) != 0u)
            second ^= direction;
        direction ^= direction >> 1u;
    }
    return uint2(reversebits(index), second);
}

uint PermuteLaineKarras(uint value, uint seed)
{
    uint x = value + seed;
    x ^= x * 0x6C50B47Cu;
    x ^= x * 0xB82F1E52u;
    x ^= x * 0xC7AFE638u;
    x ^= x * 0x8D22F6E6u;
    return x;
}

uint ScrambleNestedUniform(uint bits, uint seed)
{
    return reversebits(PermuteLaineKarras(reversebits(bits), seed));
}

Vec2 SampleOwenSobol(uint index, uint seed)
{
    static const uint index_salt = 0x9E3779B9u;
    static const uint first_salt = 0x68BC21EBu;
    static const uint second_salt = 0x02E5BE93u;

    uint shuffled = ScrambleNestedUniform(index, HashPcg(seed ^ index_salt));
    uint2 sobol = FindSobolBits(shuffled);
    uint x = ScrambleNestedUniform(sobol.x, HashPcg(seed ^ first_salt));
    uint y = ScrambleNestedUniform(sobol.y, HashPcg(seed ^ second_salt));
    return Vec2(MapBitsToUnit(x), MapBitsToUnit(y));
}

}  // namespace chrono_compute
