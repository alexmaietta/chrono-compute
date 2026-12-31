// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/math/random/Random.slang"
#include "chrono_compute/runtime/types/ArrayView.h"

namespace chrono_compute {

static const uint poisson_largest_count = 0xFFFFFFFFu;
static const uint ptrs_a_bits = 19u;
static const uint ptrs_b_bits = 14u;

Vec2 TransformBoxMuller(uint radius_bits, uint low_bits, uint angle_bits)
{
    float u = MapBitsToOpenUnit(radius_bits, low_bits);
    float radius = sqrt(max(-2.0 * log(u), 0.0));
    float angle = 2.0 * float.getPi() * MapBitsToOpenUnit(angle_bits);
    return radius * Vec2(cos(angle), sin(angle));
}

float MapBitsToNormal(uint radius_bits, uint angle_bits)
{
    return TransformBoxMuller(radius_bits, rand_top_bit, angle_bits).x;
}

Vec2 RandN2(inout RandState state)
{
    uint radius_bits = RandU(state);
    uint angle_bits = RandU(state);
    uint low_bits = DrawLowWord(state, radius_bits);
    return TransformBoxMuller(radius_bits, low_bits, angle_bits);
}

float RandN(inout RandState state)
{
    return RandN2(state).x;
}

float RandExponential(inout RandState state, float rate)
{
    uint high = RandU(state);
    uint low = DrawLowWord(state, high);
    return max(-log(MapBitsToOpenUnit(high, low)), 0.0) / rate;
}

int SampleCdf(ArrayView<float> cdf, float u)
{
    int size = cdf.shape[0];
    if (size == 0)
        return 0;

    float total = cdf[size - 1];
    int low = 0;
    int high = size;
    while (low < high)
    {
        int middle = low + (high - low) / 2;
        bool is_below = cdf[middle] <= u && cdf[middle] < total;
        if (is_below)
            low = middle + 1;
        else
            high = middle;
    }
    return low;
}

int SampleCdf(inout RandState state, ArrayView<float> cdf)
{
    return SampleCdf(cdf, RandF(state));
}

float SumPoissonUpperTail(float next, float mean, uint count)
{
    static const float tail_tolerance = 1.4901161e-8;

    float term = next;
    float probability = next;
    uint index = count + 2u;
    while (term > probability * tail_tolerance)
    {
        term *= mean / float(index);
        probability += term;
        index += 1u;
    }
    return probability;
}

uint InvertPoisson(inout RandState state, float mean)
{
    static const float tail_start = 0.5;

    uint first = RandU(state);
    uint second = 0u;
    bool second_drawn = false;

    uint count = 0u;
    float density = exp(-mean);
    float cdf = density;
    while (true)
    {
        float next = density * mean / float(count + 1u);
        bool in_tail = cdf > tail_start;
        float probability = in_tail ? SumPoissonUpperTail(next, mean, count) : cdf;

        uint first_word = in_tail ? first : ~first;
        bool needs_second = !second_drawn && first_word == uint(probability * rand_word_range);
        if (needs_second)
        {
            second = RandU(state);
            second_drawn = true;
        }

        uint second_word = in_tail ? second : ~second;
        bool below = AreBitsBelow(first_word, second_word, probability);
        if (below != in_tail)
            return count;

        density = next;
        cdf += next;
        count += 1u;
    }
    return count;
}

struct PtrsParameters {
    float whole;
    float fraction;
    uint fixed_a;
    uint fixed_b;
    float a;
    float b;
    float log_inverse_alpha;
    float squeeze;
    uint64_t shift;

    __init(float mean)
    {
        static const float a_scale = float(1u << ptrs_a_bits);
        static const float b_scale = float(1u << ptrs_b_bits);
        static const float mode_offset = 0.43;

        whole = floor(mean);
        fraction = mean - whole;
        fixed_b = uint((0.931 + 2.53 * sqrt(mean)) * b_scale);
        b = float(fixed_b) / b_scale;
        fixed_a = uint((-0.059 + 0.02483 * b) * a_scale);
        a = float(fixed_a) / a_scale;
        log_inverse_alpha = log(1.1239 + 1.1328 / (b - 3.4));
        squeeze = 0.9277 - 3.6224 / (b - 2.0);

        float unshifted = fraction + mode_offset;
        float shift_whole = floor(unshifted);
        uint shift_high = uint(shift_whole);
        uint shift_low = uint((unshifted - shift_whole) * rand_word_range);
        shift = (uint64_t(shift_high) << 32) | uint64_t(shift_low);
    }

    int FindOffset(uint bits)
    {
        static const uint linear_shift = ptrs_b_bits + 1u;
        static const uint area_shift = 33u - ptrs_a_bits;
        static const uint fraction_shift = ptrs_a_bits - 1u;

        uint numerator = (bits << 1u) | 1u;
        uint denominator = 0u - numerator;
        uint64_t ratio = (uint64_t(numerator) << 32) / uint64_t(denominator);
        uint quotient = uint(ratio >> 32);
        uint ratio_fraction = uint(ratio);

        uint64_t offset = (uint64_t(fixed_b) * uint64_t(numerator)) >> linear_shift;
        offset += (uint64_t(fixed_a) * uint64_t(quotient)) << area_shift;
        offset += (uint64_t(fixed_a) * uint64_t(ratio_fraction)) >> fraction_shift;

        bool is_left_of_mode = bits >= rand_top_bit;
        uint64_t position = is_left_of_mode ? shift - offset : shift + offset;
        return int(uint(position >> 32));
    }
}

float FindPoissonDeviance(float offset, float count, float mean)
{
    static const float series_limit = 0.1;
    static const uint series_terms = 16u;

    float sum = count + mean;
    bool series_converges = abs(offset) < series_limit * sum;
    if (!series_converges)
        return count * log(count / mean) + mean - count;

    float v = offset / sum;
    float v2 = v * v;
    float term = 2.0 * count * v;
    float result = offset * v;
    for (uint j = 1u; j < series_terms; ++j)
    {
        term *= v2;
        float next = result + term / float(2u * j + 1u);
        if (next == result)
            break;
        result = next;
    }
    return result;
}

float FindPoissonLogDensity(float offset, float count, float mean)
{
    static const float stirling_start = 10.0;

    if (count < stirling_start)
    {
        float factorial = 1.0;
        for (uint factor = 2u; factor <= uint(count); ++factor)
            factorial *= float(factor);
        return count * log(mean) - mean - log(factorial);
    }

    float inverse = 1.0 / count;
    float inverse2 = inverse * inverse;
    float series = 1.0 / 360.0 - inverse2 * (1.0 / 1260.0);
    float stirling_error = inverse * (1.0 / 12.0 - inverse2 * series);
    float deviance = FindPoissonDeviance(offset, count, mean);
    return -deviance - 0.5 * log(2.0 * float.getPi() * count) - stirling_error;
}

uint AddSaturated(uint start, int offset)
{
    uint sum = start + uint(offset);
    bool overflows = offset > 0 && sum < start;
    return overflows ? poisson_largest_count : sum;
}

uint RejectPoisson(inout RandState state, float mean)
{
    static const float numerator_scale = 1.1641532182693481e-10;
    static const float offset_limit = 1073741824.0;
    static const float squeeze_start = 0.07;
    static const float tail_width = 0.013;

    PtrsParameters parameters = PtrsParameters(mean);
    uint start = uint(parameters.whole);
    while (true)
    {
        uint bits = RandU(state);
        float v = MapBitsToOpenUnit(RandU(state), rand_top_bit);

        uint numerator = (bits << 1u) | 1u;
        float size = float(numerator) * numerator_scale;
        float us = float(0u - numerator) * numerator_scale;
        float stretch = 2.0 * parameters.a / us + parameters.b;
        if (stretch * size >= offset_limit)
            continue;

        int offset = parameters.FindOffset(bits);
        uint candidate = AddSaturated(start, offset);
        bool squeezed_in = us >= squeeze_start && v <= parameters.squeeze;
        if (squeezed_in)
            return candidate;

        bool below_zero = float(offset) < -parameters.whole;
        bool in_reject_region = us < tail_width && v > us;
        if (below_zero || in_reject_region)
            continue;

        float hat = parameters.a / (us * us) + parameters.b;
        float envelope = log(v) + parameters.log_inverse_alpha - log(hat);
        float count = parameters.whole + float(offset);
        float density = FindPoissonLogDensity(float(offset) - parameters.fraction, count, mean);
        if (envelope <= density)
            return candidate;
    }
    return 0u;
}

uint Poisson(inout RandState state, float mean)
{
    static const float inversion_limit = 10.0;

    if (!(mean > 0.0))
        return 0u;
    if (mean >= rand_word_range)
        return poisson_largest_count;
    if (mean < inversion_limit)
        return InvertPoisson(state, mean);
    return RejectPoisson(state, mean);
}

}  // namespace chrono_compute
