// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Vector.h"

namespace chrono_compute {

static const uint rand_block_words = 4u;
static const uint rand_top_bit = 0x80000000u;
static const uint rand_fine_threshold = 0x01000000u;
static const float rand_word_range = 4294967296.0;
static const float rand_word_scale = 2.3283064365386963e-10;
static const float rand_largest_below_one = 0.99999994;

struct RandState {
    uint2 key;
    uint4 counter;
    uint4 block;
    uint used;
}

uint2 MultiplyWide(uint a, uint b)
{
    uint64_t product = uint64_t(a) * uint64_t(b);
    return uint2(uint(product >> 32), uint(product));
}

uint4 Philox4x32(uint4 counter, uint2 key)
{
    static const uint rounds = 10u;
    static const uint first_multiplier = 0xD2511F53u;
    static const uint second_multiplier = 0xCD9E8D57u;
    static const uint2 weyl_steps = uint2(0x9E3779B9u, 0xBB67AE85u);

    uint4 block = counter;
    uint2 round_key = key;
    for (uint round = 0u; round < rounds; ++round)
    {
        uint2 first = MultiplyWide(first_multiplier, block.x);
        uint2 second = MultiplyWide(second_multiplier, block.z);
        block = uint4(second.x ^ block.y ^ round_key.x, second.y, first.x ^ block.w ^ round_key.y, first.y);
        round_key += weyl_steps;
    }
    return block;
}

RandState RandInit(uint2 key, uint3 stream)
{
    RandState state;
    state.key = key;
    state.counter = uint4(stream, 0u);
    state.block = uint4(0u);
    state.used = rand_block_words;
    return state;
}

RandState RandInit(uint seed, uint offset)
{
    return RandInit(uint2(seed, 0u), uint3(offset, 0u, 0u));
}

RandState RandInit(uint seed)
{
    return RandInit(seed, 0u);
}

uint RandU(inout RandState state)
{
    if (state.used == rand_block_words)
    {
        state.block = Philox4x32(state.counter, state.key);
        state.counter.w += 1u;
        state.used = 0u;
    }

    uint bits = state.block[state.used];
    state.used += 1u;
    return bits;
}

uint RandU(inout RandState state, uint low, uint high)
{
    if (high <= low)
        return low;

    uint count = high - low;
    uint2 product = MultiplyWide(RandU(state), count);
    if (product.y < count)
    {
        uint threshold = (0u - count) % count;
        while (product.y < threshold)
            product = MultiplyWide(RandU(state), count);
    }
    return low + product.x;
}

uint64_t RandU64(inout RandState state)
{
    uint64_t high = RandU(state);
    uint64_t low = RandU(state);
    return (high << 32) | low;
}

int RandI(inout RandState state)
{
    return int(RandU(state));
}

int RandI(inout RandState state, int low, int high)
{
    if (high <= low)
        return low;
    return int(uint(low) + RandU(state, 0u, uint(high) - uint(low)));
}

float MapBitsToOpenUnit(uint bits)
{
    static const float mantissa_scale = 1.1920928955078125e-7;
    return (float(bits >> 9) + 0.5) * mantissa_scale;
}

float MapBitsToOpenUnit(uint high, uint low)
{
    if (high >= rand_fine_threshold)
        return min(float(high) * rand_word_scale, rand_largest_below_one);
    return (float(high) + MapBitsToOpenUnit(low)) * rand_word_scale;
}

uint DrawLowWord(inout RandState state, uint high)
{
    if (high < rand_fine_threshold)
        return RandU(state);
    return rand_top_bit;
}

float RandF(inout RandState state)
{
    return MapBitsToOpenUnit(RandU(state));
}

float StepFloatDown(float value)
{
    static const uint negative_smallest_subnormal = 0x80000001u;
    if (value > 0.0)
        return asfloat(asuint(value) - 1u);
    if (value < 0.0)
        return asfloat(asuint(value) + 1u);
    return asfloat(negative_smallest_subnormal);
}

float RandF(inout RandState state, float low, float high)
{
    float u = RandF(state);
    if (!(high > low))
        return low;

    float value = fma(u, high, fma(-u, low, low));
    if (value >= high)
        return StepFloatDown(high);
    return max(value, low);
}

Vec2 RandF2(inout RandState state)
{
    float u = RandF(state);
    float v = RandF(state);
    return Vec2(u, v);
}

Vec3 RandF3(inout RandState state)
{
    float u = RandF(state);
    float v = RandF(state);
    float w = RandF(state);
    return Vec3(u, v, w);
}

bool AreBitsBelow(uint first, uint second, float probability)
{
    if (probability >= 1.0)
        return true;
    if (!(probability > 0.0))
        return false;

    float scaled = probability * rand_word_range;
    uint whole = uint(scaled);
    if (first != whole)
        return first < whole;
    return second < uint((scaled - float(whole)) * rand_word_range);
}

bool RandBernoulli(inout RandState state, float probability)
{
    uint first = RandU(state);
    bool strictly_between = probability > 0.0 && probability < 1.0;
    bool tied_on_first = strictly_between && first == uint(probability * rand_word_range);
    uint second = tied_on_first ? RandU(state) : 0u;
    return AreBitsBelow(first, second, probability);
}

}  // namespace chrono_compute
