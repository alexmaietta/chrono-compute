// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/image/Colormap.h"
#include "chrono_compute/runtime/texture/Texels.slang"
#include "chrono_compute/runtime/types/Vector.h"

namespace chrono_compute::image {

static const uint opaque = 255;

uint PackUnorm8(float value)
{
    static const float largest_code = 255.0f;

    if (!(value > 0.0f))
        return 0;
    return uint(min(value, 1.0f) * largest_code + 0.5f);
}

uint3 PackUnorm8(float3 color)
{
    return uint3(PackUnorm8(color.x), PackUnorm8(color.y), PackUnorm8(color.z));
}

Vec4ub PackOpaque(float3 color)
{
    return Vec4ub(uint4(PackUnorm8(color), opaque));
}

uint3 EncodeSrgb(float3 linear)
{
    return uint3(
        chrono_compute::EncodeSrgb(linear.x), chrono_compute::EncodeSrgb(linear.y),
        chrono_compute::EncodeSrgb(linear.z));
}

float3 ConvertRec709ToRec2020(float3 color)
{
    static const float3 red = float3(0.6274039, 0.3292830, 0.0433131);
    static const float3 green = float3(0.0690973, 0.9195404, 0.0113623);
    static const float3 blue = float3(0.0163914, 0.0880133, 0.8955953);
    return float3(dot(red, color), dot(green, color), dot(blue, color));
}

float EncodePerceptualQuantizer(float nits)
{
    static const float brightest_nits = 10000.0f;
    static const float inner_power = 0.1593017578125f;
    static const float outer_power = 78.84375f;
    static const float offset = 0.8359375f;
    static const float numerator_slope = 18.8515625f;
    static const float denominator_slope = 18.6875f;

    float brightness = nits > 0.0f ? min(nits / brightest_nits, 1.0f) : 0.0f;
    float raised = pow(brightness, inner_power);
    return pow((offset + numerator_slope * raised) / (1.0f + denominator_slope * raised), outer_power);
}

float3 EncodeHdr10(float3 linear, float white_nits)
{
    float3 nits = white_nits * ConvertRec709ToRec2020(linear);
    return float3(EncodePerceptualQuantizer(nits.x), EncodePerceptualQuantizer(nits.y),
                  EncodePerceptualQuantizer(nits.z));
}

float FindPosition(float value, float low, float high)
{
    return high > low ? saturate((value - low) / (high - low)) : 0.0f;
}

float3 MapTurbo(float position)
{
    static const float4 red_low = float4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
    static const float4 green_low = float4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
    static const float4 blue_low = float4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
    static const float2 red_high = float2(-152.94239396, 59.28637943);
    static const float2 green_high = float2(4.27729857, 2.82956604);
    static const float2 blue_high = float2(-89.90310912, 27.34824973);

    float x = saturate(position);
    float4 low = float4(1.0, x, x * x, x * x * x);
    float2 high = low.zw * low.z;
    return saturate(
        float3(
            dot(low, red_low) + dot(high, red_high), dot(low, green_low) + dot(high, green_high),
            dot(low, blue_low) + dot(high, blue_high)));
}

float3 MapViridis(float position)
{
    static const float3 coefficients[] = {
        float3(0.2777273272234177, 0.005407344544966578, 0.3340998053353061),
        float3(0.1050930431085774, 1.404613529898575, 1.384590162594685),
        float3(-0.3308618287255563, 0.214847559468213, 0.09509516302823659),
        float3(-4.634230498983486, -5.799100973351585, -19.33244095627987),
        float3(6.228269936347081, 14.17993336680509, 56.69055260068105),
        float3(4.776384997670288, -13.74514537774601, -65.35303263337234),
        float3(-5.435455855934631, 4.645852612178535, 26.3124352495832),
    };

    float x = saturate(position);
    float3 color = float3(0.0);
    for (int power = 6; power >= 0; --power)
        color = color * x + coefficients[power];
    return saturate(color);
}

float3 MapColor(Colormap colormap, float position)
{
    switch (colormap)
    {
    case Colormap::Turbo:
        return MapTurbo(position);
    case Colormap::Viridis:
        return MapViridis(position);
    default:
        return float3(saturate(position));
    }
}

uint3 PickIdColor(int64_t id)
{
    static const uint brightening = 0x80;

    uint2 words = bit_cast<uint2>(id);
    uint hash = words.x * 0x9E3779B1u ^ words.y;
    hash ^= hash >> 15;
    hash *= 0x85EBCA77u;
    hash ^= hash >> 13;

    return (uint3(hash, hash >> 8, hash >> 16) & 0xFF) | brightening;
}

}  // namespace chrono_compute::image
