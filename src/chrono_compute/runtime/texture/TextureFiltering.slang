// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/texture/TextureViews.slang"
#include "chrono_compute/runtime/types/Scalar.h"

namespace chrono_compute {

uint32_t FindAddressMode(uint32_t sampling, int axis)
{
    return (sampling >> (address_mode_shift + uint32_t(axis) * address_mode_width)) &
           address_mode_mask;
}

bool FiltersLinearly(uint32_t sampling)
{
    return (sampling & linear_filter_flag) != 0;
}

struct AddressedTexel {
    int texel;
    bool inside;
};

AddressedTexel AddressTexel(int texel, uint size, uint32_t mode)
{
    int extent = int(size);
    switch (mode)
    {
    case wrap_address:
        return { FloorMod(texel, extent), true };
    case mirror_address:
    {
        int folded = FloorMod(texel, 2 * extent);
        return { folded < extent ? folded : 2 * extent - 1 - folded, true };
    }
    case border_address:
        return { texel, uint(texel) < size };
    default:
        return { clamp(texel, 0, extent - 1), true };
    }
}

struct SampleTaps {
    AddressedTexel first;
    AddressedTexel second;
    float weight;
};

SampleTaps FindSampleTaps(float position, uint size, uint32_t sampling, int axis)
{
    uint32_t mode = FindAddressMode(sampling, axis);
    precise float scaled = position * float(size);
    if (!FiltersLinearly(sampling))
    {
        AddressedTexel texel = AddressTexel(int(floor(scaled)), size, mode);
        return { texel, texel, 0.0f };
    }

    precise float centered = scaled - 0.5f;
    float first = floor(centered);
    precise float weight = centered - first;
    return { AddressTexel(int(first), size, mode), AddressTexel(int(first) + 1, size, mode), weight };
}

struct LevelBlend {
    int level;
    int next_level;
    float weight;
};

LevelBlend FindLevels(uint32_t sampling, float lod)
{
    int last_level = int((sampling >> level_count_shift) & level_count_mask) - 1;
    float clamped = clamp(lod, 0.0f, float(last_level));
    if ((sampling & linear_mip_filter_flag) == 0)
    {
        int level = min(int(ceil(clamped + 0.5f)) - 1, last_level);
        return { level, level, 0.0f };
    }

    float lower = floor(clamped);
    precise float weight = clamped - lower;
    return { int(lower), min(int(lower) + 1, last_level), weight };
}

float MeasureLength<let N : int>(vector<float, N> texels)
{
    if (N == 1)
        return abs(texels[0]);
    return length(texels);
}

float FindFootprintLod<let N : int>(vector<float, N> across_texels, vector<float, N> down_texels)
{
    return log2(max(MeasureLength(across_texels), MeasureLength(down_texels)));
}

struct FootprintSlope<let N : int> {
    vector<float, N> across;
    vector<float, N> down;
};

FootprintSlope<N> DifferentiateFootprint<let N : int>(
    vector<float, N> across_texels, vector<float, N> down_texels, float lod_slope)
{
    static const float ln_2 = 0.693147181f;
    float across_square = dot(across_texels, across_texels);
    float down_square = dot(down_texels, down_texels);
    float square = max(across_square, down_square);

    FootprintSlope<N> slope;
    slope.across = vector<float, N>(0.0f);
    slope.down = vector<float, N>(0.0f);
    if (lod_slope == 0.0f || square == 0.0f)
        return slope;

    float scale = lod_slope / (square * ln_2);
    if (across_square >= down_square)
        slope.across = scale * across_texels;
    else
        slope.down = scale * down_texels;
    return slope;
}

float4 Blend(float4 first, float4 second, float weight)
{
    precise float4 kept = first * (1.0f - weight);
    precise float4 added = second * weight;
    precise float4 blended = kept + added;
    return blended;
}

AddressedTexel PickTap(SampleTaps axis, int tap, int axis_index)
{
    return ((tap >> axis_index) & 1) == 0 ? axis.first : axis.second;
}

TexelTaps<N> ListTaps<let N : int>(SampleTaps axes[3])
{
    TexelTaps<N> taps;
    [ForceUnroll]
    for (int tap = 0; tap < N; ++tap)
    {
        AddressedTexel x = PickTap(axes[0], tap, 0);
        AddressedTexel y = PickTap(axes[1], tap, 1);
        AddressedTexel z = PickTap(axes[2], tap, 2);
        taps.texels[tap] = int3(x.texel, y.texel, z.texel);
        taps.inside[tap] = x.inside && y.inside && z.inside;
    }
    return taps;
}

float4 BlendTaps<let N : int>(float4 texels[N], SampleTaps axes[3])
{
    [ForceUnroll]
    for (int span = 1, axis = 0; span < N; span *= 2, ++axis)
        [ForceUnroll]
        for (int tap = 0; tap < N; tap += 2 * span)
            texels[tap] = Blend(texels[tap], texels[tap + span], axes[axis].weight);
    return texels[0];
}

float4 FilterTaps<T : ITextureLevel, let N : int>(T level, SampleTaps axes[3])
{
    float4 texels[N];
    level.LoadTaps(ListTaps<N>(axes), texels);
    return BlendTaps<N>(texels, axes);
}

float DotSeed(float4 seed, float4 difference)
{
    float sum = 0.0f;
    [ForceUnroll]
    for (int channel = 0; channel < 4; ++channel)
        sum += seed[channel] == 0.0f ? 0.0f : seed[channel] * difference[channel];
    return sum;
}

float4 BlendDifferences<let N : int>(float4 texels[N], SampleTaps axes[3], int axis)
{
    int step = 1 << axis;
    float4 differences[N];
    [ForceUnroll]
    for (int tap = 0; tap < N; ++tap)
        differences[tap] = ((tap >> axis) & 1) == 0 ? texels[tap + step] - texels[tap] : float4(0.0f);

    [ForceUnroll]
    for (int span = 1, other = 0; span < N; span *= 2, ++other)
    {
        if (other == axis)
            continue;
        [ForceUnroll]
        for (int tap = 0; tap < N; tap += 2 * span)
            differences[tap] = Blend(differences[tap], differences[tap + span], axes[other].weight);
    }
    return differences[0];
}

struct LevelGradient {
    float4 sample;
    float3 slope;
};

LevelGradient DifferentiateBlend<let N : int>(float4 texels[N], SampleTaps axes[3], float4 seed)
{
    LevelGradient gradient = { BlendTaps<N>(texels, axes), float3(0.0f) };
    [ForceUnroll]
    for (int span = 1, axis = 0; span < N; span *= 2, ++axis)
        gradient.slope[axis] = DotSeed(seed, BlendDifferences<N>(texels, axes, axis));
    return gradient;
}

LevelGradient DifferentiateTaps<T : ITextureLevel, let N : int>(T level, SampleTaps axes[3], float4 seed)
{
    float4 texels[N];
    level.LoadTaps(ListTaps<N>(axes), texels);
    return DifferentiateBlend<N>(texels, axes, seed);
}

float WeighTap<let N : int>(SampleTaps axes[3], int tap)
{
    float share = 1.0f;
    [ForceUnroll]
    for (int span = 1, axis = 0; span < N; span *= 2, ++axis)
        share *= (tap & span) == 0 ? 1.0f - axes[axis].weight : axes[axis].weight;
    return share;
}

void AddTapGrads<let N : int>(SoftwareLevel<Float32Texels> grads, SampleTaps axes[3], float4 seed)
{
    TexelTaps<N> taps = ListTaps<N>(axes);
    [ForceUnroll]
    for (int tap = 0; tap < N; ++tap)
    {
        if (taps.inside[tap])
            AddTexelGrad(grads, taps.texels[tap], WeighTap<N>(axes, tap) * seed);
    }
}

bool DependsOnNextLevel(uint32_t sampling, float lod)
{
    float last_level = float(int((sampling >> level_count_shift) & level_count_mask) - 1);
    bool blends_levels = (sampling & linear_mip_filter_flag) != 0;
    return blends_levels && lod >= 0.0f && lod < last_level;
}

struct SampleGradient {
    float3 position;
    float lod;
};

SampleGradient CombineLevels(LevelGradient nearer, LevelGradient next, float weight, float4 seed)
{
    precise float3 kept = nearer.slope * (1.0f - weight);
    precise float3 added = next.slope * weight;
    precise float3 position = kept + added;
    return { position, DotSeed(seed, next.sample - nearer.sample) };
}

}  // namespace chrono_compute
