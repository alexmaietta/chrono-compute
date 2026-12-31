// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/texture/TextureFiltering.slang"

namespace chrono_compute {

extension<E : ITexelEncoding> Texture1DView<E>
{
    [BackwardDerivative(SampleBackward)]
    float4 Sample(float u, float lod = 0.0f)
    {
        if (HoldsSoftwareTexels(sampling))
            return SampleExact(u, lod);

        float position = (sampling & normalized_coords_flag) != 0 ? u : u / float(width);
        uint32_t encoding = FindEncoding(format);
        if (encoding == uint32_texels)
            return FillMissingAlpha(float4(SampleLine<uint4>(handle, position, lod)), format);
        if (encoding == sint32_texels)
            return FillMissingAlpha(float4(SampleLine<int4>(handle, position, lod)), format);
        return FillMissingAlpha(SampleLine<float4>(handle, position, lod), format);
    }

    [BackwardDerivative(SampleFootprintBackward)]
    float4 SampleFootprint(float u, float across, float down)
    {
        bool is_normalized = (sampling & normalized_coords_flag) != 0;
        if (HoldsSoftwareTexels(sampling))
        {
            float texels = is_normalized ? float(width) : 1.0f;
            return SampleExact(u, FindFootprintLod(float1(across * texels), float1(down * texels)));
        }

        float scale = is_normalized ? 1.0f : 1.0f / float(width);
        return SampleHardwareFootprint(u * scale, across * scale, down * scale);
    }

    float4 SampleHardwareFootprint(float position, float across, float down)
    {
        uint32_t encoding = FindEncoding(format);
        if (encoding == uint32_texels)
            return FillMissingAlpha(float4(SampleLineFootprint<uint4>(handle, position, across, down)), format);
        if (encoding == sint32_texels)
            return FillMissingAlpha(float4(SampleLineFootprint<int4>(handle, position, across, down)), format);
        return FillMissingAlpha(SampleLineFootprint<float4>(handle, position, across, down), format);
    }

    [BackwardDerivative(SampleBackward)]
    float4 SampleExact(float u, float lod = 0.0f)
    {
        float position = (sampling & normalized_coords_flag) != 0 ? u : u / float(width);
        LevelBlend levels = FindLevels(sampling, lod);
        float4 nearer = SampleExactLevel(position, levels.level);
        if (levels.weight == 0.0f)
            return nearer;
        return Blend(nearer, SampleExactLevel(position, levels.next_level), levels.weight);
    }

    [ForceInline]
    float4 SampleExactLevel(float position, int level)
    {
        if (HoldsSoftwareTexels(sampling))
            return FilterLevel(FindSoftwareLevel(level), position, level);
        return FilterLevel(FindHardwareLevel(level), position, level);
    }

    SampleTaps[3] FindAxes(float position, int level)
    {
        SampleTaps flat = { { 0, true }, { 0, true }, 0.0f };
        SampleTaps axes[3] = { FindSampleTaps(position, MeasureLevel(level), sampling, 0), flat, flat };
        return axes;
    }

    float4 FilterLevel<T : ITextureLevel>(T texels, float position, int level)
    {
        SampleTaps axes[3] = FindAxes(position, level);
        if (!FiltersLinearly(sampling))
            return FilterTaps<T, 1>(texels, axes);
        return FilterTaps<T, 2>(texels, axes);
    }

    void SampleFootprintBackward(inout DifferentialPair<float> u,
                                 inout DifferentialPair<float> across,
                                 inout DifferentialPair<float> down,
                                 float4 seed)
    {
        float texels = (sampling & normalized_coords_flag) != 0 ? float(width) : 1.0f;
        float1 across_texels = float1(across.p * texels);
        float1 down_texels = float1(down.p * texels);
        var lod = diffPair(FindFootprintLod(across_texels, down_texels), 0.0f);
        SampleBackward(u, lod, seed);

        var slope = DifferentiateFootprint(across_texels, down_texels, lod.d);
        across = diffPair(across.p, slope.across.x * texels);
        down = diffPair(down.p, slope.down.x * texels);
    }

    void SampleBackward(inout DifferentialPair<float> u, inout DifferentialPair<float> lod, float4 seed)
    {
        float scale = (sampling & normalized_coords_flag) != 0 ? float(1.0f) : 1.0f / float(width);
        float position = u.p * scale;
        LevelBlend levels = FindLevels(sampling, lod.p);
        LevelGradient nearer = DifferentiateLevel(position, levels.level, seed);
        LevelGradient next = nearer;
        if (DependsOnNextLevel(sampling, lod.p))
            next = DifferentiateLevel(position, levels.next_level, seed);

        SampleGradient gradient = CombineLevels(nearer, next, levels.weight, seed);
        u = diffPair(u.p, gradient.position.x * scale);
        lod = diffPair(lod.p, gradient.lod);
        if (grads == no_grads)
            return;

        AddLevelGrads(position, levels.level, (1.0f - levels.weight) * seed);
        if (levels.weight != 0.0f)
            AddLevelGrads(position, levels.next_level, levels.weight * seed);
    }

    void AddLevelGrads(float position, int level, float4 seed)
    {
        SampleTaps axes[3] = FindAxes(position, level);
        if (FiltersLinearly(sampling))
            AddTapGrads<2>(FindGradLevel(level), axes, seed);
        else
            AddTapGrads<1>(FindGradLevel(level), axes, seed);
    }

    LevelGradient DifferentiateLevel(float position, int level, float4 seed)
    {
        if (HoldsSoftwareTexels(sampling))
            return DifferentiateTexels(FindSoftwareLevel(level), position, level, seed);
        return DifferentiateTexels(FindHardwareLevel(level), position, level, seed);
    }

    LevelGradient DifferentiateTexels<T : ITextureLevel>(T texels, float position, int level, float4 seed)
    {
        SampleTaps axes[3] = FindAxes(position, level);
        LevelGradient gradient = FiltersLinearly(sampling) ? DifferentiateTaps<T, 2>(texels, axes, seed)
                                                           : DifferentiateTaps<T, 1>(texels, axes, seed);
        gradient.slope *= float3(float(MeasureLevel(level)), 1.0f, 1.0f);
        return gradient;
    }
};

extension<E : ITexelEncoding> Texture2DView<E>
{
    [BackwardDerivative(SampleBackward)]
    float4 Sample(float2 uv, float lod = 0.0f)
    {
        if (HoldsSoftwareTexels(sampling))
            return SampleExact(uv, lod);

        float2 position = (sampling & normalized_coords_flag) != 0 ? uv : uv / float2(width, height);
        uint32_t encoding = FindEncoding(format);
        if (encoding == uint32_texels)
            return FillMissingAlpha(float4(SampleImage<uint4>(handle, position, lod)), format);
        if (encoding == sint32_texels)
            return FillMissingAlpha(float4(SampleImage<int4>(handle, position, lod)), format);
        return FillMissingAlpha(SampleImage<float4>(handle, position, lod), format);
    }

    [BackwardDerivative(SampleFootprintBackward)]
    float4 SampleFootprint(float2 uv, float2 across, float2 down)
    {
        bool is_normalized = (sampling & normalized_coords_flag) != 0;
        if (HoldsSoftwareTexels(sampling))
        {
            float2 texels = is_normalized ? float2(width, height) : float2(1.0f);
            return SampleExact(uv, FindFootprintLod(across * texels, down * texels));
        }

        float2 scale = is_normalized ? float2(1.0f) : 1.0f / float2(width, height);
        float2 position = uv * scale;
        uint32_t encoding = FindEncoding(format);
        if (encoding == uint32_texels)
            return FillMissingAlpha(float4(SampleImageFootprint<uint4>(handle, position, across * scale, down * scale)), format);
        if (encoding == sint32_texels)
            return FillMissingAlpha(float4(SampleImageFootprint<int4>(handle, position, across * scale, down * scale)), format);
        return FillMissingAlpha(SampleImageFootprint<float4>(handle, position, across * scale, down * scale), format);
    }

    [BackwardDerivative(SampleBackward)]
    float4 SampleExact(float2 uv, float lod = 0.0f)
    {
        float2 position = (sampling & normalized_coords_flag) != 0 ? uv : uv / float2(width, height);
        LevelBlend levels = FindLevels(sampling, lod);
        float4 nearer = SampleExactLevel(position, levels.level);
        if (levels.weight == 0.0f)
            return nearer;
        return Blend(nearer, SampleExactLevel(position, levels.next_level), levels.weight);
    }

    [ForceInline]
    float4 SampleExactLevel(float2 position, int level)
    {
        if (HoldsSoftwareTexels(sampling))
            return FilterLevel(FindSoftwareLevel(level), position, level);
        return FilterLevel(FindHardwareLevel(level), position, level);
    }

    SampleTaps[3] FindAxes(float2 position, int level)
    {
        uint2 size = MeasureLevel(level);
        SampleTaps flat = { { 0, true }, { 0, true }, 0.0f };
        SampleTaps axes[3] = {
            FindSampleTaps(position.x, size.x, sampling, 0), FindSampleTaps(position.y, size.y, sampling, 1), flat
        };
        return axes;
    }

    float4 FilterLevel<T : ITextureLevel>(T texels, float2 position, int level)
    {
        SampleTaps axes[3] = FindAxes(position, level);
        if (!FiltersLinearly(sampling))
            return FilterTaps<T, 1>(texels, axes);
        return FilterTaps<T, 4>(texels, axes);
    }

    void SampleFootprintBackward(inout DifferentialPair<float2> uv,
                                 inout DifferentialPair<float2> across,
                                 inout DifferentialPair<float2> down,
                                 float4 seed)
    {
        float2 texels = (sampling & normalized_coords_flag) != 0 ? float2(width, height) : float2(1.0f);
        float2 across_texels = float2(across.p * texels);
        float2 down_texels = float2(down.p * texels);
        var lod = diffPair(FindFootprintLod(across_texels, down_texels), 0.0f);
        SampleBackward(uv, lod, seed);

        var slope = DifferentiateFootprint(across_texels, down_texels, lod.d);
        across = diffPair(across.p, slope.across * texels);
        down = diffPair(down.p, slope.down * texels);
    }

    void SampleBackward(inout DifferentialPair<float2> uv, inout DifferentialPair<float> lod, float4 seed)
    {
        float2 scale = (sampling & normalized_coords_flag) != 0 ? float2(1.0f) : 1.0f / float2(width, height);
        float2 position = uv.p * scale;
        LevelBlend levels = FindLevels(sampling, lod.p);
        LevelGradient nearer = DifferentiateLevel(position, levels.level, seed);
        LevelGradient next = nearer;
        if (DependsOnNextLevel(sampling, lod.p))
            next = DifferentiateLevel(position, levels.next_level, seed);

        SampleGradient gradient = CombineLevels(nearer, next, levels.weight, seed);
        uv = diffPair(uv.p, gradient.position.xy * scale);
        lod = diffPair(lod.p, gradient.lod);
        if (grads == no_grads)
            return;

        AddLevelGrads(position, levels.level, (1.0f - levels.weight) * seed);
        if (levels.weight != 0.0f)
            AddLevelGrads(position, levels.next_level, levels.weight * seed);
    }

    void AddLevelGrads(float2 position, int level, float4 seed)
    {
        SampleTaps axes[3] = FindAxes(position, level);
        if (FiltersLinearly(sampling))
            AddTapGrads<4>(FindGradLevel(level), axes, seed);
        else
            AddTapGrads<1>(FindGradLevel(level), axes, seed);
    }

    LevelGradient DifferentiateLevel(float2 position, int level, float4 seed)
    {
        if (HoldsSoftwareTexels(sampling))
            return DifferentiateTexels(FindSoftwareLevel(level), position, level, seed);
        return DifferentiateTexels(FindHardwareLevel(level), position, level, seed);
    }

    LevelGradient DifferentiateTexels<T : ITextureLevel>(T texels, float2 position, int level, float4 seed)
    {
        SampleTaps axes[3] = FindAxes(position, level);
        LevelGradient gradient = FiltersLinearly(sampling) ? DifferentiateTaps<T, 4>(texels, axes, seed)
                                                           : DifferentiateTaps<T, 1>(texels, axes, seed);
        gradient.slope *= float3(float2(MeasureLevel(level)), 1.0f);
        return gradient;
    }
};

extension<E : ITexelEncoding> Texture3DView<E>
{
    [BackwardDerivative(SampleBackward)]
    float4 Sample(float3 uv, float lod = 0.0f)
    {
        if (HoldsSoftwareTexels(sampling))
            return SampleExact(uv, lod);

        float3 position = (sampling & normalized_coords_flag) != 0 ? uv : uv / float3(width, height, depth);
        uint32_t encoding = FindEncoding(format);
        if (encoding == uint32_texels)
            return FillMissingAlpha(float4(SampleVolume<uint4>(handle, position, lod)), format);
        if (encoding == sint32_texels)
            return FillMissingAlpha(float4(SampleVolume<int4>(handle, position, lod)), format);
        return FillMissingAlpha(SampleVolume<float4>(handle, position, lod), format);
    }

    [BackwardDerivative(SampleFootprintBackward)]
    float4 SampleFootprint(float3 uv, float3 across, float3 down)
    {
        bool is_normalized = (sampling & normalized_coords_flag) != 0;
        if (HoldsSoftwareTexels(sampling))
        {
            float3 texels = is_normalized ? float3(width, height, depth) : float3(1.0f);
            return SampleExact(uv, FindFootprintLod(across * texels, down * texels));
        }

        float3 scale = is_normalized ? float3(1.0f) : 1.0f / float3(width, height, depth);
        float3 position = uv * scale;
        uint32_t encoding = FindEncoding(format);
        if (encoding == uint32_texels)
            return FillMissingAlpha(float4(SampleVolumeFootprint<uint4>(handle, position, across * scale, down * scale)), format);
        if (encoding == sint32_texels)
            return FillMissingAlpha(float4(SampleVolumeFootprint<int4>(handle, position, across * scale, down * scale)), format);
        return FillMissingAlpha(SampleVolumeFootprint<float4>(handle, position, across * scale, down * scale), format);
    }

    [BackwardDerivative(SampleBackward)]
    float4 SampleExact(float3 uvw, float lod = 0.0f)
    {
        float3 position = (sampling & normalized_coords_flag) != 0 ? uvw : uvw / float3(width, height, depth);
        LevelBlend levels = FindLevels(sampling, lod);
        float4 nearer = SampleExactLevel(position, levels.level);
        if (levels.weight == 0.0f)
            return nearer;
        return Blend(nearer, SampleExactLevel(position, levels.next_level), levels.weight);
    }

    [ForceInline]
    float4 SampleExactLevel(float3 position, int level)
    {
        if (HoldsSoftwareTexels(sampling))
            return FilterLevel(FindSoftwareLevel(level), position, level);
        return FilterLevel(FindHardwareLevel(level), position, level);
    }

    SampleTaps[3] FindAxes(float3 position, int level)
    {
        uint3 size = MeasureLevel(level);
        SampleTaps axes[3] = {
            FindSampleTaps(position.x, size.x, sampling, 0),
            FindSampleTaps(position.y, size.y, sampling, 1),
            FindSampleTaps(position.z, size.z, sampling, 2),
        };
        return axes;
    }

    float4 FilterLevel<T : ITextureLevel>(T texels, float3 position, int level)
    {
        SampleTaps axes[3] = FindAxes(position, level);
        if (!FiltersLinearly(sampling))
            return FilterTaps<T, 1>(texels, axes);
        return FilterTaps<T, 8>(texels, axes);
    }

    void SampleFootprintBackward(inout DifferentialPair<float3> uvw,
                                 inout DifferentialPair<float3> across,
                                 inout DifferentialPair<float3> down,
                                 float4 seed)
    {
        float3 texels = (sampling & normalized_coords_flag) != 0 ? float3(width, height, depth) : float3(1.0f);
        float3 across_texels = float3(across.p * texels);
        float3 down_texels = float3(down.p * texels);
        var lod = diffPair(FindFootprintLod(across_texels, down_texels), 0.0f);
        SampleBackward(uvw, lod, seed);

        var slope = DifferentiateFootprint(across_texels, down_texels, lod.d);
        across = diffPair(across.p, slope.across * texels);
        down = diffPair(down.p, slope.down * texels);
    }

    void SampleBackward(inout DifferentialPair<float3> uvw, inout DifferentialPair<float> lod, float4 seed)
    {
        float3 scale = (sampling & normalized_coords_flag) != 0 ? float3(1.0f) : 1.0f / float3(width, height, depth);
        float3 position = uvw.p * scale;
        LevelBlend levels = FindLevels(sampling, lod.p);
        LevelGradient nearer = DifferentiateLevel(position, levels.level, seed);
        LevelGradient next = nearer;
        if (DependsOnNextLevel(sampling, lod.p))
            next = DifferentiateLevel(position, levels.next_level, seed);

        SampleGradient gradient = CombineLevels(nearer, next, levels.weight, seed);
        uvw = diffPair(uvw.p, gradient.position * scale);
        lod = diffPair(lod.p, gradient.lod);
        if (grads == no_grads)
            return;

        AddLevelGrads(position, levels.level, (1.0f - levels.weight) * seed);
        if (levels.weight != 0.0f)
            AddLevelGrads(position, levels.next_level, levels.weight * seed);
    }

    void AddLevelGrads(float3 position, int level, float4 seed)
    {
        SampleTaps axes[3] = FindAxes(position, level);
        if (FiltersLinearly(sampling))
            AddTapGrads<8>(FindGradLevel(level), axes, seed);
        else
            AddTapGrads<1>(FindGradLevel(level), axes, seed);
    }

    LevelGradient DifferentiateLevel(float3 position, int level, float4 seed)
    {
        if (HoldsSoftwareTexels(sampling))
            return DifferentiateTexels(FindSoftwareLevel(level), position, level, seed);
        return DifferentiateTexels(FindHardwareLevel(level), position, level, seed);
    }

    LevelGradient DifferentiateTexels<T : ITextureLevel>(T texels, float3 position, int level, float4 seed)
    {
        SampleTaps axes[3] = FindAxes(position, level);
        LevelGradient gradient = FiltersLinearly(sampling) ? DifferentiateTaps<T, 8>(texels, axes, seed)
                                                           : DifferentiateTaps<T, 1>(texels, axes, seed);
        gradient.slope *= float3(MeasureLevel(level));
        return gradient;
    }
};

}  // namespace chrono_compute
