// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/texture/TextureFiltering.slang"

namespace chrono_compute {

struct CubeFace {
    float3 normal;
    float3 right;
    float3 down;
};

CubeFace DescribeCubeFace(int face)
{
    switch (face)
    {
    case 0:
        return { float3(1, 0, 0), float3(0, 0, -1), float3(0, -1, 0) };
    case 1:
        return { float3(-1, 0, 0), float3(0, 0, 1), float3(0, -1, 0) };
    case 2:
        return { float3(0, 1, 0), float3(1, 0, 0), float3(0, 0, 1) };
    case 3:
        return { float3(0, -1, 0), float3(1, 0, 0), float3(0, 0, -1) };
    case 4:
        return { float3(0, 0, 1), float3(1, 0, 0), float3(0, -1, 0) };
    default:
        return { float3(0, 0, -1), float3(-1, 0, 0), float3(0, -1, 0) };
    }
}

int FindCubeFace(float3 direction)
{
    float3 size = abs(direction);
    if (size.z >= size.x && size.z >= size.y)
        return direction.z >= 0.0f ? 4 : 5;
    if (size.y >= size.x)
        return direction.y >= 0.0f ? 2 : 3;
    return direction.x >= 0.0f ? 0 : 1;
}

struct CubePosition {
    int face;
    float2 uv;
};

[Differentiable]
float2 LocateOnFace(float3 direction, no_diff CubeFace face)
{
    float depth = dot(direction, face.normal);
    float2 slope = float2(dot(direction, face.right), dot(direction, face.down)) / depth;
    return 0.5f * slope + 0.5f;
}

CubePosition LocateOnCube(float3 direction)
{
    int face = FindCubeFace(direction);
    return { face, LocateOnFace(direction, DescribeCubeFace(face)) };
}

int3 FoldOntoCube(int3 texel, int size)
{
    bool2 is_outside = uint2(texel.xy) >= uint2(size);
    if (!any(is_outside))
        return texel;

    CubeFace face = DescribeCubeFace(texel.z);
    float edge_center = 1.0f - 1.0f / float(size);
    float2 center = (2.0f * float2(texel.xy) + 1.0f) / float(size) - 1.0f;
    float2 folded = select(is_outside, sign(center), center);
    float3 direction = face.normal * edge_center + face.right * folded.x + face.down * folded.y;

    CubePosition neighbor = LocateOnCube(direction);
    return int3(clamp(int2(neighbor.uv * float(size)), 0, size - 1), neighbor.face);
}

TexelTaps<4> FindCubeTaps(CubePosition position, int size, out float2 weight)
{
    float2 centered = position.uv * float(size) - 0.5f;
    int2 first = int2(floor(centered));
    weight = centered - floor(centered);

    TexelTaps<4> taps;
    [ForceUnroll]
    for (int tap = 0; tap < 4; ++tap)
    {
        int2 texel = first + int2(tap & 1, tap >> 1);
        bool is_corner = all(uint2(texel) >= uint2(size));
        taps.texels[tap] = is_corner ? int3(0) : FoldOntoCube(int3(texel, position.face), size);
        taps.inside[tap] = !is_corner;
    }
    return taps;
}

static const float texels_around_corner = 3.0f;

void FillCubeCorner(TexelTaps<4> taps, inout float4 texels[4])
{
    float4 present = float4(0.0f);
    [ForceUnroll]
    for (int tap = 0; tap < 4; ++tap)
        present += taps.inside[tap] ? texels[tap] : float4(0.0f);
    [ForceUnroll]
    for (int tap = 0; tap < 4; ++tap)
        texels[tap] = taps.inside[tap] ? texels[tap] : present / texels_around_corner;
}

SampleTaps[3] DescribeCubeAxes(float2 weight)
{
    AddressedTexel unused = { 0, true };
    SampleTaps axes[3] = { { unused, unused, weight.x }, { unused, unused, weight.y }, { unused, unused, 0.0f } };
    return axes;
}

float4 FilterCubeFaces<T : ITextureLevel>(T level, CubePosition position, int size)
{
    float2 weight;
    TexelTaps<4> taps = FindCubeTaps(position, size, weight);
    float4 texels[4];
    level.LoadTaps(taps, texels);
    FillCubeCorner(taps, texels);
    return BlendTaps<4>(texels, DescribeCubeAxes(weight));
}

LevelGradient DifferentiateCubeFaces<T : ITextureLevel>(T level, CubePosition position, int size, float4 seed)
{
    float2 weight;
    TexelTaps<4> taps = FindCubeTaps(position, size, weight);
    float4 texels[4];
    level.LoadTaps(taps, texels);
    FillCubeCorner(taps, texels);
    return DifferentiateBlend<4>(texels, DescribeCubeAxes(weight), seed);
}

void AddCubeTapGrads(SoftwareLevel<Float32Texels> grads, CubePosition position, int size, float4 seed)
{
    float2 weight;
    TexelTaps<4> taps = FindCubeTaps(position, size, weight);
    SampleTaps axes[3] = DescribeCubeAxes(weight);
    float corner_share = 0.0f;
    [ForceUnroll]
    for (int tap = 0; tap < 4; ++tap)
        corner_share += taps.inside[tap] ? 0.0f : WeighTap<4>(axes, tap);

    [ForceUnroll]
    for (int tap = 0; tap < 4; ++tap)
    {
        float share = WeighTap<4>(axes, tap) + corner_share / texels_around_corner;
        if (taps.inside[tap])
            AddTexelGrad(grads, taps.texels[tap], share * seed);
    }
}

struct HardwareCubeLevel : ITextureLevel
{
    uint64_t handle;
    int level;
    uint32_t format;
    int size;

    float3 AimAtTexel(int3 texel)
    {
        CubeFace face = DescribeCubeFace(texel.z);
        float2 center = (2.0f * float2(texel.xy) + 1.0f) / float(size) - 1.0f;
        return face.normal + face.right * center.x + face.down * center.y;
    }

    void LoadTaps<let N : int>(TexelTaps<N> taps, out float4 texels[N])
    {
        uint32_t encoding = FindEncoding(format);
        [ForceUnroll]
        for (int tap = 0; tap < N; ++tap)
        {
            float3 direction = AimAtTexel(taps.texels[tap]);
            float lod = float(level);
            if (!taps.inside[tap])
                texels[tap] = float4(0.0f);
            else if (encoding == uint32_texels)
                texels[tap] = FillMissingAlpha(float4(SampleCube<uint4>(handle, direction, lod)), format);
            else if (encoding == sint32_texels)
                texels[tap] = FillMissingAlpha(float4(SampleCube<int4>(handle, direction, lod)), format);
            else
                texels[tap] = FillMissingAlpha(SampleCube<float4>(handle, direction, lod), format);
        }
    }
};

[Differentiable]
float2 ProjectOntoFace(float3 direction, float3 change, no_diff CubeFace face, no_diff float size)
{
    float depth = dot(direction, face.normal);
    float2 offset = float2(dot(direction, face.right), dot(direction, face.down));
    float2 offset_change = float2(dot(change, face.right), dot(change, face.down));
    float2 slope_change = (offset_change - offset / depth * dot(change, face.normal)) / depth;
    return 0.5f * size * slope_change;
}

extension TextureCubeView
{
    [ForceInline]
    float4 FilterLevel(CubePosition position, int level)
    {
        SoftwareLevel<AnyTexels> faces = FindSoftwareLevel(level);
        int size = int(MeasureLevel(level));
        if (FiltersLinearly(sampling))
            return FilterCubeFaces(faces, position, size);

        return LoadTexel(faces, FindClosestTexel(position, size));
    }

    int3 FindClosestTexel(CubePosition position, int size)
    {
        return int3(clamp(int2(position.uv * float(size)), 0, size - 1), position.face);
    }

    float4 SampleFaces(float3 direction, float lod)
    {
        CubePosition position = LocateOnCube(direction);
        LevelBlend levels = FindLevels(sampling, lod);
        float4 nearer = FilterLevel(position, levels.level);
        if (levels.weight == 0.0f)
            return nearer;
        return Blend(nearer, FilterLevel(position, levels.next_level), levels.weight);
    }

    void SampleBackward(inout DifferentialPair<float3> direction, inout DifferentialPair<float> lod, float4 seed)
    {
        CubePosition position = LocateOnCube(direction.p);
        LevelBlend levels = FindLevels(sampling, lod.p);
        LevelGradient nearer = DifferentiateLevel(position, levels.level, seed);
        LevelGradient next = nearer;
        if (DependsOnNextLevel(sampling, lod.p))
            next = DifferentiateLevel(position, levels.next_level, seed);

        SampleGradient gradient = CombineLevels(nearer, next, levels.weight, seed);
        lod = diffPair(lod.p, gradient.lod);
        direction = diffPair(direction.p, float3(0.0f));
        bwd_diff(LocateOnFace)(direction, DescribeCubeFace(position.face), gradient.position.xy);
        if (grads == no_grads)
            return;

        AddLevelGrads(position, levels.level, (1.0f - levels.weight) * seed);
        if (levels.weight != 0.0f)
            AddLevelGrads(position, levels.next_level, levels.weight * seed);
    }

    LevelGradient DifferentiateLevel(CubePosition position, int level, float4 seed)
    {
        if (HoldsSoftwareTexels(sampling))
            return DifferentiateFaces(FindSoftwareLevel(level), position, level, seed);

        HardwareCubeLevel faces = { handle, level, format, int(MeasureLevel(level)) };
        return DifferentiateFaces(faces, position, level, seed);
    }

    LevelGradient DifferentiateFaces<T : ITextureLevel>(T faces, CubePosition position, int level, float4 seed)
    {
        int size = int(MeasureLevel(level));
        if (!FiltersLinearly(sampling))
            return { LoadTexel(faces, FindClosestTexel(position, size)), float3(0.0f) };

        LevelGradient gradient = DifferentiateCubeFaces(faces, position, size, seed);
        gradient.slope *= float(size);
        return gradient;
    }

    void AddLevelGrads(CubePosition position, int level, float4 seed)
    {
        int size = int(MeasureLevel(level));
        if (FiltersLinearly(sampling))
            AddCubeTapGrads(FindGradLevel(level), position, size, seed);
        else
            AddTexelGrad(FindGradLevel(level), FindClosestTexel(position, size), seed);
    }

    float2 ProjectFootprint(float3 direction, float3 change)
    {
        return ProjectOntoFace(direction, change, DescribeCubeFace(FindCubeFace(direction)), float(width));
    }

    [BackwardDerivative(SampleBackward)]
    float4 Sample(float3 direction, float lod = 0.0f)
    {
        if (HoldsSoftwareTexels(sampling))
            return SampleFaces(direction, lod);

        uint32_t encoding = FindEncoding(format);
        if (encoding == uint32_texels)
            return FillMissingAlpha(float4(SampleCube<uint4>(handle, direction, lod)), format);
        if (encoding == sint32_texels)
            return FillMissingAlpha(float4(SampleCube<int4>(handle, direction, lod)), format);
        return FillMissingAlpha(SampleCube<float4>(handle, direction, lod), format);
    }

    void SampleFootprintBackward(inout DifferentialPair<float3> direction,
                                 inout DifferentialPair<float3> across,
                                 inout DifferentialPair<float3> down,
                                 float4 seed)
    {
        CubeFace face = DescribeCubeFace(FindCubeFace(direction.p));
        float2 across_texels = ProjectFootprint(direction.p, across.p);
        float2 down_texels = ProjectFootprint(direction.p, down.p);
        var lod = diffPair(FindFootprintLod(across_texels, down_texels), 0.0f);
        SampleBackward(direction, lod, seed);

        var slope = DifferentiateFootprint(across_texels, down_texels, lod.d);
        var direction_across = diffPair(direction.p, float3(0.0f));
        var direction_down = diffPair(direction.p, float3(0.0f));
        bwd_diff(ProjectOntoFace)(direction_across, across, face, float(width), slope.across);
        bwd_diff(ProjectOntoFace)(direction_down, down, face, float(width), slope.down);
        direction = diffPair(direction.p, direction.d + direction_across.d + direction_down.d);
    }

    [BackwardDerivative(SampleFootprintBackward)]
    float4 SampleFootprint(float3 direction, float3 across, float3 down)
    {
        if (HoldsSoftwareTexels(sampling))
        {
            float2 across_texels = ProjectFootprint(direction, across);
            float2 down_texels = ProjectFootprint(direction, down);
            return SampleFaces(direction, FindFootprintLod(across_texels, down_texels));
        }

        uint32_t encoding = FindEncoding(format);
        if (encoding == uint32_texels)
            return FillMissingAlpha(float4(SampleCubeFootprint<uint4>(handle, direction, across, down)), format);
        if (encoding == sint32_texels)
            return FillMissingAlpha(float4(SampleCubeFootprint<int4>(handle, direction, across, down)), format);
        return FillMissingAlpha(SampleCubeFootprint<float4>(handle, direction, across, down), format);
    }
};

}  // namespace chrono_compute
