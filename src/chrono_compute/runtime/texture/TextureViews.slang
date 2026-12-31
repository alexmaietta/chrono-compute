// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/atomics/AtomicOperations.slang"
#include "chrono_compute/runtime/texture/Texels.slang"
#include "chrono_compute/runtime/texture/TextureSurfaces.slang"

namespace chrono_compute {

[ForceInline]
bool HoldsSoftwareTexels(uint32_t sampling)
{
    bool flagged = (sampling & software_texels_flag) != 0;
    __target_switch
    {
    case cuda:
        return flagged;
    default:
        if (texture_paths == any_texture_paths)
            return flagged;
        return texture_paths == software_texture_paths;
    }
}

struct TexelTaps<let N : int> {
    int3 texels[N];
    bool inside[N];
};

interface ITextureLevel
{
    void LoadTaps<let N : int>(TexelTaps<N> taps, out float4 texels[N]);
};

float4 LoadTexel<T : ITextureLevel>(T level, int3 texel)
{
    TexelTaps<1> taps = { { texel }, { true } };
    float4 texels[1];
    level.LoadTaps(taps, texels);
    return texels[0];
}

struct SoftwareLevel<E : ITexelEncoding> : ITextureLevel
{
    uint64_t address;
    uint2 extent;
    uint32_t format;

    uint64_t Locate(int3 texel)
    {
        uint row = uint(texel.z) * extent.y + uint(texel.y);
        uint64_t index = uint64_t(row) * uint64_t(extent.x) + uint64_t(uint(texel.x));
        return address + index * uint64_t(MeasureTexel(format));
    }

    void LoadTaps<let N : int>(TexelTaps<N> taps, out float4 texels[N])
    {
        uint32_t size = MeasureTexel(format);
        uint4 words[N];
        [ForceUnroll]
        for (int tap = 0; tap < N; ++tap)
            words[tap] = ReadTexelBits(taps.inside[tap] ? Locate(taps.texels[tap]) : address, size);

        E.Unpack<N>(words, format, texels);
        [ForceUnroll]
        for (int tap = 0; tap < N; ++tap)
            texels[tap] = taps.inside[tap] ? texels[tap] : float4(0.0f);
    }
};

SoftwareLevel<E> FindPackedLevel<E : ITexelEncoding>(uint64_t texels, uint3 size, int level, uint32_t format)
{
    uint64_t earlier_texels = 0;
    for (int earlier = 0; earlier < level; ++earlier)
    {
        uint3 extent = max(size >> uint(earlier), uint3(1));
        earlier_texels += uint64_t(extent.x) * uint64_t(extent.y) * uint64_t(extent.z);
    }

    uint3 extent = max(size >> uint(level), uint3(1));
    return { texels + earlier_texels * uint64_t(MeasureTexel(format)), extent.xy, format };
}

float4 FillMissingAlpha(float4 texel, uint32_t format)
{
    static const uint32_t rgba_channels = 4;
    __target_switch
    {
    case cuda:
        return CountChannels(format) == rgba_channels ? texel : float4(texel.xyz, 1.0f);
    default:
        return texel;
    }
}

struct HardwareLineLevel : ITextureLevel
{
    uint64_t handle;
    int level;
    uint32_t format;

    void LoadTaps<let N : int>(TexelTaps<N> taps, out float4 texels[N])
    {
        uint32_t encoding = FindEncoding(format);
        [ForceUnroll]
        for (int tap = 0; tap < N; ++tap)
        {
            int position = taps.texels[tap].x;
            if (!taps.inside[tap])
                texels[tap] = float4(0.0f);
            else if (encoding == uint32_texels)
                texels[tap] = FillMissingAlpha(float4(LoadLine<uint4>(handle, position, level)), format);
            else if (encoding == sint32_texels)
                texels[tap] = FillMissingAlpha(float4(LoadLine<int4>(handle, position, level)), format);
            else
                texels[tap] = FillMissingAlpha(LoadLine<float4>(handle, position, level), format);
        }
    }
};

struct HardwareImageLevel : ITextureLevel
{
    uint64_t handle;
    int level;
    uint32_t format;

    void LoadTaps<let N : int>(TexelTaps<N> taps, out float4 texels[N])
    {
        uint32_t encoding = FindEncoding(format);
        [ForceUnroll]
        for (int tap = 0; tap < N; ++tap)
        {
            int2 position = taps.texels[tap].xy;
            if (!taps.inside[tap])
                texels[tap] = float4(0.0f);
            else if (encoding == uint32_texels)
                texels[tap] = FillMissingAlpha(float4(LoadImage<uint4>(handle, position, level)), format);
            else if (encoding == sint32_texels)
                texels[tap] = FillMissingAlpha(float4(LoadImage<int4>(handle, position, level)), format);
            else
                texels[tap] = FillMissingAlpha(LoadImage<float4>(handle, position, level), format);
        }
    }
};

struct HardwareVolumeLevel : ITextureLevel
{
    uint64_t handle;
    int level;
    uint32_t format;

    void LoadTaps<let N : int>(TexelTaps<N> taps, out float4 texels[N])
    {
        uint32_t encoding = FindEncoding(format);
        [ForceUnroll]
        for (int tap = 0; tap < N; ++tap)
        {
            int3 position = taps.texels[tap];
            if (!taps.inside[tap])
                texels[tap] = float4(0.0f);
            else if (encoding == uint32_texels)
                texels[tap] = FillMissingAlpha(float4(LoadVolume<uint4>(handle, position, level)), format);
            else if (encoding == sint32_texels)
                texels[tap] = FillMissingAlpha(float4(LoadVolume<int4>(handle, position, level)), format);
            else
                texels[tap] = FillMissingAlpha(LoadVolume<float4>(handle, position, level), format);
        }
    }
};

void AddTexelGrad(SoftwareLevel<Float32Texels> grads, int3 texel, float4 slope)
{
    Ptr<float> channels = Ptr<float>(grads.Locate(texel));
    [ForceUnroll]
    for (int channel = 0; channel < 4; ++channel)
    {
        bool carries_slope = channel < int(CountChannels(grads.format)) && slope[channel] != 0.0f;
        if (carries_slope)
            AddOperation.Apply(channels + channel, slope[channel]);
    }
}

float4 TakeTexelGrad(SoftwareLevel<Float32Texels> grads, int3 texel)
{
    Ptr<float> channels = Ptr<float>(grads.Locate(texel));
    float4 taken = float4(0.0f);
    [ForceUnroll]
    for (int channel = 0; channel < 4; ++channel)
    {
        if (channel >= int(CountChannels(grads.format)))
            break;
        taken[channel] = ReadWithOwnAdds<float>(channels + channel);
        ClearWithOwnAdds<float>(channels + channel);
    }
    return taken;
}

extension<E : ITexelEncoding> Texture1DView<E>
{
    uint MeasureLevel(int level)
    {
        return max(width >> level, 1u);
    }

    [BackwardDerivative(LoadBackward)]
    float4 Load(int texel, int level = 0)
    {
        if (HoldsSoftwareTexels(sampling))
            return LoadTexel(FindSoftwareLevel(level), int3(texel, 0, 0));
        return LoadTexel(FindHardwareLevel(level), int3(texel, 0, 0));
    }

    void LoadBackward(int texel, int level, float4 seed)
    {
        if (HoldsGrad(texel, level))
            AddTexelGrad(FindGradLevel(level), int3(texel, 0, 0), seed);
    }

    [BackwardDerivative(StoreBackward)]
    void Store(int texel, float4 value, int level = 0)
    {
        if (is_backward_pass || surfaces == no_surfaces)
            return;

        uint4 words = PackTexel(value, format);
        uint32_t size = MeasureTexel(format);
        if (HoldsSoftwareTexels(sampling))
            WriteTexelBits(FindSoftwareLevel(level).Locate(int3(texel, 0, 0)), size, words);
        else
            WriteLine(FindSurface(surfaces, level), texel, words, size);
    }

    void StoreBackward(int texel, inout DifferentialPair<float4> value, int level)
    {
        float4 slope = float4(0.0f);
        if (HoldsGrad(texel, level))
            slope = TakeTexelGrad(FindGradLevel(level), int3(texel, 0, 0));
        value = diffPair(value.p, select(KeepsValue(value.p, FindEncoding(format)), slope, float4(0.0f)));
    }

    bool HoldsGrad(int texel, int level)
    {
        return grads != no_grads && uint(texel) < MeasureLevel(level);
    }

    SoftwareLevel<E> FindSoftwareLevel(int level)
    {
        return FindPackedLevel<E>(handle, uint3(width, 1, 1), level, format);
    }

    SoftwareLevel<Float32Texels> FindGradLevel(int level)
    {
        return FindPackedLevel<Float32Texels>(grads, uint3(width, 1, 1), level, DescribeGradFormat(format));
    }

    HardwareLineLevel FindHardwareLevel(int level)
    {
        return { handle, level, format };
    }
};

extension<E : ITexelEncoding> Texture2DView<E>
{
    uint2 MeasureLevel(int level)
    {
        return max(uint2(width, height) >> level, uint2(1));
    }

    [BackwardDerivative(LoadBackward)]
    float4 Load(int2 texel, int level = 0)
    {
        if (HoldsSoftwareTexels(sampling))
            return LoadTexel(FindSoftwareLevel(level), int3(texel, 0));
        return LoadTexel(FindHardwareLevel(level), int3(texel, 0));
    }

    void LoadBackward(int2 texel, int level, float4 seed)
    {
        if (HoldsGrad(texel, level))
            AddTexelGrad(FindGradLevel(level), int3(texel, 0), seed);
    }

    [BackwardDerivative(StoreBackward)]
    void Store(int2 texel, float4 value, int level = 0)
    {
        if (is_backward_pass || surfaces == no_surfaces)
            return;

        uint4 words = PackTexel(value, format);
        uint32_t size = MeasureTexel(format);
        if (HoldsSoftwareTexels(sampling))
            WriteTexelBits(FindSoftwareLevel(level).Locate(int3(texel, 0)), size, words);
        else
            WriteImage(FindSurface(surfaces, level), texel, words, size);
    }

    void StoreBackward(int2 texel, inout DifferentialPair<float4> value, int level)
    {
        float4 slope = float4(0.0f);
        if (HoldsGrad(texel, level))
            slope = TakeTexelGrad(FindGradLevel(level), int3(texel, 0));
        value = diffPair(value.p, select(KeepsValue(value.p, FindEncoding(format)), slope, float4(0.0f)));
    }

    bool HoldsGrad(int2 texel, int level)
    {
        return grads != no_grads && all(uint2(texel) < MeasureLevel(level));
    }

    SoftwareLevel<E> FindSoftwareLevel(int level)
    {
        return FindPackedLevel<E>(handle, uint3(width, height, 1), level, format);
    }

    SoftwareLevel<Float32Texels> FindGradLevel(int level)
    {
        return FindPackedLevel<Float32Texels>(grads, uint3(width, height, 1), level, DescribeGradFormat(format));
    }

    HardwareImageLevel FindHardwareLevel(int level)
    {
        return { handle, level, format };
    }
};

extension<E : ITexelEncoding> Texture3DView<E>
{
    uint3 MeasureLevel(int level)
    {
        return max(uint3(width, height, depth) >> level, uint3(1));
    }

    [BackwardDerivative(LoadBackward)]
    float4 Load(int3 texel, int level = 0)
    {
        if (HoldsSoftwareTexels(sampling))
            return LoadTexel(FindSoftwareLevel(level), texel);
        return LoadTexel(FindHardwareLevel(level), texel);
    }

    void LoadBackward(int3 texel, int level, float4 seed)
    {
        if (HoldsGrad(texel, level))
            AddTexelGrad(FindGradLevel(level), texel, seed);
    }

    [BackwardDerivative(StoreBackward)]
    void Store(int3 texel, float4 value, int level = 0)
    {
        if (is_backward_pass || surfaces == no_surfaces)
            return;

        uint4 words = PackTexel(value, format);
        uint32_t size = MeasureTexel(format);
        if (HoldsSoftwareTexels(sampling))
            WriteTexelBits(FindSoftwareLevel(level).Locate(texel), size, words);
        else
            WriteVolume(FindSurface(surfaces, level), texel, words, size);
    }

    void StoreBackward(int3 texel, inout DifferentialPair<float4> value, int level)
    {
        float4 slope = float4(0.0f);
        if (HoldsGrad(texel, level))
            slope = TakeTexelGrad(FindGradLevel(level), texel);
        value = diffPair(value.p, select(KeepsValue(value.p, FindEncoding(format)), slope, float4(0.0f)));
    }

    bool HoldsGrad(int3 texel, int level)
    {
        return grads != no_grads && all(uint3(texel) < MeasureLevel(level));
    }

    SoftwareLevel<E> FindSoftwareLevel(int level)
    {
        return FindPackedLevel<E>(handle, uint3(width, height, depth), level, format);
    }

    SoftwareLevel<Float32Texels> FindGradLevel(int level)
    {
        return FindPackedLevel<Float32Texels>(grads, uint3(width, height, depth), level, DescribeGradFormat(format));
    }

    HardwareVolumeLevel FindHardwareLevel(int level)
    {
        return { handle, level, format };
    }
};

static const int cube_face_count = 6;

extension TextureCubeView
{
    uint MeasureLevel(int level)
    {
        return max(width >> level, 1u);
    }

    SoftwareLevel<E> FindPackedFaces<E : ITexelEncoding>(uint64_t texels, int level, uint32_t texel_format)
    {
        uint64_t earlier_texels = 0;
        for (int earlier = 0; earlier < level; ++earlier)
            earlier_texels += uint64_t(MeasureLevel(earlier) * MeasureLevel(earlier) * uint(cube_face_count));
        return { texels + earlier_texels * uint64_t(MeasureTexel(texel_format)), uint2(MeasureLevel(level)), texel_format };
    }

    SoftwareLevel<AnyTexels> FindSoftwareLevel(int level)
    {
        return FindPackedFaces<AnyTexels>(handle, level, format);
    }

    SoftwareLevel<Float32Texels> FindGradLevel(int level)
    {
        return FindPackedFaces<Float32Texels>(grads, level, DescribeGradFormat(format));
    }

    [BackwardDerivative(StoreBackward)]
    void Store(int3 texel, float4 value, int level = 0)
    {
        if (is_backward_pass || surfaces == no_surfaces)
            return;
        if (HoldsSoftwareTexels(sampling))
        {
            WriteTexelBits(FindSoftwareLevel(level).Locate(texel), MeasureTexel(format), PackTexel(value, format));
            return;
        }
        WriteFaces(FindSurface(surfaces, level), texel, PackTexel(value, format), MeasureTexel(format));
    }

    void StoreBackward(int3 texel, inout DifferentialPair<float4> value, int level)
    {
        float4 slope = float4(0.0f);
        bool is_inside = all(uint3(texel) < uint3(uint2(MeasureLevel(level)), uint(cube_face_count)));
        if (grads != no_grads && is_inside)
            slope = TakeTexelGrad(FindGradLevel(level), texel);
        value = diffPair(value.p, select(KeepsValue(value.p, FindEncoding(format)), slope, float4(0.0f)));
    }
};

}  // namespace chrono_compute
