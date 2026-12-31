// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/texture/kernels/TextureKernels.h"
#include "chrono_compute/runtime/texture/TextureViews.slang"

static const int taps_per_axis = 2;
static const int max_tap_count = taps_per_axis * taps_per_axis * taps_per_axis;

struct AxisTaps {
    int first;
    int second;
    int count;
};

AxisTaps FindAxisTaps(int target, int source_size, int target_size)
{
    if (source_size == target_size)
        return { target, target, 1 };
    return { 2 * target, min(2 * target + 1, source_size - 1), 2 };
}

struct TexelPosition {
    int layer;
    int x;
    int y;
    int z;
};

struct LevelTaps {
    AxisTaps axes[3];
    uint4 words[max_tap_count];
};

int FindTapIndex(int x, int y, int z)
{
    return (z * taps_per_axis + y) * taps_per_axis + x;
}

interface ILevelTexels
{
    uint4 ReadSource(TexelPosition texel);
    void WriteTarget(TexelPosition texel, uint4 words);
}

uint64_t LocateTexel(uint64_t base, MipExtent extent, TexelPosition texel, uint texel_size)
{
    uint row = uint((texel.layer * extent.depth + texel.z) * extent.height + texel.y);
    return base + uint64_t(row * uint(extent.width) + uint(texel.x)) * texel_size;
}

struct BufferLevels : ILevelTexels
{
    MipLevels levels;
    uint texel_size;

    uint4 ReadSource(TexelPosition texel)
    {
        return ReadTexelBits(LocateTexel(levels.source, levels.source_extent, texel, texel_size), texel_size);
    }

    void WriteTarget(TexelPosition texel, uint4 words)
    {
        WriteTexelBits(LocateTexel(levels.target, levels.target_extent, texel, texel_size), texel_size, words);
    }
}

struct SurfaceLevels : ILevelTexels
{
    MipSurfaces surfaces;
    uint texel_size;

    uint4 ReadSource(TexelPosition texel)
    {
        uint64_t surface = FindSurface(surfaces.levels.source, surfaces.target_level - 1);
        switch (surfaces.shape)
        {
        case line_surfaces:
            return ReadLine(surface, texel.x, texel_size);
        case volume_surfaces:
            return ReadVolume(surface, int3(texel.x, texel.y, texel.z), texel_size);
        case face_surfaces:
            return ReadFaces(surface, int3(texel.x, texel.y, texel.layer), texel_size);
        default:
            return ReadImage(surface, int2(texel.x, texel.y), texel_size);
        }
    }

    void WriteTarget(TexelPosition texel, uint4 words)
    {
        uint64_t surface = FindSurface(surfaces.levels.target, surfaces.target_level);
        switch (surfaces.shape)
        {
        case line_surfaces:
            WriteLine(surface, texel.x, words, texel_size);
            break;
        case volume_surfaces:
            WriteVolume(surface, int3(texel.x, texel.y, texel.z), words, texel_size);
            break;
        case face_surfaces:
            WriteFaces(surface, int3(texel.x, texel.y, texel.layer), words, texel_size);
            break;
        default:
            WriteImage(surface, int2(texel.x, texel.y), words, texel_size);
            break;
        }
    }
}

LevelTaps ReadTaps<T : ILevelTexels>(T texels, MipLevels levels, TexelPosition position)
{
    MipExtent source = levels.source_extent;
    MipExtent target = levels.target_extent;
    LevelTaps taps;
    taps.axes[0] = FindAxisTaps(position.x, source.width, target.width);
    taps.axes[1] = FindAxisTaps(position.y, source.height, target.height);
    taps.axes[2] = FindAxisTaps(position.z, source.depth, target.depth);

    [ForceUnroll]
    for (int z = 0; z < taps_per_axis; ++z)
        [ForceUnroll]
        for (int y = 0; y < taps_per_axis; ++y)
            [ForceUnroll]
            for (int x = 0; x < taps_per_axis; ++x)
            {
                TexelPosition tap = {
                    position.layer,
                    x == 0 ? taps.axes[0].first : taps.axes[0].second,
                    y == 0 ? taps.axes[1].first : taps.axes[1].second,
                    z == 0 ? taps.axes[2].first : taps.axes[2].second,
                };
                bool is_counted = x < taps.axes[0].count && y < taps.axes[1].count && z < taps.axes[2].count;
                taps.words[FindTapIndex(x, y, z)] = is_counted ? texels.ReadSource(tap) : uint4(0);
            }
    return taps;
}

bool AveragesIntegers(uint32_t encoding)
{
    switch (encoding)
    {
    case float16_texels:
    case float32_texels:
    case srgb8_texels:
        return false;
    default:
        return true;
    }
}

int ReadNarrowInteger(uint bits, uint32_t encoding)
{
    switch (encoding)
    {
    case snorm8_texels:
        return ExtendSign(bits, 8);
    case snorm16_texels:
        return ExtendSign(bits, 16);
    default:
        return int(bits);
    }
}

int64_t ReadWideInteger(uint bits, uint32_t encoding)
{
    return encoding == sint32_texels ? int64_t(int(bits)) : int64_t(bits);
}

float ReadReal(uint bits, uint32_t encoding)
{
    if (encoding == srgb8_texels)
        return DecodeSrgb(bits);
    if (encoding == float16_texels)
        return f16tof32(bits);
    return asfloat(bits);
}

uint WriteReal(float value, uint32_t encoding)
{
    if (encoding == srgb8_texels)
        return EncodeSrgb(value);
    if (encoding == float16_texels)
        return f32tof16(float(half(value)));
    return asuint(value);
}

__generic<T : __BuiltinIntegerType>
T DivideRoundingToEven(T sum, int count)
{
    int shift = int(firstbitlow(uint(count)));
    T quotient = sum >> shift;
    T twice_remainder = (sum - (quotient << shift)) * T(2);
    T tap_count = T(count);
    bool rounds_up = twice_remainder > tap_count || (twice_remainder == tap_count && (quotient & T(1)) != T(0));
    return rounds_up ? quotient + T(1) : quotient;
}

int CountTaps(LevelTaps taps)
{
    return taps.axes[0].count * taps.axes[1].count * taps.axes[2].count;
}

uint AverageNarrowIntegers(LevelTaps taps, int channel, uint channel_bits, uint32_t encoding)
{
    int sum = 0;
    [ForceUnroll]
    for (int tap = 0; tap < max_tap_count; ++tap)
        sum += ReadNarrowInteger(ExtractChannelBits(taps.words[tap], channel, channel_bits), encoding);
    return uint(DivideRoundingToEven(sum, CountTaps(taps)));
}

uint AverageWideIntegers(LevelTaps taps, int channel, uint32_t encoding)
{
    static const uint wide_channel_bits = 32;
    int64_t sum = 0;
    [ForceUnroll]
    for (int tap = 0; tap < max_tap_count; ++tap)
        sum += ReadWideInteger(ExtractChannelBits(taps.words[tap], channel, wide_channel_bits), encoding);
    return uint(DivideRoundingToEven(sum, CountTaps(taps)));
}

float BlendPair(float first, float second, AxisTaps axis)
{
    precise float blended = axis.count == 2 ? (first + second) * 0.5f : first;
    return blended;
}

uint AverageReals(LevelTaps taps, int channel, uint channel_bits, uint32_t encoding)
{
    float planes[taps_per_axis];
    [ForceUnroll]
    for (int z = 0; z < taps_per_axis; ++z)
    {
        float rows[taps_per_axis];
        [ForceUnroll]
        for (int y = 0; y < taps_per_axis; ++y)
        {
            float first = ReadReal(ExtractChannelBits(taps.words[FindTapIndex(0, y, z)], channel, channel_bits), encoding);
            float second = ReadReal(ExtractChannelBits(taps.words[FindTapIndex(1, y, z)], channel, channel_bits), encoding);
            rows[y] = BlendPair(first, second, taps.axes[0]);
        }
        planes[z] = BlendPair(rows[0], rows[1], taps.axes[1]);
    }
    return WriteReal(BlendPair(planes[0], planes[1], taps.axes[2]), encoding);
}

void Downsample<T : ILevelTexels>(T texels, MipLevels levels, uint3 thread)
{
    MipExtent target = levels.target_extent;
    bool is_inside = int(thread.x) < target.width && int(thread.y) < target.height &&
                     int(thread.z) < target.depth * levels.layer_count;
    if (!is_inside)
        return;

    TexelPosition position = {
        int(thread.z) / target.depth,
        int(thread.x),
        int(thread.y),
        int(thread.z) % target.depth,
    };
    LevelTaps taps = ReadTaps(texels, levels, position);

    uint32_t texel_encoding = FindEncoding(levels.format);
    uint channel_bits = MeasureChannel(texel_encoding) * 8;
    uint4 averaged = uint4(0);
    [ForceUnroll]
    for (int channel = 0; channel < 4; ++channel)
    {
        if (channel >= int(CountChannels(levels.format)))
            break;
        uint32_t encoding = FindChannelEncoding(texel_encoding, channel);
        uint bits = 0;
        if (!AveragesIntegers(encoding))
            bits = AverageReals(taps, channel, channel_bits, encoding);
        else if (channel_bits == 32)
            bits = AverageWideIntegers(taps, channel, encoding);
        else
            bits = AverageNarrowIntegers(taps, channel, channel_bits, encoding);
        InsertChannelBits(averaged, channel, channel_bits, bits);
    }
    texels.WriteTarget(position, averaged);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void DownsampleBufferLevel(uniform MipLevels levels, uint3 thread: SV_DispatchThreadID)
{
    BufferLevels texels = { levels, MeasureTexel(levels.format) };
    Downsample(texels, levels, thread);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void DownsampleSurfaceLevel(uniform MipSurfaces surfaces, uint3 thread: SV_DispatchThreadID)
{
    SurfaceLevels texels = { surfaces, MeasureTexel(surfaces.levels.format) };
    Downsample(texels, surfaces.levels, thread);
}

struct AxisShare {
    int target;
    float weight;
};

AxisShare FindAxisShare(int source, int source_size, int target_size)
{
    if (source_size == target_size)
        return { source, 1.0f };

    int target = source / taps_per_axis;
    return { target, target < target_size ? 0.5f : 0.0f };
}

[shader("compute")]
[numthreads(64, 1, 1)]
void SpreadLevelGrads(uniform MipLevels levels, uint3 thread: SV_DispatchThreadID)
{
    MipExtent source = levels.source_extent;
    MipExtent target = levels.target_extent;
    int3 texel = int3(thread);
    if (texel.x >= source.width || texel.y >= source.height || texel.z >= source.depth * levels.layer_count)
        return;

    TexelPosition finer = { texel.z / source.depth, texel.x, texel.y, texel.z % source.depth };
    AxisShare x = FindAxisShare(finer.x, source.width, target.width);
    AxisShare y = FindAxisShare(finer.y, source.height, target.height);
    AxisShare z = FindAxisShare(finer.z, source.depth, target.depth);
    float weight = x.weight * y.weight * z.weight;
    if (weight == 0.0f)
        return;

    TexelPosition coarser = { finer.layer, x.target, y.target, z.target };
    uint texel_size = MeasureTexel(levels.format);
    Ptr<float> finer_grads = Ptr<float>(LocateTexel(levels.source, source, finer, texel_size));
    Ptr<float> coarser_grads = Ptr<float>(LocateTexel(levels.target, target, coarser, texel_size));
    for (int channel = 0; channel < int(CountChannels(levels.format)); ++channel)
        finer_grads[channel] += weight * coarser_grads[channel];
}
