// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/texture/SrgbCurve.h"
#include "chrono_compute/runtime/types/TextureView.h"

namespace chrono_compute {

static const int srgb_alpha_channel = 3;

uint32_t CountChannels(uint32_t format)
{
    return format & format_channel_mask;
}

uint32_t DescribeGradFormat(uint32_t format)
{
    return CountChannels(format) | (float32_texels << format_encoding_shift);
}

uint32_t MeasureChannel(uint32_t encoding)
{
    switch (encoding)
    {
    case unorm8_texels:
    case snorm8_texels:
    case srgb8_texels:
        return 1;
    case unorm16_texels:
    case snorm16_texels:
    case float16_texels:
        return 2;
    default:
        return 4;
    }
}

uint32_t MeasureTexel(uint32_t format)
{
    return CountChannels(format) * MeasureChannel(FindEncoding(format));
}

uint32_t FindChannelEncoding(uint32_t encoding, int channel)
{
    bool is_srgb_alpha = encoding == srgb8_texels && channel == srgb_alpha_channel;
    return is_srgb_alpha ? unorm8_texels : encoding;
}

int ExtendSign(uint bits, uint width)
{
    uint unused = 32 - width;
    return int(bits << unused) >> unused;
}

float DivideByAllOnes(uint value, uint width)
{
    static const uint word_bits = 32;
    if (value == 0)
        return 0.0f;

    uint leading = firstbithigh(value);
    uint repeated = value << (word_bits - 1 - leading);
    for (uint span = width; span < word_bits; span *= 2)
        repeated |= repeated >> span;

    static const uint mantissa_bits = 23;
    uint inexact = 1;
    uint lowered_exponent = (word_bits - 1 + width - leading) << mantissa_bits;
    return asfloat(asuint(float(repeated | inexact)) - lowered_exponent);
}

float DecodeSigned(int value, uint width)
{
    float magnitude = DivideByAllOnes(uint(abs(value)), width - 1);
    return max(value < 0 ? -magnitude : magnitude, -1.0f);
}

float DecodeSrgb(uint code)
{
    return SrgbToLinear(DivideByAllOnes(code, 8));
}

uint EncodeSrgb(float linear)
{
    static const float largest_code = 255.0f;
    if (!(linear > 0.0f))
        return 0;

    float encoded = LinearToSrgb(min(linear, 1.0f));
    return uint(floor(encoded * largest_code + 0.5f));
}

interface IChannelEncoding
{
    static float Decode(uint bits, int channel);
};

interface ITexelEncoding
{
    static void Unpack<let N : int>(uint4 words[N], uint32_t format, out float4 texels[N]);
};

struct Unorm8Texels : IChannelEncoding
{
    static float Decode(uint bits, int channel) { return DivideByAllOnes(bits, 8); }
};

struct Snorm8Texels : IChannelEncoding
{
    static float Decode(uint bits, int channel) { return DecodeSigned(ExtendSign(bits, 8), 8); }
};

struct Unorm16Texels : IChannelEncoding
{
    static float Decode(uint bits, int channel) { return DivideByAllOnes(bits, 16); }
};

struct Snorm16Texels : IChannelEncoding
{
    static float Decode(uint bits, int channel) { return DecodeSigned(ExtendSign(bits, 16), 16); }
};

struct Uint32Texels : IChannelEncoding
{
    static float Decode(uint bits, int channel) { return float(bits); }
};

struct Sint32Texels : IChannelEncoding
{
    static float Decode(uint bits, int channel) { return float(asint(bits)); }
};

struct Float16Texels : IChannelEncoding
{
    static float Decode(uint bits, int channel) { return f16tof32(bits); }
};

struct Float32Texels : IChannelEncoding
{
    static float Decode(uint bits, int channel) { return asfloat(bits); }
};

struct Srgb8Texels : IChannelEncoding
{
    static float Decode(uint bits, int channel)
    {
        return channel == srgb_alpha_channel ? DivideByAllOnes(bits, 8) : DecodeSrgb(bits);
    }
};

uint EncodeNormalized(float value, float largest)
{
    return uint(int(floor(value * largest + 0.5f)));
}

uint EncodeChannel(float value, uint32_t encoding)
{
    switch (encoding)
    {
    case unorm8_texels:
        return EncodeNormalized(saturate(value), 255.0f);
    case snorm8_texels:
        return EncodeNormalized(clamp(value, -1.0f, 1.0f), 127.0f);
    case unorm16_texels:
        return EncodeNormalized(saturate(value), 65535.0f);
    case snorm16_texels:
        return EncodeNormalized(clamp(value, -1.0f, 1.0f), 32767.0f);
    case uint32_texels:
        return uint(value);
    case sint32_texels:
        return asuint(int(value));
    case float16_texels:
        return f32tof16(value);
    case srgb8_texels:
        return EncodeSrgb(value);
    default:
        return asuint(value);
    }
}

bool4 KeepsValue(float4 value, uint32_t encoding)
{
    switch (encoding)
    {
    case unorm8_texels:
    case unorm16_texels:
    case srgb8_texels:
        return value == saturate(value);
    case snorm8_texels:
    case snorm16_texels:
        return value == clamp(value, -1.0f, 1.0f);
    default:
        return bool4(true);
    }
}

uint MaskChannel(uint channel_bits)
{
    return channel_bits == 32 ? 0xffffffffu : (1u << channel_bits) - 1u;
}

uint PickWord(uint4 words, uint index)
{
    uint low = index == 0 ? words.x : words.y;
    uint high = index == 2 ? words.z : words.w;
    return index < 2 ? low : high;
}

uint ExtractChannelBits(uint4 words, int channel, uint channel_bits)
{
    uint position = uint(channel) * channel_bits;
    return (PickWord(words, position / 32) >> (position % 32)) & MaskChannel(channel_bits);
}

void InsertChannelBits(inout uint4 words, int channel, uint channel_bits, uint bits)
{
    uint position = uint(channel) * channel_bits;
    uint index = position / 32;
    uint shifted = (bits & MaskChannel(channel_bits)) << (position % 32);
    words |= uint4(index == 0 ? shifted : 0u, index == 1 ? shifted : 0u, index == 2 ? shifted : 0u,
                   index == 3 ? shifted : 0u);
}

uint4 PackTexel(float4 value, uint32_t format)
{
    uint32_t encoding = FindEncoding(format);
    uint channel_bits = MeasureChannel(encoding) * 8;
    uint4 words = uint4(0);
    [ForceUnroll]
    for (int channel = 0; channel < 4; ++channel)
    {
        if (channel >= int(CountChannels(format)))
            break;
        uint bits = EncodeChannel(value[channel], FindChannelEncoding(encoding, channel));
        InsertChannelBits(words, channel, channel_bits, bits);
    }
    return words;
}

void UnpackTexelsAs<E : IChannelEncoding, let N : int>(uint4 words[N], uint32_t format, out float4 texels[N])
{
    uint channel_bits = MeasureChannel(FindEncoding(format)) * 8;
    [ForceUnroll]
    for (int tap = 0; tap < N; ++tap)
        texels[tap] = float4(0.0f, 0.0f, 0.0f, 1.0f);

    [ForceUnroll]
    for (int channel = 0; channel < 4; ++channel)
    {
        if (channel >= int(CountChannels(format)))
            break;
        [ForceUnroll]
        for (int tap = 0; tap < N; ++tap)
            texels[tap][channel] = E.Decode(ExtractChannelBits(words[tap], channel, channel_bits), channel);
    }
}

extension<E : IChannelEncoding> E : ITexelEncoding
{
    static void Unpack<let N : int>(uint4 words[N], uint32_t format, out float4 texels[N])
    {
        UnpackTexelsAs<E, N>(words, format, texels);
    }
};

struct AnyTexels : ITexelEncoding
{
    static void Unpack<let N : int>(uint4 words[N], uint32_t format, out float4 texels[N])
    {
        switch (FindEncoding(format))
        {
        case unorm8_texels:
            UnpackTexelsAs<Unorm8Texels, N>(words, format, texels);
            break;
        case snorm8_texels:
            UnpackTexelsAs<Snorm8Texels, N>(words, format, texels);
            break;
        case unorm16_texels:
            UnpackTexelsAs<Unorm16Texels, N>(words, format, texels);
            break;
        case snorm16_texels:
            UnpackTexelsAs<Snorm16Texels, N>(words, format, texels);
            break;
        case uint32_texels:
            UnpackTexelsAs<Uint32Texels, N>(words, format, texels);
            break;
        case sint32_texels:
            UnpackTexelsAs<Sint32Texels, N>(words, format, texels);
            break;
        case float16_texels:
            UnpackTexelsAs<Float16Texels, N>(words, format, texels);
            break;
        case srgb8_texels:
            UnpackTexelsAs<Srgb8Texels, N>(words, format, texels);
            break;
        default:
            UnpackTexelsAs<Float32Texels, N>(words, format, texels);
            break;
        }
    }
};

uint4 ReadTexelBits(uint64_t address, uint32_t size)
{
    static const uint word_bytes = 4;
    if (size <= word_bytes)
    {
        uint offset = uint(address % word_bytes);
        uint word = *Ptr<uint>(address - offset);
        return uint4((word >> (offset * 8)) & MaskChannel(size * 8), 0, 0, 0);
    }
    if (size == 2 * word_bytes)
        return uint4(*Ptr<uint2>(address), 0, 0);
    return *Ptr<uint4>(address);
}

void WriteTexelBits(uint64_t address, uint32_t size, uint4 words)
{
    switch (size)
    {
    case 1:
        *Ptr<uint8_t>(address) = uint8_t(words.x);
        break;
    case 2:
        *Ptr<uint16_t>(address) = uint16_t(words.x);
        break;
    case 4:
        *Ptr<uint>(address) = words.x;
        break;
    case 8:
        *Ptr<uint2>(address) = words.xy;
        break;
    default:
        *Ptr<uint4>(address) = words;
        break;
    }
}

}  // namespace chrono_compute
