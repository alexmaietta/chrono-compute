// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/texture/Texels.slang"
#include "chrono_compute/runtime/texture/kernels/BlockTables.slang"
#include "chrono_compute/runtime/texture/kernels/TextureKernels.h"

static const int block_side = 4;
static const int texels_per_block = block_side * block_side;

struct BlockBits {
    uint4 words;
    int position;

    [mutating]
    uint Read(int count)
    {
        static const int word_bits = 32;
        int word = position / word_bits;
        int offset = position % word_bits;
        uint bits = words[word] >> offset;
        if (offset + count > word_bits)
            bits |= words[word + 1] << (word_bits - offset);
        position += count;
        return bits & ((1u << count) - 1);
    }
};

uint RescaleCode(uint value, uint largest, uint target)
{
    return (2 * value * target + largest) / (2 * largest);
}

uint3 UnpackColor(uint color)
{
    return uint3(color >> 11, (color >> 5) & 0x3f, color & 0x1f);
}

uint4 BlendColors(uint3 first, uint3 second, uint first_weight, uint second_weight)
{
    static const uint3 largest = uint3(31, 63, 31);
    uint3 sum = first * first_weight + second * second_weight;
    uint weight = first_weight + second_weight;
    uint4 color = uint4(0, 0, 0, 255);
    [ForceUnroll]
    for (int channel = 0; channel < 3; ++channel)
        color[channel] = RescaleCode(sum[channel], largest[channel] * weight, 255);
    return color;
}

void DecodeColors(uint2 words, bool allows_transparency, out uint4 texels[texels_per_block])
{
    uint3 first = UnpackColor(words.x & 0xffff);
    uint3 second = UnpackColor(words.x >> 16);
    bool has_four_colors = !allows_transparency || (words.x & 0xffff) > (words.x >> 16);

    uint4 palette[4];
    palette[0] = BlendColors(first, second, 1, 0);
    palette[1] = BlendColors(first, second, 0, 1);
    palette[2] = has_four_colors ? BlendColors(first, second, 2, 1) : BlendColors(first, second, 1, 1);
    palette[3] = has_four_colors ? BlendColors(first, second, 1, 2) : uint4(0);

    for (int texel = 0; texel < texels_per_block; ++texel)
        texels[texel] = palette[(words.y >> (2 * texel)) & 0x3];
}

struct ScalarRange {
    int smallest;
    int largest;
    uint target;
};

int RescaleScalar(int value, int divisor, ScalarRange range)
{
    int magnitude = int(RescaleCode(uint(abs(value)), uint(range.largest * divisor), range.target));
    return value < 0 ? -magnitude : magnitude;
}

void DecodeScalars(uint2 words, ScalarRange range, int channel, inout uint4 texels[texels_per_block])
{
    bool is_signed = range.smallest < 0;
    int first = int(words.x & 0xff);
    int second = int((words.x >> 8) & 0xff);
    if (is_signed)
    {
        first = max(ExtendSign(uint(first), 8), range.smallest);
        second = max(ExtendSign(uint(second), 8), range.smallest);
    }

    int palette[8];
    int step_count = first > second ? 7 : 5;
    palette[0] = RescaleScalar(first, 1, range);
    palette[1] = RescaleScalar(second, 1, range);
    palette[6] = RescaleScalar(range.smallest, 1, range);
    palette[7] = RescaleScalar(range.largest, 1, range);
    for (int step = 1; step < step_count; ++step)
        palette[step + 1] = RescaleScalar((step_count - step) * first + step * second, step_count, range);

    BlockBits bits = { uint4(words, 0, 0), 16 };
    for (int texel = 0; texel < texels_per_block; ++texel)
        texels[texel][channel] = uint(palette[bits.Read(3)]);
}

int FindSubset(BlockPartition partition, int texel)
{
    return int((partition.subsets >> (2 * texel)) & 0x3);
}

int ReadTexelIndex(inout BlockBits bits, BlockPartition partition, int texel, int index_bits)
{
    bool is_anchor = ((partition.anchors >> texel) & 1) != 0;
    return int(bits.Read(is_anchor ? index_bits - 1 : index_bits));
}

BlockPartition FindPartition(int subset_count, int partition)
{
    static const BlockPartition whole_block = { 0, 1 };
    if (subset_count == 2)
        return two_subset_partitions[partition];
    if (subset_count == 3)
        return three_subset_partitions[partition];
    return whole_block;
}

int FindBlendWeight(int index, int index_bits)
{
    int largest = (1 << index_bits) - 1;
    return (64 * index + largest / 2) / largest;
}

int BlendEndpoints(int first, int second, int weight)
{
    return (first * (64 - weight) + second * weight + 32) >> 6;
}

struct ColorBlockMode {
    int subset_count;
    int partition_bits;
    int rotation_bits;
    int selection_bits;
    int color_bits;
    int alpha_bits;
    int endpoint_parity_bits;
    int subset_parity_bits;
    int index_bits;
    int second_index_bits;
};

static const int color_mode_count = 8;
static const ColorBlockMode color_modes[color_mode_count] = {
    { 3, 4, 0, 0, 4, 0, 1, 0, 3, 0 },
    { 2, 6, 0, 0, 6, 0, 0, 1, 3, 0 },
    { 3, 6, 0, 0, 5, 0, 0, 0, 2, 0 },
    { 2, 6, 0, 0, 7, 0, 1, 0, 2, 0 },
    { 1, 0, 2, 1, 5, 6, 0, 0, 2, 3 },
    { 1, 0, 2, 0, 7, 8, 0, 0, 2, 2 },
    { 1, 0, 0, 0, 7, 7, 1, 0, 4, 0 },
    { 2, 6, 0, 0, 5, 5, 1, 0, 2, 0 },
};

int WidenToByte(uint value, int width)
{
    uint shifted = value << (8 - width);
    return int(shifted | (shifted >> width));
}

void ReadColorEndpoints(inout BlockBits bits, ColorBlockMode mode, out int4 endpoints[6])
{
    int endpoint_count = 2 * mode.subset_count;
    uint4 values[6];
    for (int endpoint = 0; endpoint < 6; ++endpoint)
        values[endpoint] = uint4(0);
    for (int channel = 0; channel < 4; ++channel)
        for (int endpoint = 0; endpoint < endpoint_count; ++endpoint)
            values[endpoint][channel] = bits.Read(channel == 3 ? mode.alpha_bits : mode.color_bits);

    int parity_bits = mode.endpoint_parity_bits + mode.subset_parity_bits;
    uint parity = 0;
    for (int endpoint = 0; endpoint < endpoint_count; ++endpoint)
    {
        bool reads_parity = mode.endpoint_parity_bits > 0 || (mode.subset_parity_bits > 0 && endpoint % 2 == 0);
        if (reads_parity)
            parity = bits.Read(1);
        uint4 value = (values[endpoint] << parity_bits) | parity;
        for (int channel = 0; channel < 3; ++channel)
            endpoints[endpoint][channel] = WidenToByte(value[channel], mode.color_bits + parity_bits);
        endpoints[endpoint].w = mode.alpha_bits > 0 ? WidenToByte(value.w, mode.alpha_bits + parity_bits) : 255;
    }
}

uint4 RotateChannels(int4 color, uint rotation)
{
    switch (rotation)
    {
    case 1:
        return uint4(color.wyzx);
    case 2:
        return uint4(color.xwzy);
    case 3:
        return uint4(color.xywz);
    default:
        return uint4(color);
    }
}

void DecodeBc7(uint4 words, out uint4 texels[texels_per_block])
{
    for (int texel = 0; texel < texels_per_block; ++texel)
        texels[texel] = uint4(0);
    if ((words.x & 0xff) == 0)
        return;

    int mode_index = int(firstbitlow(words.x));
    ColorBlockMode mode = color_modes[mode_index];
    BlockBits bits = { words, mode_index + 1 };
    BlockPartition partition = FindPartition(mode.subset_count, int(bits.Read(mode.partition_bits)));
    uint rotation = bits.Read(mode.rotation_bits);
    bool swaps_indices = bits.Read(mode.selection_bits) != 0;

    int4 endpoints[6];
    ReadColorEndpoints(bits, mode, endpoints);

    int2 weights[texels_per_block];
    for (int texel = 0; texel < texels_per_block; ++texel)
        weights[texel] = FindBlendWeight(ReadTexelIndex(bits, partition, texel, mode.index_bits), mode.index_bits);
    for (int texel = 0; texel < texels_per_block && mode.second_index_bits > 0; ++texel)
        weights[texel].y =
            FindBlendWeight(ReadTexelIndex(bits, partition, texel, mode.second_index_bits), mode.second_index_bits);

    for (int texel = 0; texel < texels_per_block; ++texel)
    {
        int subset = FindSubset(partition, texel);
        int2 weight = swaps_indices ? weights[texel].yx : weights[texel];
        int4 first = endpoints[2 * subset];
        int4 second = endpoints[2 * subset + 1];
        int4 color;
        for (int channel = 0; channel < 4; ++channel)
            color[channel] = BlendEndpoints(first[channel], second[channel], channel == 3 ? weight.y : weight.x);
        texels[texel] = RotateChannels(color, rotation);
    }
}

int FindFloatMode(uint selector)
{
    for (int mode = 0; mode < float_mode_count; ++mode)
        if (float_modes[mode].selector == selector)
            return mode;
    return float_mode_count;
}

void ReadFloatEndpoints(inout BlockBits bits, FloatBlockMode mode, out int3 endpoints[4])
{
    for (int endpoint = 0; endpoint < 4; ++endpoint)
        endpoints[endpoint] = int3(0);

    for (int index = 0; index < float_field_capacity && mode.fields[index] != 0; ++index)
    {
        uint field = mode.fields[index];
        int channel = int(field & 0x3);
        int endpoint = int((field >> 2) & 0x3);
        int first_bit = int((field >> 4) & 0xf);
        int bit_count = int((field >> 8) & 0xf);
        bool is_reversed = (field >> 12) != 0;

        uint value = bits.Read(bit_count);
        if (is_reversed)
            value = reversebits(value) >> (32 - bit_count);
        endpoints[endpoint][channel] |= int(value << first_bit);
    }
}

int WidenFloatEndpoint(int value, int width, bool is_signed)
{
    int magnitude_bits = is_signed ? width - 1 : width;
    int full_bits = is_signed ? 15 : 16;
    if (magnitude_bits >= 15)
        return value;

    int magnitude = abs(value);
    int largest = (1 << magnitude_bits) - 1;
    int widened = ((magnitude << full_bits) + (1 << (full_bits - 1))) >> magnitude_bits;
    if (magnitude == 0)
        widened = 0;
    else if (magnitude >= largest)
        widened = (1 << full_bits) - 1;
    return value < 0 ? -widened : widened;
}

void ResolveFloatEndpoints(FloatBlockMode mode, bool is_signed, inout int3 endpoints[4])
{
    int endpoint_count = 2 * mode.subset_count;
    for (int channel = 0; channel < 3; ++channel)
    {
        if (is_signed)
            endpoints[0][channel] = ExtendSign(uint(endpoints[0][channel]), uint(mode.base_bits));
        for (int endpoint = 1; endpoint < endpoint_count; ++endpoint)
        {
            int value = endpoints[endpoint][channel];
            if (mode.stores_offsets || is_signed)
                value = ExtendSign(uint(value), uint(mode.offset_bits[channel]));
            if (mode.stores_offsets)
            {
                value = (value + endpoints[0][channel]) & ((1 << mode.base_bits) - 1);
                if (is_signed)
                    value = ExtendSign(uint(value), uint(mode.base_bits));
            }
            endpoints[endpoint][channel] = value;
        }
        for (int endpoint = 0; endpoint < endpoint_count; ++endpoint)
            endpoints[endpoint][channel] = WidenFloatEndpoint(endpoints[endpoint][channel], mode.base_bits, is_signed);
    }
}

uint EncodeHalf(int value, bool is_signed)
{
    static const uint sign_bit = 0x8000;
    if (!is_signed)
        return uint(value * 31) >> 6;
    uint magnitude = uint(abs(value) * 31) >> 5;
    return value < 0 ? magnitude | sign_bit : magnitude;
}

void DecodeBc6h(uint4 words, bool is_signed, out uint4 texels[texels_per_block])
{
    static const uint opaque_half = 0x3c00;
    for (int texel = 0; texel < texels_per_block; ++texel)
        texels[texel] = uint4(0, 0, 0, opaque_half);

    int selector_bits = (words.x & 0x3) < 2 ? 2 : 5;
    int mode_index = FindFloatMode(words.x & ((1u << selector_bits) - 1));
    if (mode_index == float_mode_count)
        return;

    FloatBlockMode mode = float_modes[mode_index];
    BlockBits bits = { words, selector_bits };
    int3 endpoints[4];
    ReadFloatEndpoints(bits, mode, endpoints);
    ResolveFloatEndpoints(mode, is_signed, endpoints);

    int partition_bits = mode.subset_count > 1 ? 5 : 0;
    int index_bits = mode.subset_count > 1 ? 3 : 4;
    BlockPartition partition = FindPartition(mode.subset_count, int(bits.Read(partition_bits)));
    for (int texel = 0; texel < texels_per_block; ++texel)
    {
        int weight = FindBlendWeight(ReadTexelIndex(bits, partition, texel, index_bits), index_bits);
        int subset = FindSubset(partition, texel);
        for (int channel = 0; channel < 3; ++channel)
        {
            int blended = BlendEndpoints(endpoints[2 * subset][channel], endpoints[2 * subset + 1][channel], weight);
            texels[texel][channel] = EncodeHalf(blended, is_signed);
        }
    }
}

static const ScalarRange byte_range = { 0, 255, 255 };
static const ScalarRange unorm_range = { 0, 255, 65535 };
static const ScalarRange snorm_range = { -127, 127, 32767 };

void DecodeBlock(uint32_t encoding, uint4 words, out uint4 texels[texels_per_block])
{
    switch (encoding)
    {
    case bc1_blocks:
        DecodeColors(words.xy, true, texels);
        break;
    case bc2_blocks:
        DecodeColors(words.zw, false, texels);
        for (int texel = 0; texel < texels_per_block; ++texel)
            texels[texel].w = ((words[texel / 8] >> (4 * (texel % 8))) & 0xf) * 17;
        break;
    case bc3_blocks:
        DecodeColors(words.zw, false, texels);
        DecodeScalars(words.xy, byte_range, 3, texels);
        break;
    case bc4_unorm_blocks:
    case bc5_unorm_blocks:
        DecodeScalars(words.xy, unorm_range, 0, texels);
        DecodeScalars(words.zw, unorm_range, 1, texels);
        break;
    case bc4_snorm_blocks:
    case bc5_snorm_blocks:
        DecodeScalars(words.xy, snorm_range, 0, texels);
        DecodeScalars(words.zw, snorm_range, 1, texels);
        break;
    case bc6h_ufloat_blocks:
        DecodeBc6h(words, false, texels);
        break;
    case bc6h_float_blocks:
        DecodeBc6h(words, true, texels);
        break;
    default:
        DecodeBc7(words, texels);
        break;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void DecodeBlocks(uniform BlockRegion region, uint3 thread: SV_DispatchThreadID)
{
    int3 count = int3(region.count[0], region.count[1], region.count[2]);
    if (any(int3(thread) >= count))
        return;

    int3 block = int3(thread) + int3(region.offset[0], region.offset[1], region.offset[2]);
    int2 blocks_per_layer = (int2(region.width, region.height) + block_side - 1) / block_side;
    uint row = uint(block.z * blocks_per_layer.y + block.y);
    uint64_t index = uint64_t(row) * uint64_t(blocks_per_layer.x) + uint64_t(block.x);
    uint4 words = ReadTexelBits(region.blocks + index * uint64_t(region.block_size), region.block_size);

    uint4 texels[texels_per_block];
    DecodeBlock(region.encoding, words, texels);

    uint texel_size = MeasureTexel(region.format);
    uint channel_bits = MeasureChannel(FindEncoding(region.format)) * 8;
    for (int texel = 0; texel < texels_per_block; ++texel)
    {
        int2 position = block.xy * block_side + int2(texel % block_side, texel / block_side);
        if (position.x >= region.width || position.y >= region.height)
            continue;

        uint4 packed = uint4(0);
        [ForceUnroll]
        for (int channel = 0; channel < 4; ++channel)
            if (channel < int(CountChannels(region.format)))
                InsertChannelBits(packed, channel, channel_bits, texels[texel][channel]);

        uint texel_row = uint(block.z * region.height + position.y);
        uint64_t texel_index = uint64_t(texel_row) * uint64_t(region.width) + uint64_t(position.x);
        WriteTexelBits(region.texels + texel_index * uint64_t(texel_size), texel_size, packed);
    }
}
