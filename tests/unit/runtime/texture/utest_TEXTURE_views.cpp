// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "TextureTest.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/texture/Texture.h"
#include "support/DeviceTest.h"
#include "utest_TEXTURE_views_kernels.h"

using namespace chrono_compute;

using TEXTURE_views = TextureModeTest;
using TEXTURE_software_views = DeviceTest;
using TEXTURE_views_across_modes = HardwareTextureTest;

namespace {

constexpr int32_t write_columns = 7;

TextureSampling DescribeClosestMode(TextureMode mode)
{
    TextureSampling sampling;
    sampling.filter_mode = TextureFilterMode::Closest;
    sampling.mip_filter_mode = TextureFilterMode::Closest;
    sampling.mode = mode;
    return sampling;
}

std::vector<float> LoadEveryTexel(const Texture2D& texture, const Stream& stream)
{
    const int32_t count = static_cast<int32_t>(texture.GetWidth() * texture.GetHeight());
    const Array<float, 2> texels = Zeros<float, 2>({count, texel_channels}, stream);
    Launch(
        texture_view_test::LoadEveryTexel,
        {static_cast<uint32_t>(count), 1, 1},
        {texture, 0, texels},
        stream
    );
    return texels.List(stream);
}

template <typename T>
void ExpectEveryCodeDecodedToTheNearestFloat(int32_t side, const Stream& stream)
{
    const double largest = std::numeric_limits<T>::max();
    std::vector<T> codes;
    std::vector<float> expected;
    for (int64_t code = std::numeric_limits<T>::min(); code <= std::numeric_limits<T>::max();
         ++code)
    {
        codes.push_back(static_cast<T>(code));
        expected.push_back(static_cast<float>(std::max(static_cast<double>(code) / largest, -1.0)));
    }

    const Texture2D texture(
        UploadRows(codes, side, stream), stream, {}, DescribeClosestMode(TextureMode::Software)
    );
    const std::vector<float> texels = LoadEveryTexel(texture, stream);

    std::vector<float> decoded;
    for (size_t index = 0; index < texels.size(); index += texel_channels)
        decoded.push_back(texels[index]);
    EXPECT_EQ(decoded, expected) << dtype_for<T>.GetName();
}

int64_t OrderFloatBits(float value)
{
    int32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits < 0 ? int64_t{std::numeric_limits<int32_t>::min()} - bits : bits;
}

int64_t CountUlpsBetween(float first, float second)
{
    return std::llabs(OrderFloatBits(first) - OrderFloatBits(second));
}

void ExpectTexelsWithinUlps(
    const std::vector<float>& hardware,
    const std::vector<float>& software,
    int64_t allowed_ulps,
    const std::string& kind
)
{
    ASSERT_EQ(hardware.size(), software.size()) << kind;
    for (size_t index = 0; index < hardware.size(); ++index)
        EXPECT_LE(CountUlpsBetween(hardware[index], software[index]), allowed_ulps)
            << kind << " value " << index << ", hardware " << hardware[index] << ", software "
            << software[index];
}

constexpr int32_t srgb_side = 16;
constexpr int32_t srgb_code_count = srgb_side * srgb_side;

double ConvertSrgbToLinear(int32_t code)
{
    const double encoded = code / 255.0;
    if (encoded <= 0.04045)
        return encoded / 12.92;
    return std::pow((encoded + 0.055) / 1.055, 2.4);
}

std::vector<uint8_t> CopyOutBytes(
    const Texture& texture,
    const AnyArray& like,
    const Stream& stream
)
{
    const AnyArray copied = Zeros(like.GetShape(), like.GetDtype(), stream);
    texture.CopyTo(copied, stream);
    return ReadBytes(copied, stream);
}

}  // namespace

TEST_P(TEXTURE_views, stores_every_decoded_srgb_value_as_its_code)
{
    const Stream stream = GetStream();
    std::vector<float> writes;
    std::vector<uint8_t> expected;
    for (int32_t code = 0; code < srgb_code_count; ++code)
    {
        const float linear = static_cast<float>(ConvertSrgbToLinear(code));
        const float alpha = code / 255.0f;
        writes.insert(
            writes.end(),
            {static_cast<float>(code % srgb_side),
             static_cast<float>(code / srgb_side),
             0,
             linear,
             linear,
             linear,
             alpha}
        );
        expected.insert(expected.end(), texel_channels, static_cast<uint8_t>(code));
    }
    const TextureAllocation writable_srgb = {1, true, TextureFormat::Rgba8UnormSrgb};
    const Texture2D texture(
        stream,
        {srgb_side, srgb_side, 1, texel_channels, ScalarType::UInt8, writable_srgb},
        DescribeMode()
    );

    Launch(
        texture_view_test::StoreImage,
        {srgb_code_count, 1, 1},
        {texture, UploadRows(writes, write_columns, stream), 0},
        stream
    );

    const Array<uint8_t, 3> stored =
        Zeros<uint8_t, 3>({srgb_side, srgb_side, texel_channels}, stream);
    texture.CopyTo(stored, stream);
    EXPECT_EQ(stored.List(stream), expected);
}

TEST_P(TEXTURE_views, stores_each_encoding_into_every_level)
{
    const Stream stream = GetStream();
    const TextureAllocation two_writable_levels = {2, true};
    const Texture2D bytes(
        stream, {2, 2, 1, 4, ScalarType::UInt8, two_writable_levels}, DescribeMode()
    );
    const std::vector<float> level_zero_write = {1, 0, 0, 1, 0.2f, 0, 1};
    const std::vector<float> level_one_write = {0, 0, 0, 0.6f, 0, 1, 0};

    Launch(
        texture_view_test::StoreImage,
        {1, 1, 1},
        {bytes, UploadRows(level_zero_write, write_columns, stream), 0},
        stream
    );
    Launch(
        texture_view_test::StoreImage,
        {1, 1, 1},
        {bytes, UploadRows(level_one_write, write_columns, stream), 1},
        stream
    );

    const Array<uint8_t, 3> level_zero = Zeros<uint8_t, 3>({2, 2, 4}, stream);
    const Array<uint8_t, 3> level_one = Zeros<uint8_t, 3>({1, 1, 4}, stream);
    bytes.CopyTo(level_zero, stream, 0);
    bytes.CopyTo(level_one, stream, 1);
    EXPECT_EQ(
        level_zero.List(stream),
        (std::vector<uint8_t>{0, 0, 0, 0, 255, 51, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0})
    );
    EXPECT_EQ(level_one.List(stream), (std::vector<uint8_t>{153, 0, 255, 0}));

    const float linear_of_srgb_128 = 0.2158605f;
    const TextureAllocation writable_srgb = {2, true, TextureFormat::Rgba8UnormSrgb};
    const Texture2D srgb(stream, {2, 1, 1, 4, ScalarType::UInt8, writable_srgb}, DescribeMode());
    const std::vector<float> srgb_write = {1, 0, 0, 1, linear_of_srgb_128, 0, 0.6f};
    Launch(
        texture_view_test::StoreImage,
        {1, 1, 1},
        {srgb, UploadRows(srgb_write, write_columns, stream), 0},
        stream
    );
    const Array<uint8_t, 3> srgb_texels = Zeros<uint8_t, 3>({1, 2, 4}, stream);
    srgb.CopyTo(srgb_texels, stream);
    EXPECT_EQ(srgb_texels.List(stream), (std::vector<uint8_t>{0, 0, 0, 0, 255, 128, 0, 153}));

    const TextureAllocation writable = {1, true};
    const Texture1D unsigned_ints(
        stream, {2, 1, 1, 1, ScalarType::UInt32, writable}, DescribeMode()
    );
    const Texture1D signed_ints(stream, {2, 1, 1, 1, ScalarType::Int32, writable}, DescribeMode());
    const Texture1D floats(stream, {2, 1, 1, 1, ScalarType::Float32, writable}, DescribeMode());
    const auto store_second_texel = [&](const Texture1D& texture, float value) {
        const std::vector<float> write = {1, 0, 0, value, 0, 0, 0};
        Launch(
            texture_view_test::StoreLine,
            {1, 1, 1},
            {texture, UploadRows(write, write_columns, stream), 0},
            stream
        );
    };
    store_second_texel(unsigned_ints, 4000000.0f);
    store_second_texel(signed_ints, -5.0f);
    store_second_texel(floats, 2.5f);

    const Array<uint32_t, 1> unsigned_texels = Zeros<uint32_t, 1>({2}, stream);
    const Array<int32_t, 1> signed_texels = Zeros<int32_t, 1>({2}, stream);
    const Array<float, 1> float_texels = Zeros<float, 1>({2}, stream);
    unsigned_ints.CopyTo(unsigned_texels, stream);
    signed_ints.CopyTo(signed_texels, stream);
    floats.CopyTo(float_texels, stream);
    EXPECT_EQ(unsigned_texels.List(stream), (std::vector<uint32_t>{0, 4000000}));
    EXPECT_EQ(signed_texels.List(stream), (std::vector<int32_t>{0, -5}));
    EXPECT_EQ(float_texels.List(stream), (std::vector<float>{0, 2.5f}));
}

TEST_P(TEXTURE_views, stores_volume_texels)
{
    const Stream stream = GetStream();
    const TextureAllocation writable = {1, true};
    const Texture3D volume(stream, {2, 2, 2, 1, ScalarType::Float32, writable}, DescribeMode());
    const std::vector<float> volume_write = {1, 0, 1, 7, 0, 0, 0};

    Launch(
        texture_view_test::StoreVolume,
        {1, 1, 1},
        {volume, UploadRows(volume_write, write_columns, stream), 0},
        stream
    );

    const Array<float, 3> volume_texels = Zeros<float, 3>({2, 2, 2}, stream);
    volume.CopyTo(volume_texels, stream);
    std::vector<float> expected_volume(8, 0.0f);
    expected_volume[4 + 1] = 7;
    EXPECT_EQ(volume_texels.List(stream), expected_volume);
}

TEST_P(TEXTURE_views, stores_cube_faces)
{
    const Stream stream = GetStream();
    const TextureAllocation writable = {1, true};
    const TextureCube cube(stream, {2, 2, 1, 1, ScalarType::Float32, writable}, DescribeMode());
    const std::vector<float> face_write = {0, 1, 4, 3, 0, 0, 0};

    Launch(
        texture_view_test::StoreCubeFace,
        {1, 1, 1},
        {cube, UploadRows(face_write, write_columns, stream), 0},
        stream
    );

    const Array<float, 3> face_texels = Zeros<float, 3>({6, 2, 2}, stream);
    cube.CopyTo(face_texels, stream);
    std::vector<float> expected_faces(24, 0.0f);
    expected_faces[4 * 4 + 2] = 3;
    EXPECT_EQ(face_texels.List(stream), expected_faces);
}

TEST_P(TEXTURE_views, decodes_compressed_blocks)
{
    constexpr int32_t side = 4;
    const Stream stream = GetStream();
    const std::vector<uint8_t> red_and_blue_rows = {0x00, 0xf8, 0x1f, 0x00, 0x00, 0x55, 0x00, 0x00};
    const std::vector<uint8_t> one_dark_texel = {0xff, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00};
    const std::array<int32_t, 3> one_block = {1, 1, 8};
    const Texture2D colors(
        UploadVolume(red_and_blue_rows, one_block, stream),
        stream,
        {1, false, TextureFormat::Bc1RgbaUnorm},
        DescribeClosestMode(GetParam())
    );
    const Texture2D reds(
        UploadVolume(one_dark_texel, one_block, stream),
        stream,
        {1, false, TextureFormat::Bc4RUnorm},
        DescribeClosestMode(GetParam())
    );

    std::vector<float> expected_colors;
    std::vector<float> expected_reds;
    for (int32_t texel = 0; texel < side * side; ++texel)
    {
        const bool is_blue = texel / side == 1;
        const std::vector<float> color = {is_blue ? 0.0f : 1.0f, 0, is_blue ? 1.0f : 0.0f, 1};
        expected_colors.insert(expected_colors.end(), color.begin(), color.end());
        const bool is_dark = texel == side + 1;
        const std::vector<float> red = {is_dark ? 0.0f : 1.0f, 0, 0, 1};
        expected_reds.insert(expected_reds.end(), red.begin(), red.end());
    }
    EXPECT_EQ(LoadEveryTexel(colors, stream), expected_colors);
    EXPECT_EQ(LoadEveryTexel(reds, stream), expected_reds);
}

TEST_F(TEXTURE_views_across_modes, decodes_every_compressed_format_in_software)
{
    constexpr int32_t blocks_per_side = 16;
    constexpr float exact = 0.0f;
    constexpr float same_code = 1.0e-6f;
    constexpr float loose_colors = 0.03f;
    constexpr float loose_scalars = 0.06f;
    struct Expectation {
        TextureFormat format;
        float tolerance;
    };
    const Expectation expectations[] = {
        {TextureFormat::Bc1RgbaUnorm, loose_colors},
        {TextureFormat::Bc2RgbaUnorm, loose_colors},
        {TextureFormat::Bc3RgbaUnorm, loose_colors},
        {TextureFormat::Bc4RUnorm, loose_scalars},
        {TextureFormat::Bc4RSnorm, loose_scalars},
        {TextureFormat::Bc5RgUnorm, loose_scalars},
        {TextureFormat::Bc5RgSnorm, loose_scalars},
        {TextureFormat::Bc6hRgbUfloat, exact},
        {TextureFormat::Bc6hRgbFloat, exact},
        {TextureFormat::Bc7RgbaUnorm, same_code}
    };

    const Stream stream = GetStream();
    std::mt19937 random(3);
    for (const auto& [format, tolerance] : expectations)
    {
        const auto block_size = static_cast<int32_t>(DescribeTexelBlock(format).size);
        std::vector<uint8_t> bytes(blocks_per_side * blocks_per_side * block_size);
        for (uint8_t& byte : bytes)
            byte = static_cast<uint8_t>(random());
        const Array<uint8_t, 3> blocks =
            UploadVolume(bytes, {blocks_per_side, blocks_per_side, block_size}, stream);
        const TextureAllocation compressed = {1, false, format};
        const Texture2D hardware(
            blocks, stream, compressed, DescribeClosestMode(TextureMode::Hardware)
        );
        const Texture2D software(
            blocks, stream, compressed, DescribeClosestMode(TextureMode::Software)
        );

        EXPECT_THAT(
            LoadEveryTexel(software, stream),
            testing::Pointwise(testing::FloatNear(tolerance), LoadEveryTexel(hardware, stream))
        ) << static_cast<int>(format);
    }
}

TEST_F(TEXTURE_software_views, interpolates_compressed_scalars_exactly_in_software)
{
    const Stream stream = GetStream();
    const std::vector<uint8_t> every_index = {255, 0, 0x88, 0xc6, 0xfa, 0x88, 0xc6, 0xfa};
    const Texture2D texture(
        UploadVolume(every_index, {1, 1, 8}, stream),
        stream,
        {1, false, TextureFormat::Bc4RUnorm},
        DescribeClosestMode(TextureMode::Software)
    );

    const std::vector<float> texels = LoadEveryTexel(texture, stream);

    const float sevenths[] = {7, 0, 6, 5, 4, 3, 2, 1};
    for (size_t texel = 0; texel < std::size(sevenths); ++texel)
        EXPECT_NEAR(texels[texel_channels * texel], sevenths[texel] / 7.0f, 1.0f / 65535.0f);
}

TEST_F(TEXTURE_software_views, decodes_only_the_blocks_a_copy_touches)
{
    const Stream stream = GetStream();
    const std::vector<uint8_t> white = {0xff, 0xff, 0, 0, 0, 0, 0, 0};
    const Texture2D texture(
        stream,
        {8, 8, 1, 1, ScalarType::Float32, {1, false, TextureFormat::Bc4RUnorm}},
        DescribeClosestMode(TextureMode::Software)
    );

    texture.CopyFrom(UploadVolume(white, {1, 1, 8}, stream), stream, 0, {4, 0, 0});

    const std::vector<float> texels = LoadEveryTexel(texture, stream);
    EXPECT_EQ(texels[texel_channels * 3], 0.0f);
    EXPECT_EQ(texels[texel_channels * 4], 1.0f);
    EXPECT_EQ(texels[texel_channels * (8 * 4 + 4)], 0.0f);
}

TEST_P(TEXTURE_views, starts_zeroed_and_skips_stores_without_surface_access)
{
    const Stream stream = GetStream();
    const Texture2D texture(stream, {2, 1, 1, 1, ScalarType::Float32}, DescribeMode());
    const std::vector<float> write = {0, 0, 0, 9, 0, 0, 0};

    Launch(
        texture_view_test::StoreImage,
        {1, 1, 1},
        {texture, UploadRows(write, write_columns, stream), 0},
        stream
    );

    const Array<float, 2> texels = Zeros<float, 2>({1, 2}, stream);
    texture.CopyTo(texels, stream);
    EXPECT_EQ(Texture2DView(texture).surfaces, no_surfaces);
    EXPECT_EQ(texels.List(stream), (std::vector<float>{0, 0}));
}

TEST_F(TEXTURE_views_across_modes, loads_and_stores_every_texel_kind_alike)
{
    const Stream stream = GetStream();
    const ScalarType dtypes[] = {
        ScalarType::UInt8,
        ScalarType::Int8,
        ScalarType::UInt16,
        ScalarType::Int16,
        ScalarType::UInt32,
        ScalarType::Int32,
        ScalarType::Float16,
        ScalarType::Float32
    };
    const std::vector<float> writes = {
        0, 0, 0, -0.75f, 0.3f, 1.5f, 300.25f, 1, 1, 0, 0.5f, -2.0f, 65.0f, 0.0001f
    };
    const TextureAllocation writable = {1, true};

    for (const ScalarType dtype : dtypes)
        for (const int32_t num_channels : {1, 2, 4})
        {
            const std::vector<int32_t> shape = num_channels > 1
                                                   ? std::vector<int32_t>{2, 2, num_channels}
                                                   : std::vector<int32_t>{2, 2};
            const size_t size = 4 * num_channels * DataType{dtype}.GetSize();
            const AnyArray data = UploadBytes(size, dtype, shape, stream);
            const Texture2D hardware(
                data, stream, writable, DescribeClosestMode(TextureMode::Hardware)
            );
            const Texture2D software(
                data, stream, writable, DescribeClosestMode(TextureMode::Software)
            );

            const std::string kind =
                DataType{dtype}.GetName() + " with " + std::to_string(num_channels) + " channels";
            const bool is_normalized =
                DataType{dtype}.GetSize() <= sizeof(uint16_t) && dtype != ScalarType::Float16;
            const int64_t sampler_rounding_ulps = is_normalized ? 1 : 0;

            ExpectTexelsWithinUlps(
                LoadEveryTexel(hardware, stream),
                LoadEveryTexel(software, stream),
                sampler_rounding_ulps,
                kind
            );

            const Array<float, 2> stored = UploadRows(writes, write_columns, stream);
            Launch(texture_view_test::StoreImage, {2, 1, 1}, {hardware, stored, 0}, stream);
            Launch(texture_view_test::StoreImage, {2, 1, 1}, {software, stored, 0}, stream);
            EXPECT_EQ(CopyOutBytes(hardware, data, stream), CopyOutBytes(software, data, stream))
                << kind;
        }
}

TEST_F(TEXTURE_software_views, decodes_every_normalized_code_to_the_nearest_float)
{
    const Stream stream = GetStream();
    constexpr int32_t byte_side = 16;
    constexpr int32_t short_side = 256;

    ExpectEveryCodeDecodedToTheNearestFloat<uint8_t>(byte_side, stream);
    ExpectEveryCodeDecodedToTheNearestFloat<int8_t>(byte_side, stream);
    ExpectEveryCodeDecodedToTheNearestFloat<uint16_t>(short_side, stream);
    ExpectEveryCodeDecodedToTheNearestFloat<int16_t>(short_side, stream);
}

TEST_F(TEXTURE_software_views, decodes_every_srgb_code_within_the_precision_of_pow)
{
    constexpr double pow_relative_error = 4e-6;
    const Stream stream = GetStream();
    std::vector<uint8_t> codes;
    for (int32_t code = 0; code < srgb_code_count; ++code)
        codes.insert(codes.end(), texel_channels, static_cast<uint8_t>(code));
    const Array<uint8_t, 3> texels(
        Array<uint8_t>(codes, stream).GetBuffer(), {srgb_side, srgb_side, texel_channels}
    );
    const TextureAllocation srgb = {1, false, TextureFormat::Rgba8UnormSrgb};
    const Texture2D texture(texels, stream, srgb, DescribeClosestMode(TextureMode::Software));

    const std::vector<float> loaded = LoadEveryTexel(texture, stream);

    for (int32_t code = 0; code < srgb_code_count; ++code)
    {
        const double expected = ConvertSrgbToLinear(code);
        EXPECT_NEAR(loaded[code * texel_channels], expected, expected * pow_relative_error)
            << "sRGB code " << code;
    }
}

TEST_F(TEXTURE_views_across_modes, samples_an_array_that_mixes_both_modes)
{
    const Stream stream = GetStream();
    const Array<float, 2> texels = UploadRows<float>({1, 2, 3, 4}, 2, stream);
    const Texture2D hardware(texels, stream);
    const Texture2D software(
        UploadRows<float>({5, 6, 7, 8}, 2, stream),
        stream,
        {},
        DescribeSampling(TextureMode::Software)
    );
    const Array<Texture2DView> views(
        std::vector<Texture2DView>{hardware, software, hardware}, stream
    );
    const Array<float, 2> sampled = Zeros<float, 2>({3, texel_channels}, stream);

    Launch(texture_view_test::SampleEachTexture, {3, 1, 1}, {views, 0.25f, 0.75f, sampled}, stream);

    EXPECT_EQ(ListChannel(sampled, 0, stream), (std::vector<float>{3, 7, 3}));
}

INSTANTIATE_TEST_SUITE_P(
    each_mode,
    TEXTURE_views,
    testing::Values(TextureMode::Hardware, TextureMode::Software),
    NameModeParameter
);
