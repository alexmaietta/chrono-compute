// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "TextureTest.h"
#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Buffer.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/texture/Texture.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

using TEXTURE_texture = DeviceTest;
using TEXTURE_hardware_textures = HardwareTextureTest;
using TEXTURE_texture_modes = TextureModeTest;

namespace {

std::vector<uint8_t> CopyOut(
    const Texture& texture,
    const AnyArray& like,
    const Stream& stream,
    uint32_t level = 0
)
{
    const AnyArray copied = Zeros(like.GetShape(), like.GetDtype(), stream);
    texture.CopyTo(copied, stream, level);
    return ReadBytes(copied, stream);
}

template <typename T>
std::vector<T> CountFrom(T first, size_t count)
{
    std::vector<T> values(count);
    std::iota(values.begin(), values.end(), first);
    return values;
}

}  // namespace

TEST_F(TEXTURE_texture, round_trips_every_texel_kind)
{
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

    for (const ScalarType dtype : dtypes)
        for (const int32_t num_channels : {1, 2, 4})
        {
            const Texture2D texture(GetStream(), {2, 1, 1, num_channels, dtype});
            std::vector<int32_t> shape = {1, 2};
            if (num_channels > 1)
                shape.push_back(num_channels);
            const AnyArray texels = UploadBytes(texture.GetSize(), dtype, shape, GetStream());

            texture.CopyFrom(texels, GetStream());

            EXPECT_EQ(CopyOut(texture, texels, GetStream()), ReadBytes(texels, GetStream()))
                << DataType{dtype}.GetName() << " with " << num_channels << " channels";
            EXPECT_EQ(texture.GetDtype().scalar_type, dtype);
            EXPECT_EQ(texture.GetNumChannels(), num_channels);
        }
}

TEST_F(TEXTURE_texture, builds_from_data_with_warps_shape_rules)
{
    const AnyArray line = UploadBytes(3 * sizeof(float), ScalarType::Float32, {3}, GetStream());
    const AnyArray image = UploadBytes(2 * 3 * 4, ScalarType::UInt8, {2, 3, 4}, GetStream());
    const AnyArray volume =
        UploadBytes(4 * 2 * 3 * sizeof(float), ScalarType::Float32, {4, 2, 3}, GetStream());
    const AnyArray faces =
        UploadBytes(6 * 2 * 2 * 2 * sizeof(float), ScalarType::Float32, {6, 2, 2, 2}, GetStream());

    const Texture1D texture_1d(line, GetStream());
    const Texture2D texture_2d(image, GetStream());
    const Texture3D texture_3d(volume, GetStream());
    const TextureCube cube(faces, GetStream());

    EXPECT_EQ(texture_1d.GetNdim(), 1);
    EXPECT_EQ(texture_1d.GetWidth(), 3u);
    EXPECT_EQ(texture_2d.GetNdim(), 2);
    EXPECT_EQ(texture_2d.GetWidth(), 3u);
    EXPECT_EQ(texture_2d.GetHeight(), 2u);
    EXPECT_EQ(texture_2d.GetFormat(), TextureFormat::Rgba8Unorm);
    EXPECT_EQ(texture_3d.GetDepth(), 4u);
    EXPECT_EQ(texture_3d.GetNumChannels(), 1);
    EXPECT_EQ(cube.GetLayerCount(), 6u);
    EXPECT_EQ(cube.GetNumChannels(), 2);
    EXPECT_EQ(CopyOut(cube, faces, GetStream()), ReadBytes(faces, GetStream()));
    EXPECT_EQ(CopyOut(texture_3d, volume, GetStream()), ReadBytes(volume, GetStream()));
}

TEST_P(TEXTURE_texture_modes, copies_each_mip_level_at_its_own_size)
{
    const Texture2D texture(GetStream(), {4, 2, 1, 1, ScalarType::Float32, {0}}, DescribeMode());
    const AnyArray level_1 =
        UploadBytes(2 * sizeof(float), ScalarType::Float32, {1, 2}, GetStream());
    const AnyArray level_2 = UploadBytes(sizeof(float), ScalarType::Float32, {1, 1}, GetStream());

    texture.CopyFrom(level_1, GetStream(), 1);
    texture.CopyFrom(level_2, GetStream(), 2);

    EXPECT_EQ(texture.GetNumMipLevels(), 3u);
    EXPECT_EQ(texture.GetSize(), (8u + 2u + 1u) * sizeof(float));
    EXPECT_EQ(CopyOut(texture, level_1, GetStream(), 1), ReadBytes(level_1, GetStream()));
    EXPECT_EQ(CopyOut(texture, level_2, GetStream(), 2), ReadBytes(level_2, GetStream()));
    EXPECT_THROW(texture.CopyFrom(level_1, GetStream(), 2), ArgumentError);
    EXPECT_THROW(texture.CopyFrom(level_2, GetStream(), 3), ArgumentError);
}

TEST_P(TEXTURE_texture_modes, copies_regions_and_keeps_the_texels_around_them)
{
    constexpr int32_t width = 4;
    constexpr int32_t height = 3;
    constexpr int32_t channels = 2;
    constexpr int32_t patch_side = 2;
    const Stream stream = GetStream();
    const Texture2D texture(
        stream, {width, height, 1, channels, ScalarType::UInt8, {}}, DescribeMode()
    );
    std::vector<uint8_t> expected = CountFrom<uint8_t>(1, width * height * channels);
    texture.CopyFrom(UploadVolume<uint8_t>(expected, {height, width, channels}, stream), stream);
    const std::vector<uint8_t> patch = CountFrom<uint8_t>(101, patch_side * patch_side * channels);
    const std::vector<uint8_t> row = CountFrom<uint8_t>(201, width * channels);

    texture.CopyFrom(
        UploadVolume<uint8_t>(patch, {patch_side, patch_side, channels}, stream),
        stream,
        0,
        {1, 1, 0}
    );
    texture.CopyFrom(UploadVolume<uint8_t>(row, {1, width, channels}, stream), stream);

    for (int32_t y = 0; y < patch_side; ++y)
        for (int32_t x = 0; x < patch_side * channels; ++x)
            expected[((1 + y) * width + 1) * channels + x] = patch[y * patch_side * channels + x];
    std::copy(row.begin(), row.end(), expected.begin());
    const Array<uint8_t, 3> whole = Zeros<uint8_t, 3>({height, width, channels}, stream);
    texture.CopyTo(whole, stream);
    const Array<uint8_t, 3> read_patch =
        Zeros<uint8_t, 3>({patch_side, patch_side, channels}, stream);
    texture.CopyTo(read_patch, stream, 0, {1, 1, 0});

    EXPECT_EQ(whole.List(stream), expected);
    EXPECT_EQ(read_patch.List(stream), patch);
}

TEST_P(TEXTURE_texture_modes, copies_regions_of_volumes_into_later_levels)
{
    constexpr int32_t level_side = 2;
    const Stream stream = GetStream();
    const Texture3D texture(stream, {4, 4, 4, 1, ScalarType::Float32, {2}}, DescribeMode());
    const std::vector<float> slab = {1.0f, 2.0f, 3.0f, 4.0f};

    texture.CopyFrom(
        UploadVolume<float>(slab, {level_side, 1, level_side}, stream), stream, 1, {0, 1, 0}
    );

    std::vector<float> expected(level_side * level_side * level_side, 0.0f);
    for (int32_t z = 0; z < level_side; ++z)
        for (int32_t x = 0; x < level_side; ++x)
            expected[(z * level_side + 1) * level_side + x] = slab[z * level_side + x];
    const Array<float, 3> level = Zeros<float, 3>({level_side, level_side, level_side}, stream);
    texture.CopyTo(level, stream, 1);
    EXPECT_EQ(level.List(stream), expected);
}

TEST_F(TEXTURE_texture, copies_cube_faces_along_z)
{
    constexpr int32_t side = 2;
    constexpr int32_t face_count = 6;
    constexpr uint32_t first_face = 3;
    const Stream stream = GetStream();
    const TextureCube cube(stream, {side, side, 1, 1, ScalarType::Float32, {}});
    const std::vector<float> column = {1.0f, 2.0f, 3.0f, 4.0f};

    cube.CopyFrom(UploadVolume<float>(column, {2, side, 1}, stream), stream, 0, {1, 0, first_face});

    std::vector<float> expected(face_count * side * side, 0.0f);
    for (int32_t face = 0; face < 2; ++face)
        for (int32_t y = 0; y < side; ++y)
            expected[((first_face + face) * side + y) * side + 1] = column[face * side + y];
    const Array<float, 3> faces = Zeros<float, 3>({face_count, side, side}, stream);
    cube.CopyTo(faces, stream);
    EXPECT_EQ(faces.List(stream), expected);
}

TEST_P(TEXTURE_texture_modes, rejects_regions_past_the_level)
{
    const Stream stream = GetStream();
    const Texture2D texture(stream, {4, 2, 1, 1, ScalarType::Float32, {}}, DescribeMode());
    const AnyArray patch = Zeros({2, 2}, dtype_for<float>, stream);

    texture.CopyFrom(patch, stream, 0, {2, 0, 0});

    EXPECT_THROW(texture.CopyFrom(patch, stream, 0, {3, 0, 0}), ArgumentError);
    EXPECT_THROW(texture.CopyTo(patch, stream, 0, {0, 1, 0}), ArgumentError);
    EXPECT_THROW(texture.CopyFrom(patch, stream, 0, {0, 0, 1}), ArgumentError);
}

TEST_F(TEXTURE_hardware_textures, copies_layers_with_a_layer_axis)
{
    const TextureDesc stereo = {
        TextureDimension::Texture2D,
        3,
        2,
        1,
        2,
        1,
        TextureFormat::Rgba8Unorm,
        TextureUsage::CopySource | TextureUsage::CopyTarget
    };
    const Texture texture(GetDevice(), GetDevice().GetBackend().CreateTexture(stereo));
    const AnyArray texels =
        UploadBytes(texture.GetSize(), ScalarType::UInt8, {2, 2, 3, 4}, GetStream());

    texture.CopyFrom(texels, GetStream());

    EXPECT_EQ(CopyOut(texture, texels, GetStream()), ReadBytes(texels, GetStream()));
}

TEST_P(TEXTURE_texture_modes, copies_between_textures_of_the_same_shape_in_either_mode)
{
    std::vector<TextureMode> target_modes = {TextureMode::Software};
    if (GetDevice().SupportsHardwareTextures())
        target_modes.push_back(TextureMode::Hardware);
    const TextureLayout layout = {2, 2, 1, 4, ScalarType::UInt8, {2}};
    const Texture2D source(GetStream(), layout, DescribeMode());
    const Texture2D narrower(GetStream(), {1, 2, 1, 4, ScalarType::UInt8, {2}}, DescribeMode());
    const AnyArray level_0 = UploadBytes(2 * 2 * 4, ScalarType::UInt8, {2, 2, 4}, GetStream());
    const AnyArray level_1 = UploadBytes(4, ScalarType::UInt8, {1, 1, 4}, GetStream());
    source.CopyFrom(level_0, GetStream(), 0);
    source.CopyFrom(level_1, GetStream(), 1);

    for (const TextureMode target_mode : target_modes)
    {
        const Texture2D target(GetStream(), layout, DescribeSampling(target_mode));

        target.CopyFrom(source, GetStream());

        EXPECT_EQ(CopyOut(target, level_0, GetStream(), 0), ReadBytes(level_0, GetStream()))
            << NameMode(target_mode);
        EXPECT_EQ(CopyOut(target, level_1, GetStream(), 1), ReadBytes(level_1, GetStream()))
            << NameMode(target_mode);
    }
    EXPECT_THROW(narrower.CopyFrom(source, GetStream()), ArgumentError);
    EXPECT_THROW(source.CopyFrom(source, GetStream()), ArgumentError);
}

TEST_F(TEXTURE_hardware_textures, keeps_wrapped_textures_in_the_hardware)
{
    const TextureSampling software = DescribeSampling(TextureMode::Software);
    const TextureDesc desc = {
        TextureDimension::Texture2D,
        1,
        1,
        1,
        1,
        1,
        TextureFormat::R32Float,
        TextureUsage::Sampled | TextureUsage::CopyTarget
    };
    const Texture2D software_image(GetStream(), {1, 1}, software);

    EXPECT_THROW(
        Texture(GetDevice(), GetDevice().GetBackend().CreateTexture(desc), software), ArgumentError
    );
    EXPECT_THROW(software_image.GetBackend(), ArgumentError);
    EXPECT_EQ(software_image.GetMode(), TextureMode::Software);
}

TEST_P(TEXTURE_texture_modes, round_trips_every_compressed_format)
{
    const TextureFormat formats[] = {
        TextureFormat::Bc1RgbaUnorm,
        TextureFormat::Bc1RgbaUnormSrgb,
        TextureFormat::Bc2RgbaUnorm,
        TextureFormat::Bc2RgbaUnormSrgb,
        TextureFormat::Bc3RgbaUnorm,
        TextureFormat::Bc3RgbaUnormSrgb,
        TextureFormat::Bc4RUnorm,
        TextureFormat::Bc4RSnorm,
        TextureFormat::Bc5RgUnorm,
        TextureFormat::Bc5RgSnorm,
        TextureFormat::Bc6hRgbUfloat,
        TextureFormat::Bc6hRgbFloat,
        TextureFormat::Bc7RgbaUnorm,
        TextureFormat::Bc7RgbaUnormSrgb
    };

    for (const TextureFormat format : formats)
    {
        const TextureAllocation compressed = {1, false, format};
        const Texture2D texture(
            GetStream(), {6, 5, 1, 1, ScalarType::Float32, compressed}, DescribeMode()
        );
        const int32_t block_size = static_cast<int32_t>(DescribeTexelBlock(format).size);
        const AnyArray blocks =
            UploadBytes(texture.GetSize(), ScalarType::UInt8, {2, 2, block_size}, GetStream());

        texture.CopyFrom(blocks, GetStream());

        EXPECT_EQ(CopyOut(texture, blocks, GetStream()), ReadBytes(blocks, GetStream()))
            << static_cast<int>(format);
        EXPECT_EQ(texture.GetSize(), 4u * block_size);
        EXPECT_EQ(texture.GetDtype().scalar_type, ScalarType::UInt8);
    }
}

TEST_P(TEXTURE_texture_modes, copies_whole_blocks_at_block_corners)
{
    constexpr int32_t block_size = 8;
    const TextureAllocation compressed = {1, false, TextureFormat::Bc4RUnorm};
    const Texture2D texture(
        GetStream(), {6, 6, 1, 1, ScalarType::Float32, compressed}, DescribeMode()
    );
    const AnyArray edge_block =
        UploadBytes(block_size, ScalarType::UInt8, {1, 1, block_size}, GetStream());
    const AnyArray two_blocks =
        UploadBytes(2 * block_size, ScalarType::UInt8, {1, 2, block_size}, GetStream());

    texture.CopyFrom(edge_block, GetStream(), 0, {4, 4, 0});

    std::vector<uint8_t> expected(4 * block_size);
    const std::vector<uint8_t> written = ReadBytes(edge_block, GetStream());
    std::copy(written.begin(), written.end(), expected.end() - block_size);
    const AnyArray level = Zeros({2, 2, block_size}, dtype_for<uint8_t>, GetStream());
    EXPECT_EQ(CopyOut(texture, level, GetStream()), expected);
    EXPECT_THROW(texture.CopyFrom(edge_block, GetStream(), 0, {2, 0, 0}), ArgumentError);
    EXPECT_THROW(texture.CopyFrom(two_blocks, GetStream(), 0, {4, 0, 0}), ArgumentError);
}

TEST_P(TEXTURE_texture_modes, builds_compressed_textures_from_blocks_with_zeroed_later_levels)
{
    constexpr int32_t block_size = 16;
    const AnyArray blocks =
        UploadBytes(4 * block_size, ScalarType::UInt8, {2, 2, block_size}, GetStream());
    const AnyArray later_level = Zeros({1, 1, block_size}, dtype_for<uint8_t>, GetStream());

    const Texture2D texture(
        blocks, GetStream(), {2, false, TextureFormat::Bc7RgbaUnorm}, DescribeMode()
    );

    EXPECT_EQ(texture.GetWidth(), 8u);
    EXPECT_EQ(texture.GetHeight(), 8u);
    EXPECT_EQ(texture.GetNumChannels(), 4);
    EXPECT_EQ(CopyOut(texture, blocks, GetStream()), ReadBytes(blocks, GetStream()));
    EXPECT_EQ(CopyOut(texture, later_level, GetStream(), 1), std::vector<uint8_t>(block_size, 0));
    EXPECT_THROW(texture.GenerateMips(GetStream()), ArgumentError);
}

TEST_F(TEXTURE_texture, keeps_compressed_textures_read_only)
{
    const TextureAllocation writable = {1, true, TextureFormat::Bc1RgbaUnorm};
    const TextureAllocation depth = {1, false, TextureFormat::D32Float};

    EXPECT_THROW(
        Texture2D(GetStream(), {4, 4, 1, 1, ScalarType::Float32, writable}), ArgumentError
    );
    EXPECT_THROW(Texture2D(GetStream(), {4, 4, 1, 1, ScalarType::Float32, depth}), ArgumentError);
}

TEST_F(TEXTURE_texture, rejects_layouts_it_cant_hold)
{
    EXPECT_THROW(Texture2D(GetStream(), {2, 2, 1, 3, ScalarType::Float32}), ArgumentError);
    EXPECT_THROW(Texture2D(GetStream(), {2, 2, 1, 1, ScalarType::Float64}), ArgumentError);
    EXPECT_THROW(Texture2D(GetStream(), {4, 4, 1, 1, ScalarType::Float32, {4}}), ArgumentError);
    EXPECT_THROW(Texture2D(GetStream(), {0, 1}), ArgumentError);
    EXPECT_THROW(Texture1D(GetStream(), {2, 2}), ArgumentError);
}

TEST_F(TEXTURE_hardware_textures, takes_the_exact_usage_it_is_given)
{
    const TextureDesc desc = {
        TextureDimension::Texture2D,
        4,
        2,
        1,
        1,
        1,
        TextureFormat::Rgba8Unorm,
        TextureUsage::Sampled | TextureUsage::CopyTarget
    };

    const Texture texture(GetDevice(), desc);

    EXPECT_EQ(texture.GetDesc().usage, desc.usage);
    EXPECT_EQ(texture.GetDesc().width, 4u);
}

TEST_F(TEXTURE_hardware_textures, reports_textures_the_driver_cant_make)
{
    constexpr uint32_t beyond_any_limit = 1u << 24;

    EXPECT_THROW(Texture2D(GetStream(), {beyond_any_limit, 1}), UnsupportedError);
}

TEST_F(TEXTURE_hardware_textures, rejects_copies_while_capturing)
{
    const Stream stream(GetDevice());
    const Texture2D texture(GetStream(), {1, 1, 1, 4, ScalarType::UInt8});
    const AnyArray texels = Zeros({1, 1, 4}, dtype_for<uint8_t>, GetStream());

    CaptureBegin(stream);
    EXPECT_THROW(texture.CopyFrom(texels, stream), UnsupportedError);
    EXPECT_THROW(texture.CopyTo(texels, stream), UnsupportedError);
    CaptureEnd(stream);
}

TEST_P(TEXTURE_texture_modes, samples_the_same_texels_in_another_way)
{
    const Array<float> texels(std::vector<float>{0.0f, 1.0f}, GetStream());
    TextureSampling linear;
    linear.mode = GetParam();
    const Texture1D texture(texels, GetStream(), {}, linear);
    TextureSampling closest;
    closest.filter_mode = TextureFilterMode::Closest;
    closest.address_modes[0] = TextureAddressMode::Wrap;

    const Texture1D sampled = texture.WithSampling(closest);
    sampled.CopyFrom(Array<float>(std::vector<float>{2.0f, 3.0f}, GetStream()), GetStream());

    EXPECT_TRUE(sampled.SharesTexels(texture));
    EXPECT_FALSE(sampled.SharesTexels(Texture1D(texels, GetStream(), {}, linear)));
    EXPECT_EQ(sampled.GetFilterMode(), TextureFilterMode::Closest);
    EXPECT_EQ(sampled.GetAddressModeU(), TextureAddressMode::Wrap);
    EXPECT_EQ(texture.GetFilterMode(), TextureFilterMode::Linear);
    EXPECT_EQ(CopyOut(texture, texels, GetStream()), CopyOut(sampled, texels, GetStream()));
}

TEST_P(TEXTURE_texture_modes, refuses_to_move_texels_by_sampling_differently)
{
    TextureSampling sampling;
    sampling.mode = GetParam();
    const Texture1D texture(GetStream(), {2}, sampling);
    const bool is_software = GetParam() == TextureMode::Software;
    sampling.mode = is_software ? TextureMode::Hardware : TextureMode::Software;

    EXPECT_THROW(texture.WithSampling(sampling), ArgumentError);
}

INSTANTIATE_TEST_SUITE_P(
    each_mode,
    TEXTURE_texture_modes,
    testing::Values(TextureMode::Hardware, TextureMode::Software),
    NameModeParameter
);
