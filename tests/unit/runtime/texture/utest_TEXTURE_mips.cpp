// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "TextureTest.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/texture/Texture.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

using TEXTURE_mips = DeviceTest;
using TEXTURE_hardware_mips = HardwareTextureTest;
using TEXTURE_mip_chains = TextureModeTest;

namespace {

struct HostLevel {
    std::array<int32_t, 3> extent;
    int32_t layer_count;
    int32_t channel_count;
};

int32_t PairTap(int32_t target, int32_t tap, int32_t source_size, int32_t target_size)
{
    if (source_size == target_size)
        return target;
    return std::min(2 * target + tap, source_size - 1);
}

template <typename T>
std::vector<T> BoxFilterLikeWarp(
    const std::vector<T>& source,
    const HostLevel& from,
    const std::array<int32_t, 3>& extent
)
{
    const auto [width, height, depth] = extent;
    std::vector<T> target;
    for (int32_t layer = 0; layer < from.layer_count; ++layer)
        for (int32_t z = 0; z < depth; ++z)
            for (int32_t y = 0; y < height; ++y)
                for (int32_t x = 0; x < width; ++x)
                    for (int32_t channel = 0; channel < from.channel_count; ++channel)
                    {
                        double sum = 0.0;
                        int32_t count = 0;
                        for (int32_t tz = 0; tz < (from.extent[2] == depth ? 1 : 2); ++tz)
                            for (int32_t ty = 0; ty < (from.extent[1] == height ? 1 : 2); ++ty)
                                for (int32_t tx = 0; tx < (from.extent[0] == width ? 1 : 2); ++tx)
                                {
                                    const int32_t sx = PairTap(x, tx, from.extent[0], width);
                                    const int32_t sy = PairTap(y, ty, from.extent[1], height);
                                    const int32_t sz = PairTap(z, tz, from.extent[2], depth);
                                    const int32_t row =
                                        ((layer * from.extent[2] + sz) * from.extent[1] + sy);
                                    sum += static_cast<double>(
                                        source
                                            [(row * from.extent[0] + sx) * from.channel_count +
                                             channel]
                                    );
                                    ++count;
                                }
                        const double average = sum / count;
                        if constexpr (std::numeric_limits<T>::is_integer)
                            target.push_back(static_cast<T>(std::nearbyint(average)));
                        else
                            target.push_back(static_cast<T>(average));
                    }
    return target;
}

template <typename T, size_t N>
std::vector<T> ReadLevel(
    const Texture& texture,
    const std::array<int32_t, N>& shape,
    uint32_t level,
    const Stream& stream
)
{
    const Array<T, N> texels = Zeros<T, N>(shape, stream);
    texture.CopyTo(texels, stream, level);
    return texels.List(stream);
}

template <typename T, size_t N>
Array<T, N> Upload(
    const std::vector<T>& values,
    const std::array<int32_t, N>& shape,
    const Stream& stream
)
{
    Array<T, N> array = Zeros<T, N>(shape, stream);
    array.Assign(values, stream);
    return array;
}

}  // namespace

TEST_P(TEXTURE_mip_chains, builds_a_full_chain_from_data_like_warps_box_filter)
{
    const Stream stream = GetStream();
    const std::vector<uint8_t> image = {10, 200, 31, 7,   255, 0,  98, 99, 1,  2,
                                        60, 61,  62, 250, 3,   17, 18, 19, 20, 21,
                                        5,  6,   7,  128, 129, 4,  44, 45, 46, 47};
    const Texture2D texture(
        Upload<uint8_t, 3>(image, {3, 5, 2}, stream), stream, {0}, DescribeMode()
    );

    const std::vector<uint8_t> first = BoxFilterLikeWarp(image, {{5, 3, 1}, 1, 2}, {2, 1, 1});
    const std::vector<uint8_t> second = BoxFilterLikeWarp(first, {{2, 1, 1}, 1, 2}, {1, 1, 1});

    ASSERT_EQ(texture.GetNumMipLevels(), 3u);
    EXPECT_FALSE(HasUsage(texture.GetUsage(), TextureUsage::Storage));
    EXPECT_EQ(Texture2DView(texture).surfaces, no_surfaces);
    EXPECT_EQ((ReadLevel<uint8_t, 3>(texture, {1, 2, 2}, 1, stream)), first);
    EXPECT_EQ((ReadLevel<uint8_t, 3>(texture, {1, 1, 2}, 2, stream)), second);
}

TEST_P(TEXTURE_mip_chains, rounds_signed_integers_to_even_and_averages_volumes)
{
    const Stream stream = GetStream();
    const std::vector<int32_t> line = {-3, -2, 5, 6, 7};
    const Texture1D integers(Upload<int32_t, 1>(line, {5}, stream), stream, {3}, DescribeMode());
    const std::vector<float> volume = {0.5f, 1.25f, -2.0f, 4.0f, 3.5f, 0.75f,
                                       8.0f, -1.5f, 2.25f, 6.0f, 1.0f, -0.25f};
    const Texture3D blended(
        Upload<float, 3>(volume, {2, 2, 3}, stream), stream, {2}, DescribeMode()
    );

    EXPECT_EQ((ReadLevel<int32_t, 1>(integers, {2}, 1, stream)), (std::vector<int32_t>{-2, 6}));
    EXPECT_EQ((ReadLevel<int32_t, 1>(integers, {1}, 2, stream)), (std::vector<int32_t>{2}));
    EXPECT_EQ(
        (ReadLevel<float, 3>(blended, {1, 1, 1}, 1, stream)),
        BoxFilterLikeWarp(volume, {{3, 2, 2}, 1, 1}, {1, 1, 1})
    );
}

TEST_F(TEXTURE_mips, regenerates_each_cube_face_from_its_base_level)
{
    const Stream stream = GetStream();
    std::vector<float> faces;
    for (int32_t texel = 0; texel < 6 * 4; ++texel)
        faces.push_back(static_cast<float>(texel * texel % 11) + 0.5f);
    const TextureCube cube(GetStream(), {2, 2, 1, 1, ScalarType::Float32, 2});
    cube.CopyFrom(Upload<float, 3>(faces, {6, 2, 2}, stream), stream, 0);

    cube.GenerateMips(stream);

    EXPECT_EQ(
        (ReadLevel<float, 3>(cube, {6, 1, 1}, 1, stream)),
        BoxFilterLikeWarp(faces, {{2, 2, 1}, 6, 1}, {1, 1, 1})
    );
}

TEST_F(TEXTURE_mips, regenerates_writable_textures_of_every_shape_in_place)
{
    const Stream stream = GetStream();
    const TextureAllocation writable_chain = {0, true};
    const std::vector<int16_t> line = {-32768, 32767, -5, 8, 1};
    const Texture1D shorts(Upload<int16_t, 1>(line, {5}, stream), stream, writable_chain);
    const std::vector<int8_t> image = {-128, 127, 3,  -4, 9,   -9, 100, -100, 7,  8,
                                       -1,   0,   55, 66, -77, 88, 1,   2,    -3, 4,
                                       5,    -6,  7,  -8, 9,   10, 11,  -12,  13, 14};
    const Texture2D bytes(Upload<int8_t, 3>(image, {3, 5, 2}, stream), stream, writable_chain);
    const std::vector<float> volume = {0.5f, 1.25f, -2.0f, 4.0f, 3.5f, 0.75f,
                                       8.0f, -1.5f, 2.25f, 6.0f, 1.0f, -0.25f};
    const Texture3D blended(Upload<float, 3>(volume, {3, 2, 2}, stream), stream, {2, true});
    std::vector<float> faces;
    for (int32_t texel = 0; texel < 6 * 4; ++texel)
        faces.push_back(static_cast<float>(texel * 7 % 13) - 2.5f);
    const TextureCube cube(stream, {2, 2, 1, 1, ScalarType::Float32, {2, true}});
    cube.CopyFrom(Upload<float, 3>(faces, {6, 2, 2}, stream), stream, 0);

    cube.GenerateMips(stream);

    const std::vector<int16_t> line_level = BoxFilterLikeWarp(line, {{5, 1, 1}, 1, 1}, {2, 1, 1});
    const std::vector<int8_t> image_level = BoxFilterLikeWarp(image, {{5, 3, 1}, 1, 2}, {2, 1, 1});
    EXPECT_EQ((ReadLevel<int16_t, 1>(shorts, {2}, 1, stream)), line_level);
    EXPECT_EQ(
        (ReadLevel<int16_t, 1>(shorts, {1}, 2, stream)),
        BoxFilterLikeWarp(line_level, {{2, 1, 1}, 1, 1}, {1, 1, 1})
    );
    EXPECT_EQ((ReadLevel<int8_t, 3>(bytes, {1, 2, 2}, 1, stream)), image_level);
    EXPECT_EQ(
        (ReadLevel<int8_t, 3>(bytes, {1, 1, 2}, 2, stream)),
        BoxFilterLikeWarp(image_level, {{2, 1, 1}, 1, 2}, {1, 1, 1})
    );
    EXPECT_EQ(
        (ReadLevel<float, 3>(blended, {1, 1, 1}, 1, stream)),
        BoxFilterLikeWarp(volume, {{2, 2, 3}, 1, 1}, {1, 1, 1})
    );
    EXPECT_EQ(
        (ReadLevel<float, 3>(cube, {6, 1, 1}, 1, stream)),
        BoxFilterLikeWarp(faces, {{2, 2, 1}, 6, 1}, {1, 1, 1})
    );
}

TEST_F(TEXTURE_hardware_mips, averages_srgb_colors_in_linear_light)
{
    const Stream stream = GetStream();
    const TextureDesc desc = {
        TextureDimension::Texture2D,
        2,
        1,
        1,
        1,
        2,
        TextureFormat::Rgba8UnormSrgb,
        TextureUsage::Sampled | TextureUsage::CopySource | TextureUsage::CopyTarget
    };
    const Texture texture(GetDevice(), GetDevice().GetBackend().CreateTexture(desc));
    texture.CopyFrom(
        Upload<uint8_t, 3>({0, 255, 188, 0, 255, 255, 188, 255}, {1, 2, 4}, stream), stream, 0
    );

    texture.GenerateMips(stream);

    const std::vector<uint8_t> averaged = ReadLevel<uint8_t, 3>(texture, {1, 1, 4}, 1, stream);
    EXPECT_EQ(averaged, (std::vector<uint8_t>{188, 255, 188, 128}));
}

INSTANTIATE_TEST_SUITE_P(
    each_mode,
    TEXTURE_mip_chains,
    testing::Values(TextureMode::Hardware, TextureMode::Software),
    NameModeParameter
);
