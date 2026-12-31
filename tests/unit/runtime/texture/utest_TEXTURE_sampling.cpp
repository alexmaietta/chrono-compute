// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "TextureTest.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/texture/Texture.h"
#include "support/DeviceTest.h"
#include "utest_TEXTURE_sampling_kernels.h"

using namespace chrono_compute;

using TEXTURE_sampling = TextureModeTest;
using TEXTURE_hardware_sampling = HardwareTextureTest;

namespace {

template <typename Kernel, typename Kind>
std::vector<float> Sample(
    const Kernel& kernel,
    const Kind& texture,
    const std::vector<float>& coords,
    int32_t axes,
    const Stream& stream,
    float lod = 0.0f
)
{
    const Array<float, 2> positions = UploadRows(coords, axes, stream);
    const int32_t count = positions.GetShape()[0];
    const Array<float, 2> texels = Zeros<float, 2>({count, texel_channels}, stream);

    Launch(kernel, {static_cast<uint32_t>(count), 1, 1}, {texture, positions, lod, texels}, stream);
    return ListChannel(texels, 0, stream);
}

class UnfilterableTexture : public ITexture {
  public:
    const TextureDesc& GetDesc() const override
    {
        return m_desc;
    }

    bool CanFilterLinearly() const override
    {
        return false;
    }

  private:
    TextureDesc m_desc = {TextureDimension::Texture2D, 1, 1, 1, 1, 1, TextureFormat::Rgba32Float,
                          TextureUsage::Sampled};
};

TextureSampling DescribeClosest(TextureMode mode, TextureAddressMode address_mode)
{
    TextureSampling sampling;
    sampling.mode = mode;
    sampling.filter_mode = TextureFilterMode::Closest;
    sampling.address_modes.fill(address_mode);
    return sampling;
}

struct HostTexels {
    std::vector<std::vector<float>> levels;
    std::vector<std::array<int32_t, 3>> sizes;
    std::array<TextureAddressMode, 3> address_modes;
    bool is_linear;
    bool blends_levels;
};

struct HostTaps {
    int32_t first;
    int32_t second;
    float weight;
};

HostTaps FindHostTaps(float position, int32_t size, bool is_linear)
{
    const float scaled = position * static_cast<float>(size);
    if (!is_linear)
    {
        const auto texel = static_cast<int32_t>(std::floor(scaled));
        return {texel, texel, 0.0f};
    }
    const float centered = scaled - 0.5f;
    const float first = std::floor(centered);
    return {static_cast<int32_t>(first), static_cast<int32_t>(first) + 1, centered - first};
}

std::optional<int32_t> AddressHostTexel(int32_t texel, int32_t size, TextureAddressMode mode)
{
    const int32_t period = mode == TextureAddressMode::Mirror ? 2 * size : size;
    const int32_t folded = ((texel % period) + period) % period;
    switch (mode)
    {
    case TextureAddressMode::Wrap:
        return folded;
    case TextureAddressMode::Mirror:
        return folded < size ? folded : period - 1 - folded;
    case TextureAddressMode::Border:
        return texel >= 0 && texel < size ? std::optional<int32_t>(texel) : std::nullopt;
    case TextureAddressMode::Clamp:
        break;
    }
    return std::clamp(texel, 0, size - 1);
}

float BlendHost(float first, float second, float weight)
{
    const float kept = first * (1.0f - weight);
    const float added = second * weight;
    return kept + added;
}

float LoadHost(const HostTexels& texels, int32_t level, const std::array<int32_t, 3>& texel)
{
    const std::array<int32_t, 3>& size = texels.sizes[level];
    std::array<int32_t, 3> addressed = {};
    for (size_t axis = 0; axis < texel.size(); ++axis)
    {
        const std::optional<int32_t> inside =
            AddressHostTexel(texel[axis], size[axis], texels.address_modes[axis]);
        if (!inside)
            return 0.0f;
        addressed[axis] = *inside;
    }
    return texels.levels[level][(addressed[2] * size[1] + addressed[1]) * size[0] + addressed[0]];
}

float BlendHostAxes(
    const HostTexels& texels,
    int32_t level,
    const std::array<HostTaps, 3>& taps,
    int32_t axis,
    std::array<int32_t, 3> texel
)
{
    if (axis < 0)
        return LoadHost(texels, level, texel);
    texel[axis] = taps[axis].first;
    const float first = BlendHostAxes(texels, level, taps, axis - 1, texel);
    texel[axis] = taps[axis].second;
    const float second = BlendHostAxes(texels, level, taps, axis - 1, texel);
    return BlendHost(first, second, taps[axis].weight);
}

float SampleHostLevel(const HostTexels& texels, const std::vector<float>& position, int32_t level)
{
    std::array<HostTaps, 3> taps = {};
    for (size_t axis = 0; axis < position.size(); ++axis)
        taps[axis] = FindHostTaps(position[axis], texels.sizes[level][axis], texels.is_linear);
    if (!texels.is_linear)
        return LoadHost(texels, level, {taps[0].first, taps[1].first, taps[2].first});
    return BlendHostAxes(texels, level, taps, static_cast<int32_t>(position.size()) - 1, {});
}

float SampleHost(const HostTexels& texels, const std::vector<float>& position, float lod)
{
    const auto last_level = static_cast<int32_t>(texels.levels.size()) - 1;
    const float clamped = std::clamp(lod, 0.0f, static_cast<float>(last_level));
    if (!texels.blends_levels)
    {
        const int32_t level =
            std::min(static_cast<int32_t>(std::ceil(clamped + 0.5f)) - 1, last_level);
        return SampleHostLevel(texels, position, level);
    }

    const float lower = std::floor(clamped);
    const auto level = static_cast<int32_t>(lower);
    const int32_t next_level = std::min(level + 1, last_level);
    const float nearer = SampleHostLevel(texels, position, level);
    if (next_level == level)
        return nearer;
    return BlendHost(nearer, SampleHostLevel(texels, position, next_level), clamped - lower);
}

std::vector<float> SampleHostPoints(
    const HostTexels& texels,
    const std::vector<float>& coords,
    size_t axes,
    float lod
)
{
    std::vector<float> samples;
    for (size_t index = 0; index < coords.size(); index += axes)
    {
        const std::vector<float> position(coords.begin() + index, coords.begin() + index + axes);
        samples.push_back(SampleHost(texels, position, lod));
    }
    return samples;
}

std::vector<float> ListSpreadCoords(size_t count, size_t axes)
{
    constexpr float lowest = -0.65f;
    constexpr float span = 2.4f;
    constexpr float golden_ratio_fraction = 0.618034f;
    std::vector<float> coords;
    for (size_t index = 0; index < count * axes; ++index)
    {
        const float fraction =
            std::fmod(static_cast<float>(index + 1) * golden_ratio_fraction, 1.0f);
        coords.push_back(lowest + span * fraction);
    }
    return coords;
}

}  // namespace

TEST_P(TEXTURE_sampling, samples_texel_centers_with_closest_and_linear_filters)
{
    const Stream stream = GetStream();
    const Array<float, 2> texels = UploadRows<float>({1, 2, 3, 4}, 2, stream);
    const Texture2D closest(
        texels, stream, {}, DescribeClosest(GetParam(), TextureAddressMode::Clamp)
    );
    const Texture2D linear(texels, stream, {}, DescribeMode());
    const std::vector<float> centers = {0.25f, 0.25f, 0.75f, 0.25f, 0.25f, 0.75f, 0.75f, 0.75f};
    const std::vector<float> between = {0.5f, 0.5f, 0.5f, 0.25f};

    EXPECT_EQ(
        Sample(texture_test::SampleImage, closest, centers, 2, stream),
        (std::vector<float>{1, 2, 3, 4})
    );
    EXPECT_EQ(
        Sample(texture_test::SampleImage, linear, between, 2, stream),
        (std::vector<float>{2.5f, 1.5f})
    );
    EXPECT_EQ(linear.GetFilterMode(), TextureFilterMode::Linear);
    EXPECT_EQ(linear.GetAddressModeU(), TextureAddressMode::Clamp);
}

TEST_P(TEXTURE_sampling, applies_each_address_mode_past_the_edges)
{
    const Stream stream = GetStream();
    const Array<float> line(std::vector<float>{10, 20, 30, 40}, stream);
    const std::vector<float> outside = {-0.375f, 1.375f};
    const std::pair<TextureAddressMode, std::vector<float>> expectations[] = {
        {TextureAddressMode::Wrap, {30, 20}},
        {TextureAddressMode::Clamp, {10, 40}},
        {TextureAddressMode::Mirror, {20, 30}},
        {TextureAddressMode::Border, {0, 0}},
    };

    for (const auto& [address_mode, expected] : expectations)
    {
        const Texture1D texture(line, stream, {}, DescribeClosest(GetParam(), address_mode));
        EXPECT_EQ(Sample(texture_test::SampleLine, texture, outside, 1, stream), expected)
            << "address mode " << static_cast<int>(address_mode);
    }
}

TEST_P(TEXTURE_sampling, samples_in_texel_space_without_normalized_coords)
{
    const Stream stream = GetStream();
    const Array<float, 2> texels = UploadRows<float>({1, 2, 3, 4}, 2, stream);
    TextureSampling sampling = DescribeClosest(GetParam(), TextureAddressMode::Clamp);
    sampling.normalized_coords = false;
    const Texture2D closest(texels, stream, {}, sampling);
    sampling.filter_mode = TextureFilterMode::Linear;
    const Texture2D linear(texels, stream, {}, sampling);

    EXPECT_EQ(
        Sample(texture_test::SampleImage, closest, {1.5f, 0.5f, 0.5f, 1.5f}, 2, stream),
        (std::vector<float>{2, 3})
    );
    EXPECT_EQ(
        Sample(texture_test::SampleImage, linear, {1.0f, 1.0f}, 2, stream),
        (std::vector<float>{2.5f})
    );
    EXPECT_FALSE(linear.GetNormalizedCoords());
}

TEST_P(TEXTURE_sampling, reads_normalized_texels_and_integers_by_value)
{
    const Stream stream = GetStream();
    const TextureSampling sampling = DescribeMode();
    const Texture2D bytes(UploadRows<uint8_t>({0, 255}, 2, stream), stream, {}, sampling);
    const Texture2D unsigned_ints(
        UploadRows<uint32_t>({7, 4000000000u}, 2, stream), stream, {}, sampling
    );
    const Texture2D signed_ints(UploadRows<int32_t>({-5, 9}, 2, stream), stream, {}, sampling);
    const std::vector<float> centers = {0.25f, 0.5f, 0.75f, 0.5f};

    EXPECT_EQ(
        Sample(texture_test::SampleImage, bytes, centers, 2, stream),
        (std::vector<float>{0.0f, 1.0f})
    );
    EXPECT_EQ(
        Sample(texture_test::SampleImage, unsigned_ints, centers, 2, stream),
        (std::vector<float>{7.0f, 4000000000.0f})
    );
    EXPECT_EQ(
        Sample(texture_test::SampleImage, signed_ints, centers, 2, stream),
        (std::vector<float>{-5.0f, 9.0f})
    );
    EXPECT_EQ(unsigned_ints.GetFilterMode(), TextureFilterMode::Closest);
}

TEST_P(TEXTURE_sampling, samples_volumes)
{
    const Stream stream = GetStream();
    const Texture3D volume(
        UploadVolume<float>({1, 2, 3, 4}, {2, 1, 2}, stream), stream, {}, DescribeMode()
    );

    EXPECT_EQ(
        Sample(
            texture_test::SampleVolume, volume, {0.5f, 0.5f, 0.5f, 0.75f, 0.5f, 0.75f}, 3, stream
        ),
        (std::vector<float>{2.5f, 4.0f})
    );
}

TEST_P(TEXTURE_sampling, samples_cube_faces)
{
    const Stream stream = GetStream();
    const TextureCube cube(
        UploadVolume<float>({0, 1, 2, 3, 4, 5}, {6, 1, 1}, stream), stream, {}, DescribeMode()
    );
    const std::vector<float> directions = {1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1};

    EXPECT_EQ(
        Sample(texture_test::SampleCube, cube, directions, 3, stream),
        (std::vector<float>{0, 1, 2, 3, 4, 5})
    );
}

TEST_F(TEXTURE_hardware_sampling, filters_across_cube_edges_and_corners_in_software)
{
    constexpr int32_t side = 4;
    constexpr float filter_precision = 0.01f;
    const Stream stream = GetStream();
    std::mt19937 random(7);
    std::vector<float> faces(6 * side * side);
    for (float& texel : faces)
        texel = static_cast<float>(random() % 256) / 255.0f;
    std::vector<float> directions;
    for (int32_t index = 0; index < 1000; ++index)
        for (int32_t axis = 0; axis < 3; ++axis)
            directions.push_back(static_cast<float>(random() % 9) - 4.03f);
    for (const float x : {-1.0f, 1.0f})
        for (const float y : {-1.0f, 1.0f})
            for (const float z : {-1.0f, 1.0f})
                directions.insert(directions.end(), {x, 0.97f * y, 0.95f * z});

    const Array<float, 3> texels = UploadVolume(faces, {6, side, side}, stream);
    const TextureAllocation mipmapped = {3};
    const TextureCube hardware(texels, stream, mipmapped, DescribeSampling(TextureMode::Hardware));
    const TextureCube software(texels, stream, mipmapped, DescribeSampling(TextureMode::Software));

    for (const float lod : {0.0f, 1.25f})
        EXPECT_THAT(
            Sample(texture_test::SampleCube, software, directions, 3, stream, lod),
            testing::Pointwise(
                testing::FloatNear(filter_precision),
                Sample(texture_test::SampleCube, hardware, directions, 3, stream, lod)
            )
        );
}

TEST_P(TEXTURE_sampling, samples_and_loads_a_chosen_mip_level)
{
    const Stream stream = GetStream();
    const Texture2D texture(GetStream(), {2, 2, 1, 1, ScalarType::Float32, 2}, DescribeMode());
    texture.CopyFrom(UploadRows<float>({1, 2, 3, 4}, 2, stream), stream, 0);
    texture.CopyFrom(UploadRows<float>({7}, 1, stream), stream, 1);
    const Array<int32_t, 2> positions = UploadRows<int32_t>({1, 1, 0, 0}, 2, stream);
    const Array<float, 2> loaded = Zeros<float, 2>({2, texel_channels}, stream);

    Launch(texture_test::LoadImage, {2, 1, 1}, {texture, positions, 0, loaded}, stream);

    EXPECT_EQ(ListChannel(loaded, 0, stream), (std::vector<float>{4, 1}));
    EXPECT_EQ(ListChannel(loaded, 3, stream), (std::vector<float>{1, 1}));
    EXPECT_EQ(
        Sample(texture_test::SampleImage, texture, {0.25f, 0.25f}, 2, stream, 1.0f),
        (std::vector<float>{7})
    );
}

TEST_P(TEXTURE_sampling, replays_captured_sampling_like_eager_launches)
{
    const Stream stream = GetStream();
    const Texture2D texture(UploadRows<float>({1, 2, 3, 4}, 2, stream), stream, {}, DescribeMode());
    Array<float, 2> positions = UploadRows<float>({0.5f, 0.5f}, 2, stream);
    Array<float, 2> texels = Zeros<float, 2>({1, texel_channels}, stream);
    const auto launch = [&] {
        Launch(texture_test::SampleImage, {1, 1, 1}, {texture, positions, 0.0f, texels}, stream);
    };

    CaptureBegin(stream);
    launch();
    const Graph graph = CaptureEnd(stream);
    positions.Assign({0.5f, 0.25f}, stream);
    CaptureLaunch(graph, stream);
    const std::vector<float> replayed = texels.List(stream);
    texels.Zero(stream);
    launch();

    EXPECT_EQ(replayed, texels.List(stream));
    EXPECT_EQ(replayed[0], 1.5f);
}

TEST_F(TEXTURE_hardware_sampling, keeps_a_dropped_textures_handle_until_its_launches_finish)
{
    const Stream stream = GetStream();
    stream.Synchronize();

    std::optional<Texture2D> dropped(std::in_place, UploadRows<float>({5}, 1, stream), stream);
    const uint64_t handle = Texture2DView(*dropped).handle;

    Launch(
        texture_test::SampleImage, {1, 1, 1},
        {*dropped, UploadRows<float>({0.5f, 0.5f}, 2, stream), 0.0f,
         Zeros<float, 2>({1, texel_channels}, stream)},
        stream
    );
    dropped.reset();
    const Texture2D during(UploadRows<float>({6}, 1, stream), stream);
    stream.Synchronize();

    constexpr size_t most_free_handles = 256;
    std::vector<Texture2D> later;
    const auto has_reused_handle = [&] {
        return !later.empty() && Texture2DView(later.back()).handle == handle;
    };
    while (!has_reused_handle() && later.size() < most_free_handles)
        later.emplace_back(stream, TextureLayout{1, 1});

    EXPECT_NE(Texture2DView(during).handle, handle);
    EXPECT_TRUE(has_reused_handle());
}

TEST_P(TEXTURE_sampling, rejects_blending_32_bit_integer_texels)
{
    TextureSampling linear = DescribeMode();
    linear.filter_mode = TextureFilterMode::Linear;
    TextureSampling blended_levels = DescribeMode();
    blended_levels.mip_filter_mode = TextureFilterMode::Linear;

    EXPECT_THROW(Texture2D(GetStream(), {1, 1, 1, 1, ScalarType::UInt32}, linear), ArgumentError);
    EXPECT_THROW(
        Texture2D(GetStream(), {2, 2, 1, 1, ScalarType::Int32, 2}, blended_levels), ArgumentError
    );
    EXPECT_NO_THROW(Texture2D(GetStream(), {2, 2, 1, 1, ScalarType::Int32, 1}, blended_levels));
}

TEST_F(TEXTURE_hardware_sampling, refuses_linear_filtering_the_device_cant_do)
{
    EXPECT_THROW(Texture(GetDevice(), std::make_unique<UnfilterableTexture>()), UnsupportedError);
}

TEST_P(TEXTURE_sampling, describes_its_texels_and_sampling_for_kernels)
{
    TextureSampling sampling = DescribeMode();
    sampling.filter_mode = TextureFilterMode::Closest;
    sampling.address_modes = {
        TextureAddressMode::Wrap, TextureAddressMode::Mirror, TextureAddressMode::Border
    };
    sampling.normalized_coords = false;
    const Texture2D texture(GetStream(), {3, 2, 1, 2, ScalarType::UInt16, 2}, sampling);

    const Texture2DView view = texture;

    const uint32_t mirror_v = static_cast<uint32_t>(TextureAddressMode::Mirror)
                              << (address_mode_shift + address_mode_width);
    const uint32_t border_w = static_cast<uint32_t>(TextureAddressMode::Border)
                              << (address_mode_shift + 2 * address_mode_width);
    EXPECT_EQ(view.format & format_channel_mask, 2u);
    EXPECT_EQ(view.format >> format_encoding_shift, unorm16_texels);
    const uint32_t two_levels = 2u << level_count_shift;
    const uint32_t storage = GetParam() == TextureMode::Software ? software_texels_flag : 0u;
    EXPECT_EQ(view.sampling, storage | two_levels | linear_mip_filter_flag | mirror_v | border_w);
    EXPECT_EQ(view.width, 3u);
    EXPECT_EQ(view.height, 2u);
}

TEST_P(TEXTURE_sampling, blends_mip_levels_exactly_like_a_host_filter)
{
    const Stream stream = GetStream();
    TextureSampling sampling = DescribeMode();
    sampling.address_modes = {
        TextureAddressMode::Mirror, TextureAddressMode::Border, TextureAddressMode::Clamp
    };
    const HostTexels host = {
        {{0.5f, 3.25f, 7.0f, 1.5f, 9.75f, 2.0f, 4.5f, 8.25f, 6.0f, 0.25f, 5.5f, 3.0f},
         {2.75f, 6.5f},
         {4.0f}},
        {{4, 3, 1}, {2, 1, 1}, {1, 1, 1}},
        sampling.address_modes,
        true,
        true,
    };
    const Texture2D texture(GetStream(), {4, 3, 1, 1, ScalarType::Float32, 3}, sampling);
    for (int32_t level = 0; level < 3; ++level)
        texture.CopyFrom(
            UploadRows<float>(host.levels[level], host.sizes[level][0], stream), stream, level
        );
    const std::vector<float> coords = ListSpreadCoords(48, 2);

    for (const float lod : {0.0f, 0.3f, 1.75f, 9.0f})
    {
        const std::vector<float> exact =
            Sample(texture_test::SampleImageExactly, texture, coords, 2, stream, lod);
        const std::vector<float> filtered =
            Sample(texture_test::SampleImage, texture, coords, 2, stream, lod);

        EXPECT_EQ(exact, SampleHostPoints(host, coords, 2, lod)) << "at lod " << lod;
        constexpr float texel_range = 9.75f;
        constexpr float filter_unit_tolerance = texel_range / 128.0f;
        for (size_t index = 0; index < exact.size(); ++index)
            EXPECT_NEAR(filtered[index], exact[index], filter_unit_tolerance)
                << "at lod " << lod << " sample " << index;
    }
}

TEST_P(TEXTURE_sampling, blends_volumes_and_picks_closest_texels_exactly)
{
    const Stream stream = GetStream();
    TextureSampling linear = DescribeMode();
    linear.address_modes = {
        TextureAddressMode::Wrap, TextureAddressMode::Clamp, TextureAddressMode::Mirror
    };
    TextureSampling closest = linear;
    closest.filter_mode = TextureFilterMode::Closest;
    const std::vector<float> values = {1.5f, -2.0f, 4.25f, 0.5f, 3.0f,  -1.25f,
                                       6.0f, 2.5f,  -3.5f, 7.0f, 0.75f, 5.0f};
    HostTexels host = {{values}, {{3, 2, 2}}, linear.address_modes, true, false};
    const Texture3D blended(UploadVolume<float>(values, {2, 2, 3}, stream), stream, {}, linear);
    const Texture3D picked(UploadVolume<float>(values, {2, 2, 3}, stream), stream, {}, closest);
    const std::vector<float> coords = ListSpreadCoords(32, 3);

    const std::vector<float> exact =
        Sample(texture_test::SampleVolumeExactly, blended, coords, 3, stream);
    EXPECT_EQ(exact, SampleHostPoints(host, coords, 3, 0.0f));

    host.is_linear = false;
    const std::vector<float> nearest =
        Sample(texture_test::SampleVolumeExactly, picked, coords, 3, stream);
    EXPECT_EQ(nearest, SampleHostPoints(host, coords, 3, 0.0f));
    EXPECT_EQ(nearest, Sample(texture_test::SampleVolume, picked, coords, 3, stream));
}

TEST_P(TEXTURE_sampling, picks_the_level_a_footprint_covers)
{
    const Stream stream = GetStream();
    TextureSampling sampling = DescribeClosest(GetParam(), TextureAddressMode::Clamp);
    sampling.mip_filter_mode = TextureFilterMode::Closest;
    TextureSampling in_texels = sampling;
    in_texels.normalized_coords = false;
    const Texture2D normalized(GetStream(), {4, 4, 1, 1, ScalarType::Float32, 3}, sampling);
    const Texture2D unnormalized(GetStream(), {4, 4, 1, 1, ScalarType::Float32, 3}, in_texels);
    for (const Texture2D* texture : {&normalized, &unnormalized})
        for (int32_t level = 0; level < 3; ++level)
        {
            const int32_t side = 4 >> level;
            const std::vector<float> constant(side * side, 1.0f + 4.0f * level);
            texture->CopyFrom(UploadRows(constant, side, stream), stream, level);
        }
    const std::vector<float> normalized_footprints = {0.5f, 0.5f, 0.25f, 0, 0, 0.25f,
                                                      0.5f, 0.5f, 0.5f,  0, 0, 0.5f,
                                                      0.5f, 0.5f, 1.0f,  0, 0, 1.0f};
    const std::vector<float> texel_footprints = {2, 2, 1, 0, 0, 1, 2, 2, 2,
                                                 0, 0, 2, 2, 2, 4, 0, 0, 4};
    const std::vector<float> each_level = {1, 5, 9};

    for (const auto& [texture, footprints] :
         {std::pair{&normalized, normalized_footprints},
          std::pair{&unnormalized, texel_footprints}})
    {
        const Array<float, 2> texels = Zeros<float, 2>({3, texel_channels}, stream);
        Launch(
            texture_test::SampleImageFootprint, {3, 1, 1},
            {*texture, UploadRows(footprints, 6, stream), texels}, stream
        );
        EXPECT_EQ(ListChannel(texels, 0, stream), each_level);
    }
}

TEST_P(TEXTURE_sampling, loads_texels_of_lines)
{
    const Stream stream = GetStream();
    const std::vector<float> line = {0.25f, 0.5f, 0.75f};
    const Texture1D texture(
        Array<float>(line, stream), stream, {},
        DescribeClosest(GetParam(), TextureAddressMode::Clamp)
    );
    const Array<float, 2> texels = Zeros<float, 2>({3, texel_channels}, stream);

    Launch(texture_test::LoadLine, {3, 1, 1}, {texture, texels}, stream);

    EXPECT_EQ(ListChannel(texels, 0, stream), line);
}

TEST_P(TEXTURE_sampling, picks_footprint_levels_of_lines_volumes_and_cubes)
{
    const Stream stream = GetStream();
    TextureSampling sampling = DescribeClosest(GetParam(), TextureAddressMode::Clamp);
    sampling.mip_filter_mode = TextureFilterMode::Closest;
    const TextureAllocation two_levels = {2};
    const Texture1D line(Zeros<float, 1>({2}, stream), stream, two_levels, sampling);
    const Texture3D volume(Zeros<float, 3>({2, 2, 2}, stream), stream, two_levels, sampling);
    const TextureCube cube(Zeros<float, 3>({6, 2, 2}, stream), stream, two_levels, sampling);
    line.CopyFrom(Ones<float, 1>({1}, stream), stream, 1);
    volume.CopyFrom(Ones<float, 3>({1, 1, 1}, stream), stream, 1);
    cube.CopyFrom(Ones<float, 3>({6, 1, 1}, stream), stream, 1);

    const std::vector<float> line_footprints = {0.5f, 0.5f, 0.5f, 0.5f, 1.0f, 1.0f};
    const std::vector<float> volume_footprints = {0.5f, 0.5f, 0.5f, 0.5f, 0, 0, 0, 0.5f, 0,
                                                  0.5f, 0.5f, 0.5f, 1.0f, 0, 0, 0, 1.0f, 0};
    const std::vector<float> cube_footprints = {0, 0, 1, 0.5f, 0, 0, 0, 0.5f, 0,
                                                0, 0, 1, 2.0f, 0, 0, 0, 2.0f, 0};
    const auto sample = [&](const auto& kernel, const auto& texture,
                            const std::vector<float>& footprints) {
        const int32_t columns = static_cast<int32_t>(footprints.size()) / 2;
        const Array<float, 2> texels = Zeros<float, 2>({2, texel_channels}, stream);
        Launch(
            kernel, {2, 1, 1}, {texture, UploadRows(footprints, columns, stream), texels}, stream
        );
        return ListChannel(texels, 0, stream);
    };

    const std::vector<float> each_level = {0, 1};
    EXPECT_EQ(sample(texture_test::SampleLineFootprint, line, line_footprints), each_level);
    EXPECT_EQ(sample(texture_test::SampleVolumeFootprint, volume, volume_footprints), each_level);
    EXPECT_EQ(sample(texture_test::SampleCubeFootprint, cube, cube_footprints), each_level);
}

INSTANTIATE_TEST_SUITE_P(
    each_mode,
    TEXTURE_sampling,
    testing::Values(TextureMode::Hardware, TextureMode::Software),
    NameModeParameter
);
