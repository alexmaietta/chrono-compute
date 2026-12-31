// SPDX-License-Identifier: BSD-3-Clause

#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <set>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/image/Colors.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

constexpr float infinity = std::numeric_limits<float>::infinity();
constexpr float not_a_number = std::numeric_limits<float>::quiet_NaN();

class IMAGE_colors : public DeviceTest {
  protected:
    static std::vector<uint8_t> ListBytes(const AnyArray& image, const Stream& stream = GetStream())
    {
        std::vector<uint8_t> bytes(image.GetSize() * image.GetDtype().GetSize());
        image.Read(0, bytes.data(), image.GetSize(), stream);
        return bytes;
    }

    static std::vector<int> ListReds(const AnyArray& image)
    {
        const std::vector<uint8_t> bytes = ListBytes(image);
        std::vector<int> reds;
        for (size_t texel = 0; texel < bytes.size(); texel += 4)
            reds.push_back(bytes[texel]);
        return reds;
    }

    static std::vector<int> ListReds(
        const std::vector<float>& values,
        const image::ScalarColors& colors
    )
    {
        return ListReds(
            image::ColorizeScalars(Array<float>(values, GetStream()), GetStream(), colors)
        );
    }
};

}  // namespace

TEST_F(IMAGE_colors, encodes_linear_colors_for_hdr10_windows)
{
    constexpr float tolerance = 1.0e-4f;
    const Array<Vec4> pixels(
        std::vector<Vec4>{
            {1.0f, 1.0f, 1.0f, 0.5f}, {1.0f, 0.0f, 0.0f, 1.0f}, {200.0f, 200.0f, 200.0f, 1.0f}
        },
        GetStream()
    );

    const std::vector<Vec4> encoded =
        Array<Vec4>(image::EncodeHdr10(pixels, GetStream(), 100.0f)).List(GetStream());

    EXPECT_NEAR(encoded[0].x, 0.508078f, tolerance);
    EXPECT_NEAR(encoded[0].z, 0.508078f, tolerance);
    EXPECT_EQ(encoded[0].w, 0.5f);
    EXPECT_NEAR(encoded[1].x, 0.462073f, tolerance);
    EXPECT_NEAR(encoded[1].y, 0.271342f, tolerance);
    EXPECT_NEAR(encoded[1].z, 0.176621f, tolerance);
    EXPECT_NEAR(encoded[2].y, 1.0f, tolerance);
    EXPECT_THROW(image::EncodeHdr10(pixels, GetStream(), 0.0f), ArgumentError);
}

TEST_F(IMAGE_colors, packs_every_byte_unchanged_and_drops_alpha)
{
    std::vector<uint8_t> codes(256 * 4);
    std::vector<uint8_t> expected;
    for (int code = 0; code < 256; ++code)
        for (int channel = 0; channel < 4; ++channel)
        {
            codes[4 * code + channel] = static_cast<uint8_t>(code + channel);
            if (channel < 3)
                expected.push_back(codes[4 * code + channel]);
        }
    Array<uint8_t, 3> pixels = Empty<uint8_t, 3>({16, 16, 4}, GetDevice());
    pixels.Assign(codes, GetStream());

    const AnyArray rgb = image::PackRgb8(pixels, GetStream());

    EXPECT_EQ(rgb.GetShape(), (std::vector<int32_t>{16, 16}));
    EXPECT_EQ(ListBytes(rgb, GetStream()), expected);
}

TEST_F(IMAGE_colors, clamps_float_and_half_channels)
{
    const Array<Vec3> floats(
        std::vector<Vec3>{{-1.0f, 0.5f, 7.0f}, {not_a_number, 1.0f, 0.25f}}, GetStream()
    );
    const Array<Vec4h> halves(
        std::vector<Vec4h>{{Half(-1.0f), Half(0.5f), Half(7.0f), Half(1.0f)}}, GetStream()
    );

    EXPECT_EQ(
        ListBytes(image::PackRgb8(floats, GetStream())),
        (std::vector<uint8_t>{0, 128, 255, 0, 255, 64})
    );
    EXPECT_EQ(ListBytes(image::PackRgb8(halves, GetStream())), (std::vector<uint8_t>{0, 128, 255}));
}

TEST_F(IMAGE_colors, reads_and_writes_strided_images)
{
    std::vector<uint8_t> codes(2 * 4 * 3);
    std::iota(codes.begin(), codes.end(), uint8_t{0});
    Array<uint8_t, 3> pixels = Empty<uint8_t, 3>({2, 4, 3}, GetDevice());
    pixels.Assign(codes, GetStream());
    const Array<uint8_t, 3> out = Zeros<uint8_t, 3>({2, 4, 3}, GetStream());
    const ArraySlice all = {};
    const ArraySlice reversed = {std::nullopt, std::nullopt, -2};
    const ArraySlice even = {std::nullopt, std::nullopt, 2};

    image::PackRgb8(
        static_cast<const AnyArray&>(pixels)[{all, reversed}],
        static_cast<const AnyArray&>(out)[{all, even}],
        GetStream()
    );

    EXPECT_EQ(
        out.List(GetStream()), (std::vector<uint8_t>{9,  10, 11, 0, 0, 0, 3,  4,  5,  0, 0, 0,
                                                     21, 22, 23, 0, 0, 0, 15, 16, 17, 0, 0, 0})
    );
}

TEST_F(IMAGE_colors, accepts_images_without_pixels)
{
    const AnyArray rgb = image::PackRgb8(Zeros<Vec4, 2>({0, 4}, GetStream()), GetStream());
    const AnyArray depth = image::ColorizeScalars(Zeros<float>({0}, GetStream()), GetStream());

    EXPECT_EQ(rgb.GetShape(), (std::vector<int32_t>{0, 4}));
    EXPECT_EQ(depth.GetSize(), 0u);
}

TEST_F(IMAGE_colors, encodes_linear_color_with_exposure)
{
    const auto encode = [](float linear) {
        const double encoded =
            linear <= 0.0031308 ? 12.92 * linear : 1.055 * std::pow(linear, 1.0 / 2.4) - 0.055;
        return static_cast<int>(std::floor(255.0 * encoded + 0.5));
    };
    const Array<Vec4> pixels(
        std::vector<Vec4>{{0.001f, 0.1f, 0.4f, 0.5f}, {not_a_number, -1.0f, 9.0f, 2.0f}},
        GetStream()
    );

    const std::vector<uint8_t> plain = ListBytes(image::EncodeSrgb(pixels, GetStream()));
    const std::vector<uint8_t> brighter =
        ListBytes(image::EncodeSrgb(pixels, GetStream(), 1.0f), GetStream());

    constexpr int rounding = 1;
    EXPECT_NEAR(plain[0], encode(0.001f), rounding);
    EXPECT_NEAR(plain[1], encode(0.1f), rounding);
    EXPECT_NEAR(brighter[1], encode(0.2f), rounding);
    EXPECT_NEAR(brighter[2], encode(0.8f), rounding);
    EXPECT_EQ(plain[3], 128);
    EXPECT_EQ(brighter[3], 128);
    EXPECT_EQ(
        std::vector<uint8_t>(plain.begin() + 4, plain.end()), (std::vector<uint8_t>{0, 0, 255, 255})
    );
}

TEST_F(IMAGE_colors, converts_one_world_like_the_same_world_in_a_batch)
{
    std::vector<Vec4> colors;
    for (int texel = 0; texel < 2 * 3 * 5; ++texel)
        colors.push_back({0.03f * texel, 0.5f, 1.0f - 0.03f * texel, 1.0f});
    Array<Vec4, 3> worlds = Empty<Vec4, 3>({2, 3, 5}, GetDevice());
    worlds.Assign(colors, GetStream());
    const AnyArray second = static_cast<const AnyArray&>(worlds)[{ArrayIndex{1}}];

    const std::vector<uint8_t> batch = ListBytes(image::EncodeSrgb(worlds, GetStream()));
    const std::vector<uint8_t> alone = ListBytes(image::EncodeSrgb(second, GetStream()));

    EXPECT_EQ(
        alone, std::vector<uint8_t>(batch.begin() + static_cast<int>(alone.size()), batch.end())
    );
}

TEST_F(IMAGE_colors, replays_a_captured_conversion_like_an_eager_one)
{
    const Stream stream(GetDevice());
    Array<Vec3> pixels(std::vector<Vec3>{{0.1f, 0.2f, 0.3f}}, stream);
    const Array<Vec3ub> packed = Zeros<Vec3ub>({1}, stream);
    const Array<Vec4ub> encoded = Zeros<Vec4ub>({1}, stream);
    const Array<Vec4> decoded = Zeros<Vec4>({1}, stream);
    CaptureBegin(stream);
    image::PackRgb8(pixels, packed, stream);
    image::EncodeSrgb(pixels, encoded, stream);
    image::DecodeSrgb(encoded, decoded, stream);
    const Graph graph = CaptureEnd(stream);

    pixels.Assign({{0.9f, 0.4f, 0.6f}}, stream);
    CaptureLaunch(graph, stream);

    EXPECT_EQ(ListBytes(packed, stream), ListBytes(image::PackRgb8(pixels, stream), stream));
    EXPECT_EQ(ListBytes(encoded, stream), ListBytes(image::EncodeSrgb(pixels, stream), stream));
    EXPECT_EQ(ListBytes(decoded, stream), ListBytes(image::DecodeSrgb(encoded, stream), stream));
}

TEST_F(IMAGE_colors, rejects_images_and_outputs_of_the_wrong_kind)
{
    const Array<Vec3, 2> pixels = Zeros<Vec3, 2>({2, 2}, GetStream());
    const Array<Vec3ub, 2> small = Zeros<Vec3ub, 2>({2, 1}, GetStream());
    const Array<Vec4ub, 2> rgba = Zeros<Vec4ub, 2>({2, 2}, GetStream());

    EXPECT_THROW(image::PackRgb8(Zeros<Vec2>({2}, GetStream()), GetStream()), ArgumentError);
    EXPECT_THROW(image::PackRgb8(Zeros<Vec3i>({2}, GetStream()), GetStream()), ArgumentError);
    EXPECT_THROW(image::PackRgb8(pixels, small, GetStream()), ArgumentError);
    EXPECT_THROW(image::PackRgb8(pixels, rgba, GetStream()), ArgumentError);
    EXPECT_THROW(image::EncodeSrgb(rgba, GetStream()), ArgumentError);
}

TEST_F(IMAGE_colors, spreads_finite_values_over_the_range_it_measures)
{
    EXPECT_EQ(
        ListReds({-2.0f, 0.0f, 2.0f, infinity, not_a_number, -infinity}, {}),
        (std::vector<int>{0, 128, 255, 0, 0, 0})
    );
    EXPECT_EQ(ListReds({3.0f, 3.0f}, {}), (std::vector<int>{0, 0}));
    EXPECT_EQ(ListReds({not_a_number, infinity}, {}), (std::vector<int>{0, 0}));
}

TEST_F(IMAGE_colors, holds_fixed_ends_and_measures_the_other)
{
    image::ScalarColors colors;
    colors.low = 0.0f;
    EXPECT_EQ(ListReds({-5.0f, 1.0f, 2.0f}, colors), (std::vector<int>{0, 128, 255}));

    colors.high = 4.0f;
    EXPECT_EQ(ListReds({1.0f, 2.0f, 9.0f}, colors), (std::vector<int>{64, 128, 255}));
}

TEST_F(IMAGE_colors, reverses_and_spreads_by_logarithm)
{
    image::ScalarColors colors;
    colors.scale = image::Scale::Log;
    EXPECT_EQ(ListReds({0.0f, 1.0f, 10.0f, 100.0f}, colors), (std::vector<int>{0, 0, 128, 255}));

    colors.is_reversed = true;
    EXPECT_EQ(ListReds({0.0f, 1.0f, 100.0f}, colors), (std::vector<int>{0, 255, 0}));
}

TEST_F(IMAGE_colors, measures_the_ends_of_images_larger_than_its_thread_count)
{
    constexpr int32_t count = 40000;
    std::vector<float> values(count, 0.0f);
    values.front() = 1.0f;
    values[count - 2] = -1.0f;

    const std::vector<int> reds = ListReds(values, {});

    EXPECT_EQ(reds.front(), 255);
    EXPECT_EQ(reds[count / 2], 128);
    EXPECT_EQ(reds[count - 2], 0);
}

TEST_F(IMAGE_colors, measures_the_range_of_the_values_it_can_show)
{
    const Array<float> values(std::vector<float>{-2.0f, 0.0f, 3.0f, infinity, 8.0f}, GetStream());
    const Array<float> nothing(std::vector<float>{not_a_number}, GetStream());

    EXPECT_EQ(
        image::MeasureRange(values, GetStream()).List(GetStream()),
        (std::vector<float>{-2.0f, 8.0f})
    );
    EXPECT_EQ(
        image::MeasureRange(values, GetStream(), image::Scale::Log).List(GetStream()),
        (std::vector<float>{3.0f, 8.0f})
    );
    EXPECT_EQ(
        image::MeasureRange(nothing, GetStream()).List(GetStream()),
        (std::vector<float>{infinity, -infinity})
    );
}

TEST_F(IMAGE_colors, maps_the_ends_of_each_colormap)
{
    const Array<float> ends(std::vector<float>{0.0f, 1.0f}, GetStream());
    image::ScalarColors colors;

    colors.colormap = image::Colormap::Viridis;
    EXPECT_EQ(
        ListBytes(image::ColorizeScalars(ends, GetStream(), colors)),
        (std::vector<uint8_t>{71, 1, 85, 255, 252, 231, 33, 255})
    );

    colors.colormap = image::Colormap::Turbo;
    EXPECT_EQ(
        ListBytes(image::ColorizeScalars(ends, GetStream(), colors)),
        (std::vector<uint8_t>{35, 23, 27, 255, 144, 13, 0, 255})
    );
}

TEST_F(IMAGE_colors, takes_other_scalar_types)
{
    const Array<int32_t> integers(std::vector<int32_t>{0, 5, 10}, GetStream());
    const Array<Half> halves(std::vector<Half>{Half(0.0f), Half(1.0f)}, GetStream());

    EXPECT_EQ(
        ListReds(image::ColorizeScalars(integers, GetStream())), (std::vector<int>{0, 128, 255})
    );
    EXPECT_EQ(ListReds(image::ColorizeScalars(halves, GetStream())), (std::vector<int>{0, 255}));
}

TEST_F(IMAGE_colors, shows_directions_and_blacks_out_missing_ones)
{
    const Array<Vec3> directions(
        std::vector<Vec3>{{1.0f, 0.0f, -1.0f}, {0.0f, 0.0f, 0.0f}, {not_a_number, 0.0f, 1.0f}},
        GetStream()
    );

    EXPECT_EQ(
        ListBytes(image::ColorizeDirections(directions, GetStream())),
        (std::vector<uint8_t>{255, 128, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255})
    );
}

TEST_F(IMAGE_colors, gives_every_id_one_bright_color_of_its_own)
{
    constexpr int32_t id_count = 64;
    std::vector<int32_t> ids = {-1, 7, 7};
    for (int32_t id = 0; id < id_count; ++id)
        ids.push_back(id);

    const std::vector<uint8_t> bytes =
        ListBytes(image::ColorizeIds(Array<int32_t>(ids, GetStream()), GetStream(), -1));

    EXPECT_EQ(
        std::vector<uint8_t>(bytes.begin(), bytes.begin() + 4), (std::vector<uint8_t>{0, 0, 0, 255})
    );
    std::set<std::vector<uint8_t>> colors;
    for (size_t texel = 4; texel < bytes.size(); texel += 4)
    {
        EXPECT_GE(bytes[texel], 128);
        colors.insert({bytes.begin() + texel, bytes.begin() + texel + 4});
    }
    EXPECT_EQ(colors.size(), static_cast<size_t>(id_count));
}

TEST_F(IMAGE_colors, colors_an_id_alike_in_every_integer_type)
{
    const Array<uint8_t> bytes(std::vector<uint8_t>{9}, GetStream());
    const Array<int64_t> longs(std::vector<int64_t>{9, int64_t{9} << 32}, GetStream());

    const std::vector<uint8_t> small = ListBytes(image::ColorizeIds(bytes, GetStream()));
    const std::vector<uint8_t> large = ListBytes(image::ColorizeIds(longs, GetStream()));

    EXPECT_EQ(small, std::vector<uint8_t>(large.begin(), large.begin() + 4));
    EXPECT_NE(small, std::vector<uint8_t>(large.begin() + 4, large.end()));
}

TEST_F(IMAGE_colors, colors_one_world_with_fixed_ends_like_the_same_world_in_a_batch)
{
    Array<float, 3> worlds = Empty<float, 3>({2, 1, 3}, GetDevice());
    worlds.Assign({0.0f, 0.5f, 1.0f, 0.2f, 0.3f, 0.4f}, GetStream());
    const AnyArray second = static_cast<const AnyArray&>(worlds)[{ArrayIndex{1}}];
    image::ScalarColors colors;
    colors.colormap = image::Colormap::Turbo;
    colors.low = 0.0f;
    colors.high = 1.0f;

    const std::vector<uint8_t> batch =
        ListBytes(image::ColorizeScalars(worlds, GetStream(), colors));
    const std::vector<uint8_t> alone =
        ListBytes(image::ColorizeScalars(second, GetStream(), colors));

    EXPECT_EQ(alone, std::vector<uint8_t>(batch.begin() + 12, batch.end()));
}

TEST_F(IMAGE_colors, replays_captured_coloring_like_eager_coloring)
{
    const Stream stream(GetDevice());
    Array<Half> depth(std::vector<Half>{Half(1.0f), Half(2.0f), Half(3.0f)}, stream);
    Array<int32_t> ids(std::vector<int32_t>{1, 2, 3}, stream);
    Array<Vec3> normals(std::vector<Vec3>{{1.0f, 0.0f, 0.0f}}, stream);
    const Array<Vec4ub> scalar_colors = Zeros<Vec4ub>({3}, stream);
    const Array<Vec4ub> id_colors = Zeros<Vec4ub>({3}, stream);
    const Array<Vec4ub> normal_colors = Zeros<Vec4ub>({1}, stream);
    CaptureBegin(stream);
    image::ColorizeScalars(depth, scalar_colors, stream);
    image::ColorizeIds(ids, id_colors, stream);
    image::ColorizeDirections(normals, normal_colors, stream);
    const Graph graph = CaptureEnd(stream);

    depth.Assign({Half(9.0f), Half(5.0f), Half(4.0f)}, stream);
    ids.Assign({7, 8, 9}, stream);
    normals.Assign({{0.0f, -1.0f, 0.0f}}, stream);
    CaptureLaunch(graph, stream);

    EXPECT_EQ(
        ListBytes(scalar_colors, stream), ListBytes(image::ColorizeScalars(depth, stream), stream)
    );
    EXPECT_EQ(ListBytes(id_colors, stream), ListBytes(image::ColorizeIds(ids, stream), stream));
    EXPECT_EQ(
        ListBytes(normal_colors, stream),
        ListBytes(image::ColorizeDirections(normals, stream), stream)
    );
}

TEST_F(IMAGE_colors, rejects_ranges_and_values_that_have_no_colors)
{
    const Array<float> values = Zeros<float>({2}, GetStream());
    image::ScalarColors backwards;
    backwards.low = 2.0f;
    backwards.high = 1.0f;
    image::ScalarColors from_zero;
    from_zero.scale = image::Scale::Log;
    from_zero.low = 0.0f;

    EXPECT_THROW(image::ColorizeScalars(values, GetStream(), backwards), ArgumentError);
    EXPECT_THROW(image::ColorizeScalars(values, GetStream(), from_zero), ArgumentError);
    EXPECT_THROW(image::ColorizeScalars(Zeros<Vec3>({2}, GetStream()), GetStream()), ArgumentError);
    EXPECT_THROW(image::ColorizeIds(values, GetStream()), ArgumentError);
}

TEST(IMAGE_colors_host, converts_a_color_between_linear_and_srgb)
{
    const Vec3 encoded = image::LinearToSrgb({0.0f, 0.002f, 0.18f});
    EXPECT_EQ(encoded.x, 0.0f);
    EXPECT_NEAR(encoded.y, 0.02584f, 1e-6f);
    EXPECT_NEAR(encoded.z, 0.4613561f, 1e-6f);

    const Vec3 linear = image::SrgbToLinear(encoded);
    EXPECT_NEAR(linear.y, 0.002f, 1e-6f);
    EXPECT_NEAR(linear.z, 0.18f, 1e-6f);
}

TEST_F(IMAGE_colors, decodes_srgb_like_a_single_color_and_back_to_the_same_codes)
{
    std::vector<Vec4ub> codes;
    for (int code = 0; code < 256; ++code)
        codes.push_back(
            {static_cast<uint8_t>(code), static_cast<uint8_t>(255 - code), uint8_t{0}, uint8_t{51}}
        );
    const Array<Vec4ub> pixels(codes, GetStream());

    const AnyArray linear = image::DecodeSrgb(pixels, GetStream());

    const std::vector<Vec4> colors = Array<Vec4>(linear).List(GetStream());
    for (int code = 0; code < 256; ++code)
    {
        const Vec3 expected = image::SrgbToLinear({code / 255.0f, 1.0f - code / 255.0f, 0.0f});
        EXPECT_NEAR(colors[code].x, expected.x, 1e-5f) << code;
        EXPECT_NEAR(colors[code].y, expected.y, 1e-5f) << code;
        EXPECT_NEAR(colors[code].w, 0.2f, 1e-6f);
    }
    EXPECT_EQ(ListBytes(image::EncodeSrgb(linear, GetStream())), ListBytes(pixels));
}
