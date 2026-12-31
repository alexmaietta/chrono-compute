// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <cstdint>
#include <random>
#include <set>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "support/DeviceTest.h"
#include "utest_NOISE_noise_kernels.h"

using namespace chrono_compute;

namespace {

constexpr uint32_t seed = 3u;

struct PixelSamples {
    int32_t sample_count;
    int32_t side;
    std::vector<Vec4> values;

    const Vec4& At(int32_t sample, int32_t x, int32_t y) const
    {
        return values[static_cast<size_t>((sample * side + y) * side + x)];
    }
};

float Component(const Vec4& value, int32_t dimension)
{
    const float components[] = {value.x, value.y, value.z, value.w};
    return components[dimension];
}

int32_t FindStratum(float value, int32_t strata)
{
    return static_cast<int32_t>(value * static_cast<float>(strata));
}

class NOISE_noise : public DeviceTest {
  protected:
    static PixelSamples SamplePixels(
        int32_t sample_count,
        int32_t side,
        uint32_t sampler_seed = seed
    )
    {
        const auto samples = Zeros<Vec4, 3>({sample_count, side, side}, GetStream());
        Launch(
            noise_test::SamplePixels,
            {static_cast<uint32_t>(side),
             static_cast<uint32_t>(side),
             static_cast<uint32_t>(sample_count)},
            {sampler_seed, samples},
            GetStream()
        );
        return {sample_count, side, samples.List(GetStream())};
    }
};

struct NoiseValues {
    Vec4 noise;
    Vec4 periodic;
    Vec4 curl;
    Vec4 flat_curl;
};

std::vector<Vec4> DrawNoisePoints(int32_t count)
{
    constexpr float steps_per_cell = 256.0f;
    std::mt19937 generator(5);
    std::uniform_int_distribution<int32_t> step(-2048, 2048);
    const auto draw = [&] { return static_cast<float>(step(generator)) / steps_per_cell; };

    std::vector<Vec4> points;
    for (int32_t i = 0; i < count; ++i)
        points.push_back({draw(), draw(), draw(), draw()});
    return points;
}

std::vector<Vec4> MovePoints(std::vector<Vec4> points, const Vec4& offset)
{
    for (Vec4& point : points)
        point = {point.x + offset.x, point.y + offset.y, point.z + offset.z, point.w + offset.w};
    return points;
}

std::vector<NoiseValues> EvaluateNoise(const std::vector<Vec4>& points, const Stream& stream)
{
    const int32_t count = static_cast<int32_t>(points.size());
    const Array<Vec4> values = Zeros<Vec4>({4 * count}, stream);
    Launch(
        noise_test::EvaluateNoise,
        {static_cast<uint32_t>(count), 1, 1},
        {Array<Vec4>(points, stream), values},
        stream
    );

    const std::vector<Vec4> found = values.List(stream);
    std::vector<NoiseValues> rows;
    for (size_t row = 0; row < found.size(); row += 4)
        rows.push_back({found[row], found[row + 1], found[row + 2], found[row + 3]});
    return rows;
}

}  // namespace

TEST_F(NOISE_noise, vanishes_on_the_lattice_and_varies_between)
{
    const std::vector<NoiseValues> found =
        EvaluateNoise({{-3.0f, 2.0f, 0.0f, 5.0f}, {-2.7f, 2.4f, 0.3f, 5.2f}}, GetStream());

    EXPECT_EQ(found[0].noise, (Vec4{0.0f, 0.0f, 0.0f, 0.0f}));
    EXPECT_NE(found[1].noise.x, 0.0f);
    EXPECT_NE(found[1].noise.y, 0.0f);
    EXPECT_NE(found[1].noise.z, 0.0f);
    EXPECT_NE(found[1].noise.w, 0.0f);
}

TEST_F(NOISE_noise, periodic_noise_repeats_across_negative_cells)
{
    const std::vector<Vec4> points = DrawNoisePoints(64);

    const std::vector<NoiseValues> found = EvaluateNoise(points, GetStream());
    const std::vector<NoiseValues> moved =
        EvaluateNoise(MovePoints(points, {3.0f, -8.0f, 15.0f, 2.0f}), GetStream());

    for (size_t row = 0; row < points.size(); ++row)
        EXPECT_EQ(found[row].periodic, moved[row].periodic) << "point " << row;
}

TEST_F(NOISE_noise, curl_noise_has_no_divergence)
{
    constexpr float step = 1.0f / 64.0f;
    constexpr float tolerance = 0.02f;
    const std::vector<Vec4> points = DrawNoisePoints(32);
    const auto differentiate = [&](const Vec4& direction) {
        const Vec4 back = {-direction.x, -direction.y, -direction.z, 0.0f};
        const std::vector<NoiseValues> after =
            EvaluateNoise(MovePoints(points, direction), GetStream());
        const std::vector<NoiseValues> before =
            EvaluateNoise(MovePoints(points, back), GetStream());

        std::vector<NoiseValues> slopes = after;
        for (size_t row = 0; row < slopes.size(); ++row)
        {
            const Vec4& a = after[row].curl;
            const Vec4& b = before[row].curl;
            slopes[row].curl = {
                (a.x - b.x) / (2.0f * step),
                (a.y - b.y) / (2.0f * step),
                (a.z - b.z) / (2.0f * step),
                0.0f
            };
            const Vec4& c = after[row].flat_curl;
            const Vec4& d = before[row].flat_curl;
            slopes[row].flat_curl = {
                (c.x - d.x) / (2.0f * step), (c.y - d.y) / (2.0f * step), 0.0f, 0.0f
            };
        }
        return slopes;
    };

    const std::vector<NoiseValues> along_x = differentiate({step, 0.0f, 0.0f, 0.0f});
    const std::vector<NoiseValues> along_y = differentiate({0.0f, step, 0.0f, 0.0f});
    const std::vector<NoiseValues> along_z = differentiate({0.0f, 0.0f, step, 0.0f});
    for (size_t row = 0; row < points.size(); ++row)
    {
        const float divergence = along_x[row].curl.x + along_y[row].curl.y + along_z[row].curl.z;
        EXPECT_NEAR(divergence, 0.0f, tolerance) << "point " << row;
        EXPECT_NEAR(along_x[row].flat_curl.x + along_y[row].flat_curl.y, 0.0f, tolerance)
            << "point " << row;
    }
}

TEST_F(NOISE_noise, sobol_bits_match_the_first_two_sobol_dimensions)
{
    const std::vector<uint32_t> indices = {
        0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 0x12345678u, 0xFFFFFFFFu
    };
    const int32_t count = static_cast<int32_t>(indices.size());
    const auto bits = Zeros<uint32_t, 2>({count, 2}, GetStream());
    Launch(
        noise_test::FindSobol,
        {static_cast<uint32_t>(count), 1, 1},
        {Array<uint32_t>(indices, GetStream()), bits},
        GetStream()
    );

    const std::vector<uint32_t> expected = {0x00000000u, 0x00000000u, 0x80000000u, 0x80000000u,
                                            0x40000000u, 0xC0000000u, 0xC0000000u, 0x40000000u,
                                            0x20000000u, 0xA0000000u, 0xA0000000u, 0x20000000u,
                                            0x60000000u, 0x60000000u, 0xE0000000u, 0xE0000000u,
                                            0x1E6A2C48u, 0xF00AAC48u, 0xFFFFFFFFu, 0x00000001u};
    EXPECT_EQ(bits.List(GetStream()), expected);
}

TEST_F(NOISE_noise, low_discrepancy_points_keep_their_values)
{
    const Array<Vec2> points = Zeros<Vec2>({4}, GetStream());
    Launch(noise_test::SampleSequences, {1, 1, 1}, {points}, GetStream());
    const std::vector<Vec2> found = points.List(GetStream());

    const float scale = 1.0f / 16777216.0f;
    EXPECT_EQ(found[0].x, 9050250.0f * scale) << "owen sobol";
    EXPECT_EQ(found[0].y, 2414789.0f * scale) << "owen sobol";
    EXPECT_EQ(found[1].x, 12828412.0f * scale) << "r2";
    EXPECT_EQ(found[1].y, 3515176.0f * scale) << "r2";
    EXPECT_EQ(found[2].x, 0.375f) << "hammersley";
    EXPECT_EQ(found[2].y, 0.75f) << "hammersley";
    EXPECT_FLOAT_EQ(found[3].x, 7.0f / 9.0f) << "radical inverse";
    EXPECT_LT(found[3].y, 1.0f) << "radical inverse";
}

TEST_F(NOISE_noise, pixel_samples_stay_inside_the_unit_square)
{
    const PixelSamples samples = SamplePixels(4, 16);

    for (const Vec4& value : samples.values)
    {
        for (int32_t dimension = 0; dimension < 4; ++dimension)
        {
            ASSERT_GE(Component(value, dimension), 0.0f);
            ASSERT_LT(Component(value, dimension), 1.0f);
        }
    }
}

TEST_F(NOISE_noise, each_pixel_spreads_its_samples_over_every_stratum)
{
    constexpr int32_t sample_count = 64;
    constexpr int32_t cells_per_side = 8;
    const PixelSamples samples = SamplePixels(sample_count, 4);

    for (int32_t y = 0; y < samples.side; ++y)
    {
        for (int32_t x = 0; x < samples.side; ++x)
        {
            for (int32_t pair = 0; pair < 2; ++pair)
            {
                std::set<int32_t> cells;
                for (int32_t sample = 0; sample < sample_count; ++sample)
                {
                    const Vec4& value = samples.At(sample, x, y);
                    const int32_t column = FindStratum(Component(value, 2 * pair), cells_per_side);
                    const int32_t row = FindStratum(Component(value, 2 * pair + 1), cells_per_side);
                    cells.insert(row * cells_per_side + column);
                }
                EXPECT_EQ(cells.size(), static_cast<size_t>(sample_count))
                    << "pixel " << x << ", " << y << ", pair " << pair;
            }
        }
    }
}

TEST_F(NOISE_noise, neighboring_pixels_share_out_the_strata_of_one_sample)
{
    constexpr int32_t block_side = 4;
    constexpr int32_t strata = block_side * block_side;
    const PixelSamples samples = SamplePixels(1, 32);

    for (int32_t block_y = 0; block_y < samples.side; block_y += block_side)
    {
        for (int32_t block_x = 0; block_x < samples.side; block_x += block_side)
        {
            for (int32_t dimension = 0; dimension < 4; ++dimension)
            {
                std::set<int32_t> found;
                for (int32_t y = block_y; y < block_y + block_side; ++y)
                {
                    for (int32_t x = block_x; x < block_x + block_side; ++x)
                        found.insert(
                            FindStratum(Component(samples.At(0, x, y), dimension), strata)
                        );
                }
                EXPECT_EQ(found.size(), static_cast<size_t>(strata))
                    << "block " << block_x << ", " << block_y << ", dimension " << dimension;
            }
        }
    }
}

TEST_F(NOISE_noise, pixel_samples_repeat_for_a_seed_and_change_with_another)
{
    const std::vector<Vec4> first = SamplePixels(2, 8).values;
    const std::vector<Vec4> again = SamplePixels(2, 8).values;
    const std::vector<Vec4> other = SamplePixels(2, 8, seed + 1u).values;

    const auto same_bits = [](const Vec4& a, const Vec4& b) {
        return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
    };
    EXPECT_TRUE(std::equal(first.begin(), first.end(), again.begin(), same_bits));
    EXPECT_FALSE(std::equal(first.begin(), first.end(), other.begin(), same_bits));
}
