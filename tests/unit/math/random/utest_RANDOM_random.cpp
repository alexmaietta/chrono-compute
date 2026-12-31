// SPDX-License-Identifier: BSD-3-Clause

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include "RandomTestTypes.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "support/DeviceTest.h"
#include "utest_RANDOM_random_kernels.h"

using namespace chrono_compute;

namespace {

constexpr uint32_t key_low = 0x89ABCDEFu;
constexpr uint32_t key_high = 0x01234567u;
constexpr uint32_t known_stream = 7u;
constexpr int32_t moment_sample_count = 20000;

struct DrawRequest {
    DrawKind kind = DrawKind::Bits;
    float parameter = 0.0f;
    Vec2 float_bounds = {0.0f, 0.0f};
    Vec2i int_bounds = {0, 0};
};

struct Moments {
    double mean;
    double variance;
};

float ToFloat(uint32_t bits)
{
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

Moments MeasureMoments(const std::vector<double>& values)
{
    double sum = 0.0;
    double sum_of_squares = 0.0;
    for (const double value : values)
    {
        sum += value;
        sum_of_squares += value * value;
    }
    const double count = static_cast<double>(values.size());
    const double mean = sum / count;
    return {mean, sum_of_squares / count - mean * mean};
}

class RANDOM_random : public DeviceTest {
  protected:
    static std::vector<uint32_t> Draw(
        const DrawRequest& request,
        int32_t stream_count,
        int32_t draw_count,
        uint32_t first_stream = known_stream
    )
    {
        const auto words = Zeros<uint32_t, 2>({stream_count, draw_count}, GetStream());
        Launch(
            random_test::DrawStreams,
            {static_cast<uint32_t>(stream_count), 1, 1},
            {key_low,
             key_high,
             first_stream,
             static_cast<int32_t>(request.kind),
             request.parameter,
             request.float_bounds,
             request.int_bounds,
             words},
            GetStream()
        );
        return words.List(GetStream());
    }

    static std::vector<uint32_t> DrawKnownStream(const DrawRequest& request, int32_t draw_count)
    {
        return Draw(request, 1, draw_count);
    }

    static std::vector<double> DrawManyStreams(const DrawRequest& request)
    {
        std::vector<double> values;
        for (const uint32_t word : Draw(request, moment_sample_count, 1, 0u))
        {
            const bool is_count =
                request.kind == DrawKind::Poisson || request.kind == DrawKind::Bernoulli;
            values.push_back(
                is_count ? static_cast<double>(word) : static_cast<double>(ToFloat(word))
            );
        }
        return values;
    }
};

}  // namespace

TEST_F(RANDOM_random, joins_two_words_into_one_of_64_bits)
{
    constexpr uint32_t seed = 7;
    const Array<uint64_t> joined = Zeros<uint64_t>({3}, GetStream());

    Launch(random_test::JoinWords, 1, {seed, joined}, GetStream());

    const std::vector<uint64_t> words = joined.List(GetStream());
    EXPECT_EQ(words[0], words[1]);
    EXPECT_NE(words[0], words[2]);
    EXPECT_NE(words[0] >> 32, 0u);
}

TEST_F(RANDOM_random, philox_matches_the_random123_known_answers)
{
    auto inputs = Zeros<uint32_t, 2>({3, 6}, GetStream());
    inputs.Assign(
        {0x00000000u,
         0x00000000u,
         0x00000000u,
         0x00000000u,
         0x00000000u,
         0x00000000u,
         0xFFFFFFFFu,
         0xFFFFFFFFu,
         0xFFFFFFFFu,
         0xFFFFFFFFu,
         0xFFFFFFFFu,
         0xFFFFFFFFu,
         0x243F6A88u,
         0x85A308D3u,
         0x13198A2Eu,
         0x03707344u,
         0xA4093822u,
         0x299F31D0u},
        GetStream()
    );
    const auto blocks = Zeros<uint32_t, 2>({3, 4}, GetStream());
    Launch(random_test::ApplyPhilox, {3, 1, 1}, {inputs, blocks}, GetStream());

    const std::vector<uint32_t> expected = {
        0x6627E8D5u,
        0xE169C58Du,
        0xBC57AC4Cu,
        0x9B00DBD8u,
        0x408F276Du,
        0x41C83B0Eu,
        0xA20BC7C6u,
        0x6D5451FDu,
        0xD16CFE09u,
        0x94FDCCEBu,
        0x5001E420u,
        0x24126EA1u
    };
    EXPECT_EQ(blocks.List(GetStream()), expected);
}

TEST_F(RANDOM_random, streams_keep_their_bits)
{
    const std::vector<uint32_t> expected = {
        0x8E94991Cu, 0xB890A831u, 0xDEF850DEu, 0x552B7A90u, 0x8B5B80EDu
    };
    EXPECT_EQ(DrawKnownStream({DrawKind::Bits}, 5), expected);
}

TEST_F(RANDOM_random, seeds_and_offsets_name_a_key_and_stream)
{
    constexpr int32_t offset_count = 3;
    constexpr int32_t draw_count = 6;
    const auto seeded = Zeros<uint32_t, 2>({offset_count, draw_count}, GetStream());
    Launch(random_test::DrawSeededBits, {offset_count, 1, 1}, {key_low, seeded}, GetStream());

    const auto words = Zeros<uint32_t, 2>({offset_count, draw_count}, GetStream());
    Launch(
        random_test::DrawStreams,
        {offset_count, 1, 1},
        {key_low, 0u, 0u, static_cast<int32_t>(DrawKind::Bits), 0.0f, Vec2{}, Vec2i{}, words},
        GetStream()
    );

    const std::vector<uint32_t> seeded_words = seeded.List(GetStream());
    EXPECT_EQ(seeded_words, words.List(GetStream()));
    EXPECT_NE(seeded_words[0], seeded_words[draw_count]);
}

TEST_F(RANDOM_random, uniform_draws_keep_their_values)
{
    const std::vector<uint32_t> units = DrawKnownStream({DrawKind::Unit}, 2);
    EXPECT_EQ(units, (std::vector<uint32_t>{0x3F0E9499u, 0x3F3890A9u}));

    const std::vector<uint32_t> ranges =
        DrawKnownStream({DrawKind::FloatRange, 0.0f, {-3.0f, 5.0f}}, 3);
    const uint32_t expected_ranges[] = {0x3FBA5264u, 0x40312152u, 0x407DF0A2u};
    for (size_t i = 0; i < std::size(expected_ranges); ++i)
        EXPECT_FLOAT_EQ(ToFloat(ranges[i]), ToFloat(expected_ranges[i])) << "draw " << i;

    const Vec2i below_three_billion = {0, static_cast<int32_t>(3000000000u)};
    const std::vector<uint32_t> counts =
        DrawKnownStream({DrawKind::UintRange, 0.0f, {}, below_three_billion}, 5);
    EXPECT_EQ(
        counts,
        (std::vector<uint32_t>{1670864780u, 2162871871u, 998084049u, 1721859563u, 2702993949u})
    );

    const std::vector<uint32_t> integers =
        DrawKnownStream({DrawKind::IntRange, 0.0f, {}, {-10, 10}}, 8);
    std::vector<int32_t> signed_integers(integers.begin(), integers.end());
    EXPECT_EQ(signed_integers, (std::vector<int32_t>{1, 4, 7, -4, 0, 1, 8, 5}));
}

TEST_F(RANDOM_random, floats_stay_inside_their_range)
{
    for (const uint32_t word : Draw({DrawKind::Unit}, 64, 16))
    {
        ASSERT_GT(ToFloat(word), 0.0f);
        ASSERT_LT(ToFloat(word), 1.0f);
    }
    for (const uint32_t word : Draw({DrawKind::FloatRange, 0.0f, {1.0f, 1.0000001f}}, 64, 16))
        ASSERT_EQ(ToFloat(word), 1.0f);
}

TEST_F(RANDOM_random, integers_cover_the_whole_signed_range)
{
    const Vec2i whole_range = {INT32_MIN, INT32_MAX};
    int negative_count = 0;
    for (const uint32_t word : DrawKnownStream({DrawKind::IntRange, 0.0f, {}, whole_range}, 100))
        negative_count += static_cast<int32_t>(word) < 0 ? 1 : 0;
    EXPECT_GT(negative_count, 20);
    EXPECT_LT(negative_count, 80);
}

TEST_F(RANDOM_random, empty_ranges_and_extreme_parameters_have_fixed_results)
{
    const Array<uint32_t> edge_cases = Zeros<uint32_t>({10}, GetStream());
    Launch(random_test::DrawEdgeCases, {1, 1, 1}, {edge_cases}, GetStream());
    const std::vector<uint32_t> words = edge_cases.List(GetStream());

    EXPECT_EQ(ToFloat(words[0]), 2.0f) << "float range";
    EXPECT_EQ(static_cast<int32_t>(words[1]), 4) << "int range";
    EXPECT_EQ(words[2], 5u) << "uint range";
    EXPECT_EQ(words[3], 0u) << "poisson of zero";
    EXPECT_EQ(words[4], 0u) << "poisson of nan";
    EXPECT_EQ(words[5], 0u) << "poisson of a negative mean";
    EXPECT_EQ(words[6], 0u) << "poisson of a tiny mean";
    EXPECT_EQ(words[7], 0xFFFFFFFFu) << "poisson of infinity";
    EXPECT_EQ(words[8], 0u) << "bernoulli of zero";
    EXPECT_EQ(words[9], 1u) << "bernoulli of one";
}

TEST_F(RANDOM_random, distributions_have_the_right_moments)
{
    const Moments uniform = MeasureMoments(DrawManyStreams({DrawKind::Unit}));
    EXPECT_NEAR(uniform.mean, 0.5, 0.01);
    EXPECT_NEAR(uniform.variance, 1.0 / 12.0, 0.003);

    const Moments normal = MeasureMoments(DrawManyStreams({DrawKind::Normal}));
    EXPECT_NEAR(normal.mean, 0.0, 0.03);
    EXPECT_NEAR(normal.variance, 1.0, 0.05);

    const Moments exponential = MeasureMoments(DrawManyStreams({DrawKind::Exponential, 2.0f}));
    EXPECT_NEAR(exponential.mean, 0.5, 0.02);
    EXPECT_NEAR(exponential.variance, 0.25, 0.03);

    const Moments bernoulli = MeasureMoments(DrawManyStreams({DrawKind::Bernoulli, 0.3f}));
    EXPECT_NEAR(bernoulli.mean, 0.3, 0.015);
}

TEST_F(RANDOM_random, poisson_counts_keep_their_values)
{
    const std::vector<uint32_t> small = DrawKnownStream({DrawKind::Poisson, 3.0f}, 12);
    EXPECT_EQ(small, (std::vector<uint32_t>{3u, 2u, 1u, 4u, 3u, 3u, 1u, 2u, 3u, 4u, 1u, 2u}));

    const std::vector<uint32_t> medium = DrawKnownStream({DrawKind::Poisson, 12.0f}, 12);
    EXPECT_EQ(
        medium, (std::vector<uint32_t>{11u, 7u, 11u, 7u, 18u, 8u, 12u, 15u, 16u, 18u, 9u, 10u})
    );

    const std::vector<uint32_t> large = DrawKnownStream({DrawKind::Poisson, 40.0f}, 12);
    EXPECT_EQ(
        large, (std::vector<uint32_t>{39u, 32u, 39u, 30u, 51u, 32u, 40u, 45u, 48u, 51u, 35u, 36u})
    );
}

TEST_F(RANDOM_random, poisson_has_equal_mean_and_variance)
{
    for (const float rate : {3.0f, 12.0f, 40.0f})
    {
        const Moments counts = MeasureMoments(DrawManyStreams({DrawKind::Poisson, rate}));
        EXPECT_NEAR(counts.mean, rate, 0.04 * std::sqrt(rate)) << "rate " << rate;
        EXPECT_NEAR(counts.variance, rate, 0.06 * rate) << "rate " << rate;
    }
}

TEST_F(RANDOM_random, poisson_stays_near_its_mean_up_to_the_largest_count)
{
    constexpr double ten_deviations = 655360.0;
    constexpr float largest_mean = 4294967040.0f;

    for (const uint32_t count : DrawKnownStream({DrawKind::Poisson, 2.2e9f}, 100))
        ASSERT_NEAR(static_cast<double>(count), 2.2e9, ten_deviations);

    int largest_count = 0;
    for (const uint32_t count : DrawKnownStream({DrawKind::Poisson, largest_mean}, 100))
    {
        ASSERT_NEAR(static_cast<double>(count), largest_mean, ten_deviations);
        largest_count += count == 0xFFFFFFFFu ? 1 : 0;
    }
    EXPECT_NEAR(largest_count, 50, 25);
}

TEST_F(RANDOM_random, hashes_keep_their_values)
{
    const Array<uint32_t> words = Zeros<uint32_t>({9}, GetStream());
    Launch(random_test::HashKnownValues, {1, 1, 1}, {words}, GetStream());

    const std::vector<uint32_t> expected = {
        0xA8BEEA3Cu,
        0x7DEDA5D8u,
        0xFA9F79A6u,
        0x48F2F44Cu,
        0x596F5AB1u,
        0x3622CD16u,
        0xF11471D8u,
        0xE1109B3Fu,
        0x02B94C2Fu
    };
    EXPECT_EQ(words.List(GetStream()), expected);
}

TEST_F(RANDOM_random, cdf_samples_skip_empty_bins_and_stay_in_range)
{
    const std::vector<float> levels = {0.0f, 0.05f, 0.1f, 0.5f, 0.6f, 0.99f, 1.0f, 1.5f};
    const int32_t count = static_cast<int32_t>(levels.size());
    const Array<int32_t> samples = Zeros<int32_t>({count}, GetStream());
    Launch(
        random_test::InvertCdf,
        {static_cast<uint32_t>(count), 1, 1},
        {Array<float>({0.1f, 0.1f, 0.6f, 1.0f}, GetStream()),
         Array<float>(levels, GetStream()),
         samples},
        GetStream()
    );

    EXPECT_EQ(samples.List(GetStream()), (std::vector<int32_t>{0, 0, 2, 2, 3, 3, 3, 3}));
}

TEST_F(RANDOM_random, cdf_samples_skip_empty_bins_behind_a_total_below_one)
{
    const Array<int32_t> samples = Zeros<int32_t>({2}, GetStream());
    Launch(
        random_test::InvertCdf,
        {2, 1, 1},
        {Array<float>({0.5f, 0.9999999f, 0.9999999f}, GetStream()),
         Array<float>({0.75f, 0.99999994f}, GetStream()),
         samples},
        GetStream()
    );

    EXPECT_EQ(samples.List(GetStream()), (std::vector<int32_t>{1, 1}));
}

TEST_F(RANDOM_random, warped_points_land_on_their_shapes)
{
    constexpr int32_t point_count = 2000;
    constexpr float radius_tolerance = 1e-5f;
    const Array<WarpMeasures> measures = Zeros<WarpMeasures>({point_count}, GetStream());
    Launch(random_test::WarpPoints, {point_count, 1, 1}, {5u, measures}, GetStream());

    const std::vector<WarpMeasures> found = measures.List(GetStream());
    for (int32_t i = 0; i < point_count; ++i)
    {
        const WarpMeasures& point = found[static_cast<size_t>(i)];
        ASSERT_LE(point.disk_radius, 1.0f + radius_tolerance) << "point " << i;
        ASSERT_NEAR(point.unit_ring_radius, 1.0f, radius_tolerance) << "point " << i;
        ASSERT_NEAR(point.ring_radius, 1.5f, 0.5f + radius_tolerance) << "point " << i;
        ASSERT_NEAR(point.sphere_surface_radius, 1.0f, radius_tolerance) << "point " << i;
        ASSERT_LE(point.sphere_radius, 1.0f + radius_tolerance) << "point " << i;
        ASSERT_GT(point.hemisphere_surface_pdf, 0.0f) << "point " << i;
        ASSERT_GT(point.cosine_hemisphere_pdf, 0.0f) << "point " << i;
        ASSERT_GE(point.hemisphere_height, 0.0f) << "point " << i;
        ASSERT_EQ(point.square_pdf, 1.0f) << "point " << i;
        ASSERT_EQ(point.cube_pdf, 1.0f) << "point " << i;
        ASSERT_GE(point.smallest_triangle_weight, -1e-6f) << "point " << i;
    }
}

TEST_F(RANDOM_random, points_drawn_on_an_edge_have_a_density)
{
    constexpr int32_t point_count = 2000;
    const Array<WarpMeasures> measures = Zeros<WarpMeasures>({point_count}, GetStream());
    Launch(random_test::WarpPoints, {point_count, 1, 1}, {11u, measures}, GetStream());

    const std::vector<WarpMeasures> found = measures.List(GetStream());
    for (int32_t i = 0; i < point_count; ++i)
    {
        const WarpMeasures& point = found[static_cast<size_t>(i)];
        ASSERT_GT(point.edge_disk_pdf, 0.0f) << "point " << i;
        ASSERT_GT(point.inner_ring_pdf, 0.0f) << "point " << i;
        ASSERT_GT(point.outer_ring_pdf, 0.0f) << "point " << i;
        ASSERT_GT(point.edge_sphere_pdf, 0.0f) << "point " << i;
        ASSERT_GT(point.edge_hemisphere_pdf, 0.0f) << "point " << i;
    }
}

TEST_F(RANDOM_random, points_outside_a_shape_or_not_numbers_have_no_density)
{
    const Array<float> pdfs = Zeros<float>({8}, GetStream());
    Launch(random_test::EvaluatePdfs, {1, 1, 1}, {pdfs}, GetStream());
    const std::vector<float> found = pdfs.List(GetStream());

    const char* const shapes[] = {
        "disk", "sphere", "ring inside", "ring outside", "square", "cube y", "cube z"
    };
    for (size_t i = 0; i < std::size(shapes); ++i)
        EXPECT_EQ(found[i], 0.0f) << shapes[i];
    EXPECT_FLOAT_EQ(found[7], 0.5f) << "triangle";
}
