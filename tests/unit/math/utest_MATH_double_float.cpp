// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/types/DoubleFloat.h"
#include "support/DeviceTest.h"
#include "utest_MATH_math_kernels.h"

using namespace chrono_compute;

namespace {

const double pi = std::acos(-1.0);
const double relative_tolerance = std::ldexp(1.0, -44);
const double exponential_tolerance = std::ldexp(1.0, -42);

struct Point {
    double x;
    double y;
};

struct Evaluation {
    double root;
    double angle;
    double sine;
    double cosine;
};

Vec2 Split(double exact)
{
    const auto high = static_cast<float>(exact);
    return {high, static_cast<float>(exact - high)};
}

double Join(float high, float low)
{
    return static_cast<double>(high) + static_cast<double>(low);
}

class MATH_double_float : public DeviceTest {
  protected:
    static std::vector<Evaluation> Evaluate(const std::vector<Point>& points)
    {
        std::vector<Vec4> pairs;
        for (const Point& point : points)
        {
            const Vec2 x = Split(point.x);
            const Vec2 y = Split(point.y);
            pairs.push_back({x.x, x.y, y.x, y.y});
        }

        const auto count = static_cast<int32_t>(points.size());
        const Array<Vec4, 2> values = Zeros<Vec4, 2>({count, 2}, GetStream());
        Launch(
            math_test::EvaluateDoubleFloats,
            {static_cast<uint32_t>(count), 1, 1},
            {Array<Vec4>(pairs, GetStream()), values},
            GetStream()
        );
        const std::vector<Vec4> found = values.List(GetStream());

        std::vector<Evaluation> evaluations;
        for (size_t row = 0; row < points.size(); ++row)
        {
            const Vec4& first = found[2 * row];
            const Vec4& second = found[2 * row + 1];
            evaluations.push_back(
                {Join(first.x, first.y),
                 Join(first.z, first.w),
                 Join(second.x, second.y),
                 Join(second.z, second.w)}
            );
        }
        return evaluations;
    }
};

using HostFunction = double (*)(double);

constexpr HostFunction exponential_functions[] = {
    std::exp,
    std::expm1,
    std::log,
    std::log1p,
    std::sinh,
    std::cosh,
    std::tanh,
    std::asinh,
    std::atanh,
    std::atan,
    std::tan,
};
constexpr const char* exponential_names[] = {
    "exp",
    "expm1",
    "log",
    "log1p",
    "sinh",
    "cosh",
    "tanh",
    "asinh",
    "atanh",
    "atan",
    "tan",
};
constexpr int32_t exponential_count = static_cast<int32_t>(std::size(exponential_functions));
constexpr int32_t tan_column = exponential_count - 1;

std::vector<double> EvaluateExponentials(const std::vector<double>& inputs, const Stream& stream)
{
    std::vector<DoubleFloat> pairs;
    for (const double input : inputs)
        pairs.push_back(DoubleFloat::FromDouble(input));

    const int32_t count = static_cast<int32_t>(inputs.size());
    const Array<DoubleFloat, 2> values = Zeros<DoubleFloat, 2>({count, exponential_count}, stream);
    Launch(
        math_test::EvaluateDoubleFloatExponentials,
        {static_cast<uint32_t>(count), 1, 1},
        {Array<DoubleFloat>(pairs, stream), values},
        stream
    );

    std::vector<double> found;
    for (const DoubleFloat& value : values.List(stream))
        found.push_back(value.ToDouble());
    return found;
}

}  // namespace

TEST_F(MATH_double_float, splits_sums_and_products_without_rounding_error)
{
    constexpr int32_t pair_count = 64;
    constexpr int exponent_spread = 12;
    std::mt19937 generator(7);
    std::uniform_real_distribution<float> mantissa(-1.0f, 1.0f);
    std::uniform_int_distribution<int> exponent(-exponent_spread, exponent_spread);

    std::vector<Vec2> pairs;
    for (int32_t i = 0; i < pair_count; ++i)
        pairs.push_back(
            {std::ldexp(mantissa(generator), exponent(generator)),
             std::ldexp(mantissa(generator), exponent(generator))}
        );

    const Array<Vec2> pair_array(pairs, GetStream());
    const Array<Vec4> parts = Zeros<Vec4>({pair_count}, GetStream());
    Launch(math_test::SplitSumsAndProducts, {pair_count, 1, 1}, {pair_array, parts}, GetStream());
    const std::vector<Vec4> found = parts.List(GetStream());

    for (int32_t i = 0; i < pair_count; ++i)
    {
        const Vec2& pair = pairs[static_cast<size_t>(i)];
        const Vec4& part = found[static_cast<size_t>(i)];
        const Vec2 sum = Split(static_cast<double>(pair.x) + static_cast<double>(pair.y));
        const Vec2 product = Split(static_cast<double>(pair.x) * static_cast<double>(pair.y));
        EXPECT_EQ(part.x, sum.x) << "pair " << i;
        EXPECT_EQ(part.y, sum.y) << "pair " << i;
        EXPECT_EQ(part.z, product.x) << "pair " << i;
        EXPECT_EQ(part.w, product.y) << "pair " << i;
    }
}

TEST_F(MATH_double_float, square_roots_match_double)
{
    std::vector<Point> points = {{0.0, 0.0}, {1.0, 0.0}, {2.0, 0.0}};
    for (double value = 1.1e-12; value < 1e15; value *= 3.7)
        points.push_back({value, 0.0});
    const std::vector<Evaluation> found = Evaluate(points);

    for (size_t i = 0; i < points.size(); ++i)
    {
        const double expected = std::sqrt(points[i].x);
        EXPECT_NEAR(found[i].root, expected, relative_tolerance * expected) << points[i].x;
    }
}

TEST_F(MATH_double_float, sines_and_cosines_match_double_over_many_turns)
{
    std::vector<Point> points = {{0.0, 0.0}, {1e-9, 0.0}, {-1e-4, 0.0}};
    for (int eighth_turn = -9; eighth_turn <= 9; ++eighth_turn)
        points.push_back({eighth_turn * pi / 4.0, 0.0});
    for (double angle = -20.0; angle < 20.0; angle += 0.0773)
        points.push_back({angle, 0.0});
    for (double angle = 25.3; angle < 1e5; angle *= -1.83)
        points.push_back({angle, 0.0});
    const std::vector<Evaluation> found = Evaluate(points);

    for (size_t i = 0; i < points.size(); ++i)
    {
        const double angle = points[i].x;
        const double tolerance = relative_tolerance * std::max(1.0, std::abs(angle));
        EXPECT_NEAR(found[i].sine, std::sin(angle), tolerance) << angle;
        EXPECT_NEAR(found[i].cosine, std::cos(angle), tolerance) << angle;
    }
}

TEST_F(MATH_double_float, small_sines_keep_their_relative_precision)
{
    const std::vector<Point> points = {{1e-12, 0.0}, {-3e-7, 0.0}, {2e-3, 0.0}, {0.11, 0.0}};
    const std::vector<Evaluation> found = Evaluate(points);

    for (size_t i = 0; i < points.size(); ++i)
    {
        const double expected = std::sin(points[i].x);
        EXPECT_NEAR(found[i].sine, expected, relative_tolerance * std::abs(expected));
    }
}

TEST_F(MATH_double_float, arctangents_match_double_in_every_direction)
{
    constexpr double planet_radius = 6378137.0;
    constexpr int direction_count = 360;
    std::vector<Point> points = {
        {0.0, 0.0},
        {1.0, 0.0},
        {0.0, 1.0},
        {-1.0, 0.0},
        {0.0, -1.0},
        {1.0, 1e-8},
        {1e-8, -1.0},
        {3.0, 1e-3},
        {-1.0, 1e-8},
    };
    for (int i = 0; i < direction_count; ++i)
    {
        const double angle = 2.0 * pi * (i + 0.37) / direction_count;
        points.push_back({planet_radius * std::cos(angle), planet_radius * std::sin(angle)});
    }
    const std::vector<Evaluation> found = Evaluate(points);

    for (size_t i = 0; i < points.size(); ++i)
    {
        const double expected = std::atan2(points[i].y, points[i].x);
        EXPECT_NEAR(found[i].angle, expected, relative_tolerance * std::abs(expected))
            << points[i].x << ", " << points[i].y;
    }
}

TEST_F(MATH_double_float, exponentials_and_hyperbolics_match_double)
{
    constexpr double magnitudes[] = {
        1e-12,
        3e-7,
        1.7e-3,
        0.043,
        0.13,
        0.2499,
        0.31,
        0.3999,
        0.55,
        0.7,
        0.999,
        1.0,
        1.01,
        2.3,
        7.7,
        19.99,
        41.3,
        60.2
    };
    std::vector<double> inputs;
    for (const double magnitude : magnitudes)
    {
        inputs.push_back(magnitude);
        inputs.push_back(-magnitude);
    }
    const std::vector<double> found = EvaluateExponentials(inputs, GetStream());

    for (size_t row = 0; row < inputs.size(); ++row)
        for (int32_t column = 0; column < tan_column; ++column)
        {
            const double input = DoubleFloat::FromDouble(inputs[row]).ToDouble();
            const double expected = exponential_functions[column](input);
            const double value = found[row * exponential_count + column];
            const char* name = exponential_names[column];
            if (std::isfinite(expected))
                EXPECT_NEAR(value, expected, exponential_tolerance * std::abs(expected))
                    << name << " of " << input;
            else
                EXPECT_FALSE(std::isfinite(value)) << name << " of " << input;
        }
}

TEST_F(MATH_double_float, tangents_match_double_over_many_turns)
{
    std::vector<double> inputs;
    for (double angle = -60.0; angle < 60.0; angle += 0.773)
        inputs.push_back(angle);
    const std::vector<double> found = EvaluateExponentials(inputs, GetStream());

    for (size_t row = 0; row < inputs.size(); ++row)
    {
        const double angle = DoubleFloat::FromDouble(inputs[row]).ToDouble();
        const double expected = std::tan(angle);
        const double slope = 1.0 + expected * expected;
        const double tolerance = relative_tolerance * std::max(1.0, std::abs(angle)) * slope;
        EXPECT_NEAR(found[row * exponential_count + tan_column], expected, tolerance) << angle;
    }
}

TEST_F(MATH_double_float, logarithms_match_double_over_the_float_range)
{
    std::vector<double> inputs;
    for (double value = 1.3e-30; value < 1e36; value *= 11.7)
        inputs.push_back(value);
    const std::vector<double> found = EvaluateExponentials(inputs, GetStream());

    constexpr int32_t log_column = 2;
    constexpr int32_t asinh_column = 7;
    for (size_t row = 0; row < inputs.size(); ++row)
    {
        const double input = DoubleFloat::FromDouble(inputs[row]).ToDouble();
        const double log = std::log(input);
        const double asinh = std::asinh(input);
        EXPECT_NEAR(
            found[row * exponential_count + log_column], log, exponential_tolerance * std::abs(log)
        ) << input;
        EXPECT_NEAR(
            found[row * exponential_count + asinh_column], asinh, exponential_tolerance * asinh
        ) << input;
    }
}

TEST_F(MATH_double_float, exponentials_reach_their_limits_at_zero_and_infinity)
{
    constexpr double infinity = std::numeric_limits<double>::infinity();
    const std::vector<double> inputs = {0.0, infinity, -infinity, 200.0, -200.0};
    const std::vector<double> found = EvaluateExponentials(inputs, GetStream());

    constexpr int32_t limited_columns[] = {0, 1, 2, 3, 4, 5, 6, 7};
    for (size_t row = 0; row < inputs.size(); ++row)
        for (const int32_t column : limited_columns)
        {
            const double expected = exponential_functions[column](inputs[row]);
            const double value = found[row * exponential_count + column];
            const char* name = exponential_names[column];
            const bool overflows = std::abs(expected) > std::numeric_limits<float>::max();
            if (std::isnan(expected))
                EXPECT_TRUE(std::isnan(value)) << name << " of " << inputs[row];
            else if (overflows)
                EXPECT_EQ(value, std::copysign(infinity, expected))
                    << name << " of " << inputs[row];
            else
                EXPECT_NEAR(value, expected, exponential_tolerance * std::abs(expected) + 1e-38)
                    << name << " of " << inputs[row];
        }
}

TEST(MATH_double_float_host, splits_doubles_into_pairs_and_back)
{
    constexpr double planet_radius = 6378137.123456789;
    const DoubleFloat pair = DoubleFloat::FromDouble(planet_radius);

    EXPECT_EQ(pair.high, static_cast<float>(planet_radius));
    EXPECT_NEAR(pair.ToDouble(), planet_radius, relative_tolerance * planet_radius);
}
