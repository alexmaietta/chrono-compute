// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "support/DeviceTest.h"
#include "utest_MATH_math_kernels.h"

using namespace chrono_compute;

namespace {

using MATH_math = DeviceTest;

const std::vector<Vec3> vectors = {{1.0f, -2.0f, 3.0f}, {0.5f, 4.0f, -1.0f}, {2.0f, 0.0f, 1.0f}};

std::vector<Mat33> DrawMatrices(int32_t count)
{
    std::mt19937 generator(3);
    std::uniform_real_distribution<float> entry(-2.0f, 2.0f);
    std::vector<Mat33> matrices;
    for (int32_t i = 0; i < count; ++i)
    {
        Mat33 matrix = {};
        for (Vec3& row : matrix.rows)
            row = {entry(generator), entry(generator), entry(generator)};
        matrices.push_back(matrix);
    }
    return matrices;
}

void ExpectNear(const Vec3& found, const Vec3& expected, float tolerance)
{
    EXPECT_NEAR(found.x, expected.x, tolerance);
    EXPECT_NEAR(found.y, expected.y, tolerance);
    EXPECT_NEAR(found.z, expected.z, tolerance);
}

}  // namespace

TEST_F(MATH_math, floor_mod_keeps_negative_values_in_range)
{
    const std::vector<Vec2i> pairs = {
        {-1, 3},
        {-3, 3},
        {-4, 3},
        {-100, 7},
        {INT32_MIN, 7},
        {-5, 16},
        {5, 3},
        {2, 100},
        {0, 1},
        {INT32_MAX, 10}
    };
    const Array<int32_t> wrapped =
        Zeros<int32_t>({static_cast<int32_t>(pairs.size())}, GetStream());
    Launch(
        math_test::WrapIntegers,
        {static_cast<uint32_t>(pairs.size()), 1, 1},
        {Array<Vec2i>(pairs, GetStream()), wrapped},
        GetStream()
    );

    EXPECT_EQ(wrapped.List(GetStream()), (std::vector<int32_t>{2, 0, 2, 5, 5, 11, 2, 2, 0, 7}));
}

TEST_F(MATH_math, scalar_functions_match_the_standard_library)
{
    constexpr float tolerance = 2e-6f;
    constexpr float inverse_tolerance = 2e-5f;
    constexpr size_t column_count = 5;
    const std::vector<float> inputs = {-2.0f, -0.9f, -0.3f, 0.0f, 1e-3f, 0.4f, 0.93f, 1.7f, 2.5f};
    const int32_t count = static_cast<int32_t>(inputs.size());
    const Array<float, 2> values =
        Zeros<float, 2>({count, static_cast<int32_t>(column_count)}, GetStream());
    Launch(
        math_test::EvaluateScalars,
        {static_cast<uint32_t>(count), 1, 1},
        {Array<float>(inputs, GetStream()), values},
        GetStream()
    );
    const std::vector<float> found = values.List(GetStream());

    for (size_t row = 0; row < inputs.size(); ++row)
    {
        const float x = inputs[row];
        const float* const columns = &found[column_count * row];
        EXPECT_NEAR(columns[0], std::erf(x), tolerance) << "erf " << x;
        EXPECT_NEAR(columns[1], std::erfc(x), tolerance) << "erfc " << x;
        EXPECT_NEAR(columns[2], std::cbrt(x), tolerance) << "cbrt " << x;
        const float saturation = std::exp(x * x);
        EXPECT_NEAR(columns[3], x, inverse_tolerance * saturation) << "erfinv " << x;
        EXPECT_NEAR(columns[4], x, inverse_tolerance * saturation) << "erfcinv " << x;
    }
}

TEST_F(MATH_math, factors_rebuild_their_matrix_from_orthogonal_parts)
{
    constexpr float tolerance = 1e-5f;
    constexpr int32_t error_count = 6;
    std::vector<Mat33> matrices = DrawMatrices(32);
    matrices.push_back({});
    matrices.push_back({{{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}}});
    matrices.push_back({{{1.0f, 2.0f, 3.0f}, {2.0f, 4.0f, 6.0f}, {-1.0f, -2.0f, -3.0f}}});
    matrices.push_back({{{1e-15f, 0.0f, 2e-15f}, {0.0f, 3e-15f, 0.0f}, {1e-15f, 1e-15f, 0.0f}}});

    const int32_t count = static_cast<int32_t>(matrices.size());
    const Array<float, 2> errors = Zeros<float, 2>({count, error_count}, GetStream());
    Launch(
        math_test::MeasureFactors,
        {static_cast<uint32_t>(count), 1, 1},
        {Array<Mat33>(matrices, GetStream()), errors},
        GetStream()
    );

    const std::vector<float> found = errors.List(GetStream());
    for (size_t index = 0; index < found.size(); ++index)
        EXPECT_LT(found[index], tolerance)
            << "matrix " << index / error_count << " error " << index % error_count;
}

TEST_F(MATH_math, matrices_are_built_measured_and_inverted)
{
    constexpr float tolerance = 1e-6f;
    const Array<Mat33> matrices = Zeros<Mat33>({5}, GetStream());
    Launch(
        math_test::EvaluateMatrices,
        {1, 1, 1},
        {Array<Vec3>(vectors, GetStream()), matrices},
        GetStream()
    );
    const std::vector<Mat33> found = matrices.List(GetStream());

    ExpectNear(found[0].rows[1], {-2.0f, 4.0f, 0.0f}, 0.0f);
    ExpectNear(found[1].rows[0], {1.0f, 0.0f, 0.0f}, tolerance);
    ExpectNear(found[1].rows[1], {0.0f, 1.0f, 0.0f}, tolerance);
    ExpectNear(found[1].rows[2], {0.0f, 0.0f, 1.0f}, tolerance);
    EXPECT_EQ(found[2], Mat33{});
    ExpectNear(found[3].rows[0], {0.0f, -3.0f, -2.0f}, 0.0f);
    ExpectNear(found[4].rows[0], {6.0f, 36.25f, 0.0f}, tolerance);
    ExpectNear(found[4].rows[1], {1.0f, 4.0f, 1.0f}, 0.0f);
}

TEST_F(MATH_math, rotations_turn_between_vectors_and_split_into_twists)
{
    constexpr float vector_tolerance = 1e-6f;
    constexpr float atan2_tolerance = 5e-6f;
    const Array<Vec3> results = Zeros<Vec3>({4}, GetStream());
    Launch(
        math_test::EvaluateRotations,
        {1, 1, 1},
        {Array<Vec3>(vectors, GetStream()), results},
        GetStream()
    );
    const std::vector<Vec3> found = results.List(GetStream());

    ExpectNear(found[0], {0.0f, 0.0f, 0.0f}, vector_tolerance);
    ExpectNear(found[1], {0.0f, 0.0f, 0.0f}, vector_tolerance);
    ExpectNear(found[2], {0.8f, -0.8f, 0.5f}, atan2_tolerance);
    ExpectNear(found[3], {0.0f, 0.0f, 0.0f}, atan2_tolerance);
}

TEST_F(MATH_math, vectors_are_searched_and_measured)
{
    const Array<float> results = Zeros<float>({5}, GetStream());
    Launch(
        math_test::EvaluateVectors,
        {1, 1, 1},
        {Array<Vec3>(vectors, GetStream()), results},
        GetStream()
    );
    const std::vector<float> found = results.List(GetStream());

    EXPECT_EQ(found[0], 1.0f);
    EXPECT_EQ(found[1], 2.0f);
    EXPECT_FLOAT_EQ(found[2], 6.0f);
    EXPECT_FLOAT_EQ(found[3], 7.0f);
    EXPECT_FLOAT_EQ(found[4], std::sqrt(14.0f) - 0.5f);
}
