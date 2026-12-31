// SPDX-License-Identifier: BSD-3-Clause

#include <cmath>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/types/Matrix.h"
#include "chrono_compute/runtime/types/Transform.h"
#include "support/DeviceTest.h"
#include "utest_TYPES_transform_kernels.h"

using namespace chrono_compute;

namespace {

using TYPES_transform = DeviceTest;

constexpr float tolerance = 1e-6f;

void ExpectNear(const Vec3& actual, const Vec3& expected)
{
    EXPECT_NEAR(actual.x, expected.x, tolerance);
    EXPECT_NEAR(actual.y, expected.y, tolerance);
    EXPECT_NEAR(actual.z, expected.z, tolerance);
}

void ExpectNear(const Vec4& actual, const Vec4& expected)
{
    EXPECT_NEAR(actual.x, expected.x, tolerance);
    EXPECT_NEAR(actual.y, expected.y, tolerance);
    EXPECT_NEAR(actual.z, expected.z, tolerance);
    EXPECT_NEAR(actual.w, expected.w, tolerance);
}

}  // namespace

TEST(TYPES_transform_values, compares_every_component)
{
    constexpr Transformd pose = {{1.0, 2.0, 3.0}, {0.0, 0.0, 0.0, 1.0}};
    constexpr Transformd moved = {{1.0, 2.0, 4.0}, {0.0, 0.0, 0.0, 1.0}};
    constexpr Transformd turned = {{1.0, 2.0, 3.0}, {0.0, 0.0, 1.0, 0.0}};
    constexpr Vec2 pair = {1.0f, 2.0f};
    constexpr Vec4 four = {1.0f, 2.0f, 3.0f, 4.0f};

    EXPECT_TRUE(pose == Transformd(pose));
    EXPECT_FALSE(pose == moved);
    EXPECT_FALSE(pose == turned);
    EXPECT_TRUE(pair == Vec2(pair));
    EXPECT_FALSE(pair == (Vec2{1.0f, 3.0f}));
    EXPECT_TRUE(four == Vec4(four));
    EXPECT_FALSE(four == (Vec4{1.0f, 2.0f, 3.0f, 5.0f}));
}

TEST_F(TYPES_transform, moves_points_rotates_vectors_and_composes_like_warp)
{
    const float half_turn_sine = std::sqrt(0.5f);
    const Transform pose = {{1.0f, 2.0f, 3.0f}, {0.0f, 0.0f, half_turn_sine, half_turn_sine}};
    const Array<Transform> poses(std::vector<Transform>{pose}, GetStream());
    const Array<Vec3> results = Zeros<Vec3>({5}, GetStream());

    Launch(
        types_test::ApplyTransforms,
        {1, 1, 1},
        {pose, poses, {1.0f, 0.0f, 0.0f}, results},
        GetStream()
    );
    const std::vector<Vec3> values = results.List(GetStream());

    ExpectNear(values[0], {1.0f, 3.0f, 3.0f});
    ExpectNear(values[1], {0.0f, 1.0f, 0.0f});
    ExpectNear(values[2], {1.0f, 0.0f, 0.0f});
    ExpectNear(values[3], {-2.0f, 3.0f, 6.0f});
    ExpectNear(values[4], {1.0f, 0.0f, 0.0f});
}

TEST_F(TYPES_transform, converts_to_a_matrix_like_warp)
{
    const float half_turn_sine = std::sqrt(0.5f);
    const Transform pose = {{1.0f, 2.0f, 3.0f}, {0.0f, 0.0f, half_turn_sine, half_turn_sine}};
    const Array<Mat44> matrices = Zeros<Mat44>({1}, GetStream());

    Launch(types_test::ConvertTransformToMatrix, {1, 1, 1}, {pose, matrices}, GetStream());
    const Mat44 matrix = matrices.List(GetStream()).front();

    ExpectNear(matrix.rows[0], {0.0f, -1.0f, 0.0f, 1.0f});
    ExpectNear(matrix.rows[1], {1.0f, 0.0f, 0.0f, 2.0f});
    ExpectNear(matrix.rows[2], {0.0f, 0.0f, 1.0f, 3.0f});
    ExpectNear(matrix.rows[3], {0.0f, 0.0f, 0.0f, 1.0f});
}

TEST_F(TYPES_transform, leaves_points_in_place_with_the_identity_like_slang)
{
    const Vec3 point = {1.0f, 2.0f, 3.0f};
    const Array<Transform> poses(std::vector<Transform>{TransformIdentity()}, GetStream());
    const Array<Vec3> results = Zeros<Vec3>({5}, GetStream());

    Launch(
        types_test::ApplyTransforms,
        {1, 1, 1},
        {TransformIdentity(), poses, point, results},
        GetStream()
    );
    const std::vector<Vec3> values = results.List(GetStream());

    ExpectNear(values[0], point);
    ExpectNear(values[3], point);
}

TEST_F(TYPES_transform, keeps_double_precision_through_double_transforms)
{
    const double half_turn_sine = std::sqrt(0.5);
    const double offset = 1.0e-12;
    const Transformd pose = {{1.0, 2.0, 3.0}, {0.0, 0.0, half_turn_sine, half_turn_sine}};
    const Array<Transformd> poses(std::vector<Transformd>{pose}, GetStream());
    const Array<Vec3d> points(
        std::vector<Vec3d>{{1.0 + offset, 0.0, 0.0}, {offset, 0.0, 0.0}}, GetStream()
    );

    Launch(types_test::ApplyDoubleTransforms, {1, 1, 1}, {poses, points}, GetStream());
    const std::vector<Vec3d> moved = points.List(GetStream());

    constexpr double double_tolerance = 1e-14;
    EXPECT_NEAR(moved[0].x, 1.0, double_tolerance);
    EXPECT_NEAR(moved[0].y, 3.0 + offset, double_tolerance);
    EXPECT_NEAR(moved[1].x, offset, double_tolerance);
}

TEST_F(TYPES_transform, rebuilds_from_a_matrix)
{
    const Transform pose = {{1.0f, 2.0f, 3.0f}, {0.8f, 0.2f, 0.4f, 0.4f}};
    const Array<Transform> rebuilt = Zeros<Transform>({1}, GetStream());

    Launch(types_test::RebuildTransform, {1, 1, 1}, {pose, rebuilt}, GetStream());
    const Transform result = rebuilt.List(GetStream())[0];

    ExpectNear(result.p, pose.p);
    ExpectNear(
        {result.q.x, result.q.y, result.q.z, result.q.w}, {pose.q.x, pose.q.y, pose.q.z, pose.q.w}
    );
}

TEST_F(TYPES_transform, converts_between_precisions_like_the_host)
{
    const Transform pose = {{1.0f, 2.0f, 3.0f}, {0.1f, 0.2f, 0.3f, 0.9f}};
    const Array<Transform> poses(std::vector<Transform>{pose, {}}, GetStream());
    const Array<Transformd> converted = Zeros<Transformd>({1}, GetStream());

    Launch(types_test::ConvertTransforms, {1, 1, 1}, {poses, converted}, GetStream());

    EXPECT_EQ(converted.List(GetStream())[0], Transformd(pose));
    EXPECT_EQ(poses.List(GetStream())[1], pose);
}

TEST(TYPES_transform_values, converts_to_a_matrix_and_back_on_the_host)
{
    const Transform pose = {{1.0f, 2.0f, 3.0f}, {0.8f, 0.2f, 0.4f, 0.4f}};

    const Transform rebuilt = TransformFromMatrix(TransformToMatrix(pose));

    ExpectNear(rebuilt.p, pose.p);
    EXPECT_NEAR(std::abs(QuatDot(rebuilt.q, pose.q)), 1.0f, 1e-6f);
}
