// SPDX-License-Identifier: BSD-3-Clause

#include <gtest/gtest.h>

#include "chrono_compute/runtime/types/Matrix.h"
#include "chrono_compute/runtime/types/Transform.h"
#include "chrono_compute/runtime/types/Vector.h"

using namespace chrono_compute;

TEST(TYPES_vector, converts_between_component_types)
{
    EXPECT_EQ(Vec2i(Vec2{1.75f, -2.5f}), (Vec2i{1, -2}));
    EXPECT_EQ(Vec3d(Vec3{0.5f, 1.5f, -2.0f}), (Vec3d{0.5, 1.5, -2.0}));
    EXPECT_EQ(Vec4(Vec4d{0.5, 1.5, -2.0, 4.0}), (Vec4{0.5f, 1.5f, -2.0f, 4.0f}));
    EXPECT_EQ(
        SpatialVectord(SpatialVector{{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}}).components[5], 6.0
    );
}

TEST(TYPES_vector, converts_the_types_built_from_vectors)
{
    const Quat rotation = {0.5f, -0.5f, 0.5f, 0.5f};
    const Transform pose = {{1.0f, 2.0f, 3.0f}, rotation};

    EXPECT_EQ(Quatd(rotation), (Quatd{0.5, -0.5, 0.5, 0.5}));
    EXPECT_EQ(Transformd(pose), (Transformd{{1.0, 2.0, 3.0}, {0.5, -0.5, 0.5, 0.5}}));
    EXPECT_EQ(Transform(Transformd(pose)), pose);
    EXPECT_EQ(Mat22d(Mat22{{{1.0f, 2.0f}, {3.0f, 4.0f}}}), (Mat22d{{{1.0, 2.0}, {3.0, 4.0}}}));
}

TEST(TYPES_vector, picks_the_smaller_and_larger_components)
{
    const Vec3 first = {1.0f, 5.0f, -3.0f};
    const Vec3 second = {2.0f, 4.0f, -6.0f};

    EXPECT_EQ(Min(first, second), (Vec3{1.0f, 4.0f, -6.0f}));
    EXPECT_EQ(Max(first, second), (Vec3{2.0f, 5.0f, -3.0f}));
}

TEST(TYPES_vector, converts_angles)
{
    EXPECT_DOUBLE_EQ(Degrees(3.14159265358979323846), 180.0);
    EXPECT_FLOAT_EQ(Radians(90.0f), 1.5707963f);
    EXPECT_EQ(Degrees(Vec3d{0.0, 1.0, 2.0}).z, Degrees(2.0));
    EXPECT_EQ(Radians(Vec3d{0.0, 1.0, 2.0}).y, Radians(1.0));
}

TEST(TYPES_vector, combines_pairs_by_component)
{
    const Vec2 first = {3.0f, -4.0f};
    const Vec2 second = {2.0f, 8.0f};

    EXPECT_EQ(-first, (Vec2{-3.0f, 4.0f}));
    EXPECT_EQ(first + second, (Vec2{5.0f, 4.0f}));
    EXPECT_EQ(first - second, (Vec2{1.0f, -12.0f}));
    EXPECT_EQ(first * second, (Vec2{6.0f, -32.0f}));
    EXPECT_EQ(first / second, (Vec2{1.5f, -0.5f}));
    EXPECT_EQ(2.0f * first, (Vec2{6.0f, -8.0f}));
}

TEST(TYPES_vector, measures_and_normalizes_pairs)
{
    const Vec2 side = {3.0f, -4.0f};

    EXPECT_EQ(Dot(side, Vec2{2.0f, 1.0f}), 2.0f);
    EXPECT_EQ(Length(side), 5.0f);
    EXPECT_FLOAT_EQ(Normalize(side).x, 0.6f);
    EXPECT_FLOAT_EQ(Normalize(side).y, -0.8f);
    EXPECT_EQ(Normalize(Vec2{0.0f, 0.0f}), (Vec2{0.0f, 0.0f}));
}

TEST(TYPES_vector, combines_four_components)
{
    const Vec4 a = {1.0f, -2.0f, 3.0f, 0.0f};
    const Vec4 b = {2.0f, 2.0f, -1.0f, 4.0f};

    EXPECT_EQ(a + 2.0f * b, (Vec4{5.0f, 2.0f, 1.0f, 8.0f}));
    EXPECT_EQ(Min(a, b), (Vec4{1.0f, -2.0f, -1.0f, 0.0f}));
    EXPECT_EQ(Max(a, b), (Vec4{2.0f, 2.0f, 3.0f, 4.0f}));
    EXPECT_EQ(Dot(a, b), -5.0f);
    EXPECT_EQ(Length(Vec4{2.0f, 2.0f, 2.0f, 2.0f}), 4.0f);
}

TEST(TYPES_vector, blends_from_one_end_exactly_to_the_other)
{
    const Vec3 start = {0.1f, 1.0e8f, -3.0f};
    const Vec3 end = {0.7f, 1.0f, 5.0f};

    EXPECT_EQ(Lerp(start, end, 0.0f), start);
    EXPECT_EQ(Lerp(start, end, 1.0f), end);
    EXPECT_EQ(Lerp(2.0, 6.0, 0.25), 3.0);
}
