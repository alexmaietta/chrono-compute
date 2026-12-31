// SPDX-License-Identifier: BSD-3-Clause

#include <cmath>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/types/Quaternion.h"
#include "support/DeviceTest.h"
#include "utest_TYPES_quaternion_kernels.h"

using namespace chrono_compute;

namespace {

using TYPES_quaternion = DeviceTest;

constexpr float tolerance = 1e-6f;
constexpr float arctangent_tolerance = 1e-5f;
const float half_turn_sine = std::sqrt(0.5f);

void ExpectNear(const Vec3& actual, const Vec3& expected)
{
    EXPECT_NEAR(actual.x, expected.x, tolerance);
    EXPECT_NEAR(actual.y, expected.y, tolerance);
    EXPECT_NEAR(actual.z, expected.z, tolerance);
}

float Dot(const Quat& a, const Quat& b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

float FindAlignment(const Quat& a, const Quat& b)
{
    return std::abs(Dot(a, b)) / std::sqrt(Dot(a, a) * Dot(b, b));
}

}  // namespace

TEST_F(TYPES_quaternion, rotates_compose_and_invert_like_warp)
{
    const Quat quarter_turn_about_z = {0.0f, 0.0f, half_turn_sine, half_turn_sine};
    const Array<Quat> rotations(std::vector<Quat>{quarter_turn_about_z}, GetStream());
    const Array<Vec3> results = Zeros<Vec3>({4}, GetStream());

    Launch(
        types_test::RotateVectors,
        {1, 1, 1},
        {quarter_turn_about_z, rotations, {1.0f, 0.0f, 0.0f}, results},
        GetStream()
    );
    const std::vector<Vec3> values = results.List(GetStream());

    ExpectNear(values[0], {0.0f, 1.0f, 0.0f});
    ExpectNear(values[1], {1.0f, 0.0f, 0.0f});
    ExpectNear(values[2], {-1.0f, 0.0f, 0.0f});
    ExpectNear(values[3], {1.0f, 0.0f, 0.0f});
}

TEST_F(TYPES_quaternion, rotates_the_same_on_the_host_without_a_unit_quaternion)
{
    const Quat scaled = {0.5f, -1.0f, 2.0f, 1.5f};
    const Vec3 vector = {1.0f, 0.0f, 0.0f};
    const Array<Quat> rotations(std::vector<Quat>{scaled}, GetStream());
    const Array<Vec3> results = Zeros<Vec3>({4}, GetStream());

    Launch(types_test::RotateVectors, {1, 1, 1}, {scaled, rotations, vector, results}, GetStream());

    ExpectNear(QuatRotate(scaled, vector), results.List(GetStream())[0]);
}

TEST_F(TYPES_quaternion, builds_rotations_from_an_axis_and_angle)
{
    const float quarter_turn = std::acos(0.0f);
    const Array<Quat> result = Zeros<Quat>({1}, GetStream());

    Launch(
        types_test::BuildRotation,
        {1, 1, 1},
        {{0.0f, 0.0f, 1.0f}, quarter_turn, result},
        GetStream()
    );
    const Quat rotation = result.List(GetStream())[0];

    EXPECT_NEAR(rotation.x, 0.0f, tolerance);
    EXPECT_NEAR(rotation.y, 0.0f, tolerance);
    EXPECT_NEAR(rotation.z, half_turn_sine, tolerance);
    EXPECT_NEAR(rotation.w, half_turn_sine, tolerance);
}

TEST_F(TYPES_quaternion, converts_to_a_rotation_matrix)
{
    const Quat third_turn_about_diagonal = {0.5f, 0.5f, 0.5f, 0.5f};
    const Array<Vec3> rows = Zeros<Vec3>({3}, GetStream());

    Launch(types_test::ConvertToMatrix, {1, 1, 1}, {third_turn_about_diagonal, rows}, GetStream());
    const std::vector<Vec3> values = rows.List(GetStream());

    ExpectNear(values[0], {0.0f, 0.0f, 1.0f});
    ExpectNear(values[1], {1.0f, 0.0f, 0.0f});
    ExpectNear(values[2], {0.0f, 1.0f, 0.0f});
}

TEST_F(TYPES_quaternion, recovers_rotations_from_matrices_whichever_component_is_largest)
{
    const std::vector<Quat> rotations = {
        {0.0f, 0.0f, 0.0f, 1.0f},
        {1.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 1.0f, 0.0f},
        {0.5f, -0.5f, 0.5f, 0.5f},
        {0.8f, 0.2f, 0.4f, -0.4f},
        {0.2f, 0.8f, -0.4f, 0.4f},
        {-0.4f, 0.2f, 0.8f, 0.4f},
    };
    const Array<Quat> results = Zeros<Quat>({static_cast<int32_t>(rotations.size())}, GetStream());

    Launch(
        types_test::ConvertFromMatrix,
        {static_cast<uint32_t>(rotations.size()), 1, 1},
        {Array<Quat>(rotations, GetStream()), results},
        GetStream()
    );

    const std::vector<Quat> recovered = results.List(GetStream());
    for (size_t row = 0; row < rotations.size(); ++row)
        EXPECT_NEAR(FindAlignment(recovered[row], rotations[row]), 1.0f, tolerance) << row;
}

TEST_F(TYPES_quaternion, converts_roll_pitch_and_yaw_both_ways_even_in_gimbal_lock)
{
    const float quarter_turn = std::acos(0.0f);
    const std::vector<Vec3> angles = {
        {0.0f, 0.0f, 0.0f},
        {quarter_turn, 0.0f, 0.0f},
        {0.0f, 0.0f, quarter_turn},
        {0.3f, -0.7f, 2.9f},
        {-3.0f, 1.2f, -2.5f},
        {0.4f, quarter_turn, 0.0f},
        {0.4f, quarter_turn, -1.1f},
        {2.0f, -quarter_turn, 0.6f},
    };
    constexpr size_t regular_count = 5;
    const int32_t count = static_cast<int32_t>(angles.size());
    const Array<Quat> rotations = Zeros<Quat>({count}, GetStream());
    const Array<Vec3> recovered = Zeros<Vec3>({count}, GetStream());
    const Array<Quat> rebuilt = Zeros<Quat>({count}, GetStream());

    Launch(
        types_test::ConvertRollPitchYaw,
        {static_cast<uint32_t>(count), 1, 1},
        {Array<Vec3>(angles, GetStream()), rotations, recovered, rebuilt},
        GetStream()
    );

    const std::vector<Quat> expected = rotations.List(GetStream());
    const std::vector<Vec3> recovered_angles = recovered.List(GetStream());
    const std::vector<Quat> actual = rebuilt.List(GetStream());
    for (size_t row = 0; row < angles.size(); ++row)
        EXPECT_NEAR(FindAlignment(actual[row], expected[row]), 1.0f, tolerance) << row;
    for (size_t row = 0; row < regular_count; ++row)
    {
        EXPECT_NEAR(recovered_angles[row].x, angles[row].x, arctangent_tolerance) << row;
        EXPECT_NEAR(recovered_angles[row].y, angles[row].y, arctangent_tolerance) << row;
        EXPECT_NEAR(recovered_angles[row].z, angles[row].z, arctangent_tolerance) << row;
    }
    EXPECT_NEAR(expected[1].x, half_turn_sine, tolerance);
    EXPECT_NEAR(expected[2].z, half_turn_sine, tolerance);
}

TEST_F(TYPES_quaternion, interpolates_at_a_constant_rate_along_the_shortest_arc)
{
    const Quat start = {0.0f, 0.0f, 0.0f, 1.0f};
    const Quat negated_quarter_turn = {0.0f, 0.0f, -half_turn_sine, -half_turn_sine};
    const std::vector<float> times = {0.0f, 1.0f / 3.0f, 1.0f};
    const Array<Quat> turning = Zeros<Quat>({3}, GetStream());
    const Array<Quat> resting = Zeros<Quat>({3}, GetStream());
    const Array<float> time_array(times, GetStream());

    Launch(
        types_test::InterpolateRotations,
        {3, 1, 1},
        {start, negated_quarter_turn, time_array, turning},
        GetStream()
    );
    Launch(
        types_test::InterpolateRotations,
        {3, 1, 1},
        {start, start, time_array, resting},
        GetStream()
    );

    const float half_quarter_turn = 0.5f * std::acos(0.0f);
    const std::vector<Quat> turned = turning.List(GetStream());
    const std::vector<Quat> rested = resting.List(GetStream());
    for (size_t row = 0; row < times.size(); ++row)
    {
        EXPECT_NEAR(turned[row].z, std::sin(times[row] * half_quarter_turn), arctangent_tolerance)
            << row;
        EXPECT_NEAR(turned[row].w, std::cos(times[row] * half_quarter_turn), arctangent_tolerance)
            << row;
        EXPECT_EQ(rested[row].w, 1.0f) << row;
    }
}

TEST_F(TYPES_quaternion, reads_the_axis_and_the_angle_of_the_shorter_turn)
{
    const Array<Vec4> result = Zeros<Vec4>({1}, GetStream());
    const Quat three_quarter_turn_about_x = {half_turn_sine, 0.0f, 0.0f, -half_turn_sine};

    Launch(
        types_test::ReadAxisAndAngle, {1, 1, 1}, {three_quarter_turn_about_x, result}, GetStream()
    );
    const Vec4 turn = result.List(GetStream())[0];

    EXPECT_NEAR(turn.x, -1.0f, arctangent_tolerance);
    EXPECT_NEAR(turn.w, std::acos(0.0f), arctangent_tolerance);
}

TEST_F(TYPES_quaternion, match_between_the_host_and_kernels)
{
    const Quat turn = QuatFromAxisAngle(Normalize(Vec3{1.0f, -2.0f, 0.5f}), 0.7f);
    const Vec3 point = {1.0f, 2.0f, 3.0f};
    const Array<Quat> rotations(std::vector<Quat>{turn}, GetStream());
    const Array<Vec3> results = Zeros<Vec3>({4}, GetStream());

    Launch(types_test::RotateVectors, {1, 1, 1}, {turn, rotations, point, results}, GetStream());
    const std::vector<Vec3> values = results.List(GetStream());

    ExpectNear(QuatRotate(turn, point), values[0]);
    ExpectNear(QuatRotate(QuatInverse(turn), QuatRotate(turn, point)), point);
}

TEST_F(TYPES_quaternion, convert_roll_pitch_and_yaw_both_ways_on_the_host)
{
    const Vec3d angles = {0.3, -0.8, 2.5};

    const Vec3d recovered = QuatToRpy(QuatFromRpy(angles));

    constexpr double double_tolerance = 1e-12;
    EXPECT_NEAR(recovered.x, angles.x, double_tolerance);
    EXPECT_NEAR(recovered.y, angles.y, double_tolerance);
    EXPECT_NEAR(recovered.z, angles.z, double_tolerance);
}

TEST_F(TYPES_quaternion, convert_and_blend_on_the_host_like_kernels)
{
    const Quat a = {0.5f, -0.5f, 0.5f, 0.5f};
    const Quat b = {-0.4f, 0.2f, 0.8f, -0.4f};
    const float time = 0.3f;
    const Array<Vec3> rows = Zeros<Vec3>({3}, GetStream());
    const Array<Vec4> turn = Zeros<Vec4>({1}, GetStream());
    const Array<Quat> blended = Zeros<Quat>({1}, GetStream());

    Launch(types_test::ConvertToMatrix, 1, {b, rows}, GetStream());
    Launch(types_test::ReadAxisAndAngle, 1, {b, turn}, GetStream());
    Launch(
        types_test::InterpolateRotations,
        1,
        {a, b, Array<float>(std::vector<float>{time}, GetStream()), blended},
        GetStream()
    );

    const Mat33 matrix = QuatToMatrix(b);
    const std::vector<Vec3> expected_rows = rows.List(GetStream());
    for (int row = 0; row < 3; ++row)
        ExpectNear(matrix.rows[row], expected_rows[row]);
    EXPECT_NEAR(FindAlignment(QuatFromMatrix(matrix), b), 1.0f, tolerance);

    const AxisAngle<float> host_turn = QuatToAxisAngle(b);
    const Vec4 expected_turn = turn.ReadItem(GetStream());
    EXPECT_NEAR(host_turn.axis.x, expected_turn.x, arctangent_tolerance);
    EXPECT_NEAR(host_turn.angle, expected_turn.w, arctangent_tolerance);

    const Quat expected = blended.ReadItem(GetStream());
    const Quat actual = QuatSlerp(a, b, time);
    EXPECT_NEAR(QuatDot(actual, expected), QuatDot(expected, expected), arctangent_tolerance);
    ExpectNear(QuatRotateInverse(b, QuatRotate(b, {1.0f, 2.0f, 3.0f})), {1.0f, 2.0f, 3.0f});
}
