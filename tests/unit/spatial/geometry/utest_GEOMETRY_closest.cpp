// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/autodiff/GradCheck.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/module/Launch.h"
#include "chrono_compute/runtime/module/Module.h"
#include "support/DeviceTest.h"
#include "utest_GEOMETRY_closest_kernels.h"

using namespace chrono_compute;

namespace {

constexpr const char* gradient_source = R"slang(
#include "chrono_compute/runtime/array/GradArrayView.h"
#include "chrono_compute/spatial/geometry/Closest.slang"

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void TrackClosestEdgePoints(uniform GradArrayView<Vec3> corners, uniform GradArrayView<Vec3> result)
{
    static const float epsilon = 1e-12;
    EdgeEdgePoints points = ClosestPointEdgeEdge(corners[0], corners[1], corners[2], corners[3], epsilon);
    result[0] = Vec3(points.s, points.t, points.distance);
}
)slang";

struct EdgePair {
    Vec3 p1;
    Vec3 q1;
    Vec3 p2;
    Vec3 q2;
};

class GEOMETRY_closest : public DeviceTest {
  protected:
    static std::vector<Vec3> FindClosest(const std::vector<EdgePair>& pairs)
    {
        const int32_t count = static_cast<int32_t>(pairs.size());
        std::vector<Vec3> corners;
        for (const EdgePair& pair : pairs)
            corners.insert(corners.end(), {pair.p1, pair.q1, pair.p2, pair.q2});

        const Array<Vec3, 2> corner_array(
            Array<Vec3>(corners, GetStream()).GetBuffer(), {count, 4}
        );
        const Array<Vec3> results = Zeros<Vec3>({count}, GetStream());
        Launch(
            geometry_test::FindClosestEdgePoints,
            {static_cast<uint32_t>(count), 1, 1},
            {corner_array, results},
            GetStream()
        );
        return results.List(GetStream());
    }
};

float FindDistance(const EdgePair& pair, float s, float t)
{
    const auto separate = [&](float Vec3::* axis) {
        const float first = pair.p1.*axis + s * (pair.q1.*axis - pair.p1.*axis);
        const float second = pair.p2.*axis + t * (pair.q2.*axis - pair.p2.*axis);
        return first - second;
    };
    return std::hypot(separate(&Vec3::x), separate(&Vec3::y), separate(&Vec3::z));
}

float SearchDistance(const EdgePair& pair)
{
    constexpr int step_count = 32;
    float nearest = FindDistance(pair, 0.0f, 0.0f);
    for (int i = 0; i <= step_count; ++i)
    {
        for (int j = 0; j <= step_count; ++j)
            nearest = std::min(
                nearest,
                FindDistance(
                    pair, static_cast<float>(i) / step_count, static_cast<float>(j) / step_count
                )
            );
    }
    return nearest;
}

}  // namespace

TEST_F(GEOMETRY_closest, finds_crossing_parallel_and_collapsed_edges)
{
    const Vec3 origin = {0.0f, 0.0f, 0.0f};
    const Vec3 along_x = {2.0f, 0.0f, 0.0f};
    const std::vector<Vec3> results = FindClosest({
        {origin, along_x, {0.5f, -1.0f, 1.0f}, {0.5f, 3.0f, 1.0f}},
        {origin, along_x, {3.0f, 1.0f, 0.0f}, {5.0f, 1.0f, 0.0f}},
        {origin, origin, {-1.0f, 2.0f, 0.0f}, {3.0f, 2.0f, 0.0f}},
        {origin, along_x, {1.5f, 0.0f, 3.0f}, {1.5f, 0.0f, 3.0f}},
        {origin, origin, along_x, along_x},
    });

    const std::vector<Vec3> expected = {
        {0.25f, 0.25f, 1.0f},
        {1.0f, 0.0f, std::sqrt(2.0f)},
        {0.0f, 0.25f, 2.0f},
        {0.75f, 0.0f, 3.0f},
        {0.0f, 0.0f, 2.0f},
    };
    for (size_t row = 0; row < expected.size(); ++row)
    {
        EXPECT_NEAR(results[row].x, expected[row].x, 1e-6f) << row;
        EXPECT_NEAR(results[row].y, expected[row].y, 1e-6f) << row;
        EXPECT_NEAR(results[row].z, expected[row].z, 1e-6f) << row;
    }
}

TEST_F(GEOMETRY_closest, never_misses_a_closer_pair_of_points)
{
    constexpr size_t pair_count = 256;
    std::mt19937 generator(3);
    const auto draw = [&] { return static_cast<float>(generator() % 2001) / 1000.0f - 1.0f; };
    std::vector<EdgePair> pairs(pair_count);
    for (EdgePair& pair : pairs)
    {
        for (Vec3* corner : {&pair.p1, &pair.q1, &pair.p2, &pair.q2})
        {
            corner->x = draw();
            corner->y = draw();
            corner->z = draw();
        }
    }

    const std::vector<Vec3> results = FindClosest(pairs);

    constexpr float tolerance = 1e-5f;
    for (size_t row = 0; row < pair_count; ++row)
    {
        const Vec3& found = results[row];
        EXPECT_LE(found.z, SearchDistance(pairs[row]) + tolerance) << row;
        EXPECT_NEAR(found.z, FindDistance(pairs[row], found.x, found.y), tolerance) << row;
    }
}

TEST_F(GEOMETRY_closest, has_gradients_inside_the_edges_and_at_their_ends)
{
    const Kernel kernel = Module(gradient_source).GetKernel("TrackClosestEdgePoints");
    const auto run = [&](const std::vector<AnyArray>& corners) {
        const AnyArray result = Zeros<Vec3>({1}, GetStream()).WithGrad(GetStream());
        Launch(kernel, {1, 1, 1}, {corners[0], result}, GetStream());
        return std::vector<AnyArray>{result};
    };
    const std::vector<Vec3> crossing = {
        {0.0f, 0.1f, 0.0f}, {2.0f, 0.0f, 0.2f}, {0.5f, -1.0f, 1.0f}, {0.7f, 3.0f, 1.2f}
    };
    const std::vector<Vec3> past_one_end = {
        {0.0f, 0.1f, 0.0f}, {2.0f, 0.0f, 0.2f}, {3.0f, -1.0f, 1.0f}, {3.2f, 3.0f, 1.2f}
    };
    const std::vector<Vec3> past_both_ends = {
        {0.0f, 0.1f, 0.0f}, {2.0f, 0.0f, 0.2f}, {3.0f, 1.0f, 1.0f}, {5.0f, 2.0f, 1.2f}
    };

    for (const std::vector<Vec3>& corners : {crossing, past_one_end, past_both_ends})
        autodiff::GradCheck(
            run, {Array<Vec3>(corners, GetStream()).WithGrad(GetStream())}, GetStream()
        );
}
