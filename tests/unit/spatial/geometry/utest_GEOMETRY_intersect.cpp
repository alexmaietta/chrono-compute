// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "support/DeviceTest.h"
#include "utest_GEOMETRY_intersect_kernels.h"

using namespace chrono_compute;

namespace {

using GridPoint = std::array<int, 3>;
using GridTriangle = std::array<GridPoint, 3>;

struct TrianglePair {
    GridTriangle first;
    GridTriangle second;
};

GridPoint Subtract(const GridPoint& a, const GridPoint& b)
{
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

GridPoint Cross(const GridPoint& a, const GridPoint& b)
{
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

int Dot(const GridPoint& a, const GridPoint& b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

GridPoint FindNormal(const GridTriangle& triangle)
{
    return Cross(Subtract(triangle[1], triangle[0]), Subtract(triangle[2], triangle[0]));
}

int FindSide(const GridPoint& a, const GridPoint& b, const GridPoint& c, const GridPoint& point)
{
    const int height = Dot(FindNormal({a, b, c}), Subtract(point, a));
    return (height > 0) - (height < 0);
}

bool CrossesTriangle(const GridPoint& start, const GridPoint& end, const GridTriangle& triangle)
{
    const auto& [a, b, c] = triangle;
    const int start_side = FindSide(a, b, c, start);
    const int end_side = FindSide(a, b, c, end);
    const bool lies_in_plane = start_side == 0 && end_side == 0;
    if (lies_in_plane || start_side * end_side > 0)
        return false;

    const auto [lowest, highest] = std::minmax(
        {FindSide(start, end, a, b), FindSide(start, end, b, c), FindSide(start, end, c, a)}
    );
    return lowest >= 0 || highest <= 0;
}

bool HasCrossingEdge(const GridTriangle& edges, const GridTriangle& triangle)
{
    return CrossesTriangle(edges[0], edges[1], triangle) ||
           CrossesTriangle(edges[1], edges[2], triangle) ||
           CrossesTriangle(edges[2], edges[0], triangle);
}

bool AreCoplanar(const TrianglePair& pair)
{
    const GridTriangle& plane = pair.first;
    return std::all_of(pair.second.begin(), pair.second.end(), [&](const GridPoint& corner) {
        return FindSide(plane[0], plane[1], plane[2], corner) == 0;
    });
}

class GEOMETRY_intersect : public DeviceTest {
  protected:
    static void ExpectIntersections(
        const std::vector<TrianglePair>& pairs,
        float scale,
        const std::vector<int32_t>& expected
    )
    {
        std::vector<Vec3> corners;
        for (const TrianglePair& pair : pairs)
        {
            for (const GridTriangle* triangle : {&pair.first, &pair.second})
            {
                for (const GridPoint& corner : *triangle)
                    corners.push_back({scale * corner[0], scale * corner[1], scale * corner[2]});
            }
        }

        const int32_t count = static_cast<int32_t>(pairs.size());
        const Array<Vec3, 2> corner_array(
            Array<Vec3>(corners, GetStream()).GetBuffer(), {count, 6}
        );
        const Array<int32_t> singles = Zeros<int32_t>({count}, GetStream());
        const Array<int32_t> doubles = Zeros<int32_t>({count}, GetStream());
        Launch(
            geometry_test::IntersectTrianglePairs,
            {static_cast<uint32_t>(count), 1, 1},
            {corner_array, singles, doubles},
            GetStream()
        );

        EXPECT_EQ(singles.List(GetStream()), expected);
        EXPECT_EQ(doubles.List(GetStream()), expected);
    }
};

}  // namespace

TEST_F(GEOMETRY_intersect, matches_exact_arithmetic_on_grid_triangles_of_any_size)
{
    constexpr size_t pair_count = 2048;
    constexpr GridPoint flat = {0, 0, 0};
    std::mt19937 generator(5);
    const auto draw_triangle = [&] {
        GridTriangle triangle;
        do
        {
            for (GridPoint& corner : triangle)
                std::generate(corner.begin(), corner.end(), [&] {
                    return static_cast<int>(generator() % 7) - 3;
                });
        } while (FindNormal(triangle) == flat);
        return triangle;
    };

    std::vector<TrianglePair> pairs;
    std::vector<int32_t> expected;
    while (pairs.size() < pair_count)
    {
        const TrianglePair pair = {draw_triangle(), draw_triangle()};
        if (AreCoplanar(pair))
            continue;
        pairs.push_back(pair);
        expected.push_back(
            HasCrossingEdge(pair.first, pair.second) || HasCrossingEdge(pair.second, pair.first)
        );
    }

    constexpr float millimeters = 0x1p-10f;
    ExpectIntersections(pairs, 1.0f, expected);
    ExpectIntersections(pairs, millimeters, expected);
}

TEST_F(GEOMETRY_intersect, handles_coplanar_triangles)
{
    const GridTriangle base = {{{0, 0, 0}, {4, 0, 0}, {0, 4, 0}}};
    const std::vector<TrianglePair> pairs = {
        {base, {{{1, 1, 0}, {2, 1, 0}, {1, 2, 0}}}},
        {base, {{{1, 1, 0}, {5, 5, 0}, {5, 1, 0}}}},
        {base, {{{4, 0, 0}, {6, 0, 0}, {6, 2, 0}}}},
        {base, {{{3, 3, 0}, {3, 5, 0}, {5, 3, 0}}}},
        {base, {{{0, 0, 1}, {0, 4, 1}, {4, 0, 1}}}},
    };

    ExpectIntersections(pairs, 1.0f, {1, 1, 1, 0, 0});
}
