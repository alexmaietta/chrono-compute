// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Scalar.h"
#include "chrono_compute/runtime/types/Vector.h"

namespace chrono_compute {

struct EdgeEdgePoints : IDifferentiable
{
    float s;
    float t;
    float distance;
}

[Differentiable]
Vec2 FindClosestEdgeWeights(Vec3 first, Vec3 second, Vec3 offset, no_diff float epsilon)
{
    float first_square = dot(first, first);
    float second_square = dot(second, second);
    float first_offset = dot(first, offset);
    float second_offset = dot(second, offset);
    bool is_first_point = first_square <= epsilon;
    bool is_second_point = second_square <= epsilon;

    if (is_first_point && is_second_point)
        return Vec2(0.0);
    if (is_first_point)
        return Vec2(0.0, saturate(second_offset / second_square));
    if (is_second_point)
        return Vec2(saturate(-first_offset / first_square), 0.0);

    float alignment = dot(first, second);
    float determinant = SubtractProducts(first_square, second_square, alignment, alignment);
    float numerator = SubtractProducts(alignment, second_offset, first_offset, second_square);
    float s = determinant > 0.0 ? saturate(numerator / determinant) : 0.0;
    float t = (alignment * s + second_offset) / second_square;

    if (t < 0.0)
        return Vec2(saturate(-first_offset / first_square), 0.0);
    if (t > 1.0)
        return Vec2(saturate((alignment - first_offset) / first_square), 1.0);
    return Vec2(s, t);
}

[Differentiable]
EdgeEdgePoints ClosestPointEdgeEdge(Vec3 p1, Vec3 q1, Vec3 p2, Vec3 q2, no_diff float epsilon)
{
    Vec3 first = q1 - p1;
    Vec3 second = q2 - p2;
    Vec3 offset = p1 - p2;
    Vec2 weights = FindClosestEdgeWeights(first, second, offset, epsilon);
    float distance = length(offset + weights.x * first - weights.y * second);
    return {weights.x, weights.y, distance};
}

}  // namespace chrono_compute
