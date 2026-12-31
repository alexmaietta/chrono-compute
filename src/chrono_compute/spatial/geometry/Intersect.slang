// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Vector.h"

namespace chrono_compute {

struct TriangleCorners<T : __BuiltinFloatingPointType>
{
    vector<T, 3> a;
    vector<T, 3> b;
    vector<T, 3> c;

    vector<T, 3> FindNormal()
    {
        return cross(b - a, c - a);
    }

    TriangleCorners<T> StartAt(int corner)
    {
        if (corner == 0)
            return this;
        return corner == 1 ? TriangleCorners<T>(b, c, a) : TriangleCorners<T>(c, a, b);
    }

    TriangleCorners<T> Flip()
    {
        return TriangleCorners<T>(a, c, b);
    }

    vector<int, 3> FindSides(TriangleCorners<T> plane)
    {
        vector<T, 3> normal = plane.FindNormal();
        return vector<int, 3>(FindSide(normal, a - plane.a),
                              FindSide(normal, b - plane.a),
                              FindSide(normal, c - plane.a));
    }

    static int FindSide(vector<T, 3> normal, vector<T, 3> offset)
    {
        static const T epsilon = sizeof(T) == sizeof(double) ? T(0x1p-52) : T(0x1p-23);
        static const T rounding = T(4.0) * epsilon;
        T height = dot(normal, offset);
        T uncertainty = rounding * dot(abs(normal), abs(offset));
        return abs(height) <= uncertainty ? 0 : int(sign(height));
    }

    bool HasSeparatingEdge(TriangleCorners<T> other, vector<T, 3> normal)
    {
        return IsBeyondEdge(a, b, other, normal) || IsBeyondEdge(b, c, other, normal) ||
               IsBeyondEdge(c, a, other, normal);
    }

    static bool IsBeyondEdge(vector<T, 3> start, vector<T, 3> end, TriangleCorners<T> other, vector<T, 3> normal)
    {
        vector<T, 3> inward = cross(normal, end - start);
        return dot(inward, other.a - start) < T(0.0) && dot(inward, other.b - start) < T(0.0) &&
               dot(inward, other.c - start) < T(0.0);
    }
}

int FindLoneCorner(vector<int, 3> sides)
{
    vector<int, 3> products = sides * sides.yzx;
    if (products.x > 0)
        return 2;
    if (products.y > 0)
        return 0;
    if (products.z > 0)
        return 1;
    return sides.x != 0 ? 0 : (sides.y != 0 ? 1 : 2);
}

int FindLoneSide(vector<int, 3> sides, int corner)
{
    int others = sides[(corner + 1) % 3] + sides[(corner + 2) % 3];
    return sides[corner] != 0 ? sides[corner] : -sign(others);
}

T MeasureOrientation<T : __BuiltinFloatingPointType>(vector<T, 3> a, vector<T, 3> b, vector<T, 3> c, vector<T, 3> d)
{
    return dot(cross(b - a, c - a), d - a);
}

bool IntersectCoplanarTriangles<T : __BuiltinFloatingPointType>(TriangleCorners<T> first, TriangleCorners<T> second)
{
    vector<T, 3> normal = first.FindNormal();
    bool winds_oppositely = dot(normal, second.FindNormal()) < T(0.0);
    vector<T, 3> second_normal = winds_oppositely ? -normal : normal;
    return !first.HasSeparatingEdge(second, normal) && !second.HasSeparatingEdge(first, second_normal);
}

bool IntersectTriangles<T : __BuiltinFloatingPointType>(TriangleCorners<T> first, TriangleCorners<T> second)
{
    vector<int, 3> first_sides = first.FindSides(second);
    if (abs(first_sides.x + first_sides.y + first_sides.z) == 3)
        return false;

    vector<int, 3> second_sides = second.FindSides(first);
    if (abs(second_sides.x + second_sides.y + second_sides.z) == 3)
        return false;

    bool is_coplanar = all(first_sides == 0) || all(second_sides == 0);
    if (is_coplanar)
        return IntersectCoplanarTriangles(first, second);

    int first_corner = FindLoneCorner(first_sides);
    int second_corner = FindLoneCorner(second_sides);
    TriangleCorners<T> first_lone = first.StartAt(first_corner);
    TriangleCorners<T> second_lone = second.StartAt(second_corner);
    if (FindLoneSide(first_sides, first_corner) < 0)
        second_lone = second_lone.Flip();
    if (FindLoneSide(second_sides, second_corner) < 0)
        first_lone = first_lone.Flip();

    return MeasureOrientation(first_lone.a, first_lone.b, second_lone.a, second_lone.b) <= T(0.0) &&
           MeasureOrientation(first_lone.a, first_lone.c, second_lone.c, second_lone.a) <= T(0.0);
}

bool IntersectTriTri<T : __BuiltinFloatingPointType>(vector<T, 3> v0,
                                                    vector<T, 3> v1,
                                                    vector<T, 3> v2,
                                                    vector<T, 3> u0,
                                                    vector<T, 3> u1,
                                                    vector<T, 3> u2)
{
    TriangleCorners<T> first = {v0, v1, v2};
    TriangleCorners<T> second = {u0, u1, u2};
    return IntersectTriangles(first, second);
}

}  // namespace chrono_compute
