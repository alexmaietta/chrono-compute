// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/math/Scalars.slang"
#include "chrono_compute/math/random/Random.slang"

namespace chrono_compute {

[Differentiable]
Vec2 PlaceOnCircle(float radius, float angle)
{
    Vec2 direction = Vec2(cos(angle), sin(angle));
    float length_correction = 1.5 - 0.5 * dot(direction, direction);
    return direction * (radius * length_correction);
}

[Differentiable]
Vec3 PlaceAtHeight(float z, float u)
{
    float radius = sqrt(max(1.0 - z * z, 0.0));
    Vec2 p = PlaceOnCircle(radius, 2.0 * float.getPi() * u);
    return Vec3(p.x, p.y, z);
}

[Differentiable]
Vec2 FindSquaredRadiusRange(float inner, float outer)
{
    float inner2 = inner * inner;
    float outer2 = outer * outer;
    return Vec2(min(inner2, outer2), max(inner2, outer2));
}

bool IsWithinSquaredRadii(float radius2, Vec2 range)
{
    static const float rounding = 1e-6;
    return radius2 >= range.x * (1.0 - rounding) && radius2 <= range.y * (1.0 + rounding);
}

bool IsWithinUnitBall(Vec3 p)
{
    return IsWithinSquaredRadii(dot(p, p), Vec2(0.0, 1.0));
}

[Differentiable]
Vec2 SampleUnitDisk(Vec2 u)
{
    float a = 2.0 * u.x - 1.0;
    float b = 2.0 * u.y - 1.0;
    bool at_center = a == 0.0 && b == 0.0;
    if (at_center)
        return Vec2(0.0);

    float quarter_pi = 0.25 * float.getPi();
    bool nearer_x_axis = abs(a) > abs(b);
    if (nearer_x_axis)
        return PlaceOnCircle(a, quarter_pi * (b / a));
    return PlaceOnCircle(b, 2.0 * quarter_pi - quarter_pi * (a / b));
}

Vec2 SampleUnitDisk(inout RandState state)
{
    return SampleUnitDisk(RandF2(state));
}

float EvalUnitDiskPdf(Vec2 p)
{
    bool inside = IsWithinSquaredRadii(dot(p, p), Vec2(0.0, 1.0));
    return inside ? 1.0 / float.getPi() : 0.0;
}

[Differentiable]
Vec2 SampleUnitRing(float u)
{
    return PlaceOnCircle(1.0, 2.0 * float.getPi() * u);
}

Vec2 SampleUnitRing(inout RandState state)
{
    return SampleUnitRing(RandF(state));
}

float EvalUnitRingPdf(Vec2 p)
{
    return dot(p, p) > 0.0 ? 0.5 / float.getPi() : 0.0;
}

[Differentiable]
Vec2 SampleRing(Vec2 u, float inner, float outer)
{
    Vec2 range = FindSquaredRadiusRange(inner, outer);
    float radius = sqrt(range.x + u.x * (range.y - range.x));
    return PlaceOnCircle(radius, 2.0 * float.getPi() * u.y);
}

Vec2 SampleRing(inout RandState state, float inner, float outer)
{
    return SampleRing(RandF2(state), inner, outer);
}

float EvalRingPdf(Vec2 p, float inner, float outer)
{
    Vec2 range = FindSquaredRadiusRange(inner, outer);
    bool has_area = range.y > range.x;
    if (!has_area || !IsWithinSquaredRadii(dot(p, p), range))
        return 0.0;
    return 1.0 / (float.getPi() * (range.y - range.x));
}

[Differentiable]
Vec3 SampleUnitSphereSurface(Vec2 u)
{
    return PlaceAtHeight(1.0 - 2.0 * u.x, u.y);
}

Vec3 SampleUnitSphereSurface(inout RandState state)
{
    return SampleUnitSphereSurface(RandF2(state));
}

float EvalUnitSphereSurfacePdf(Vec3 direction)
{
    return dot(direction, direction) > 0.0 ? 0.25 / float.getPi() : 0.0;
}

[Differentiable]
Vec3 SampleUnitHemisphereSurface(Vec2 u)
{
    return PlaceAtHeight(u.x, u.y);
}

Vec3 SampleUnitHemisphereSurface(inout RandState state)
{
    return SampleUnitHemisphereSurface(RandF2(state));
}

float EvalUnitHemisphereSurfacePdf(Vec3 direction)
{
    return direction.z >= 0.0 ? 0.5 / float.getPi() : 0.0;
}

[Differentiable]
Vec3 SampleCosineHemisphere(Vec2 u)
{
    Vec2 p = SampleUnitDisk(u);
    return Vec3(p.x, p.y, sqrt(max(1.0 - dot(p, p), 0.0)));
}

Vec3 SampleCosineHemisphere(inout RandState state)
{
    return SampleCosineHemisphere(RandF2(state));
}

[Differentiable]
float EvalCosineHemispherePdf(Vec3 direction)
{
    return max(direction.z, 0.0) / float.getPi();
}

[Differentiable]
Vec3 SampleUnitSphere(Vec3 u)
{
    return SampleUnitSphereSurface(u.xy) * Cbrt(u.z);
}

Vec3 SampleUnitSphere(inout RandState state)
{
    return SampleUnitSphere(RandF3(state));
}

float EvalUnitSpherePdf(Vec3 p)
{
    return IsWithinUnitBall(p) ? 0.75 / float.getPi() : 0.0;
}

[Differentiable]
Vec3 SampleUnitHemisphere(Vec3 u)
{
    return SampleUnitHemisphereSurface(u.xy) * Cbrt(u.z);
}

Vec3 SampleUnitHemisphere(inout RandState state)
{
    return SampleUnitHemisphere(RandF3(state));
}

float EvalUnitHemispherePdf(Vec3 p)
{
    return IsWithinUnitBall(p) && p.z >= 0.0 ? 1.5 / float.getPi() : 0.0;
}

[Differentiable]
Vec2 SampleUnitSquare(Vec2 u)
{
    return u - 0.5;
}

Vec2 SampleUnitSquare(inout RandState state)
{
    return SampleUnitSquare(RandF2(state));
}

float EvalUnitSquarePdf(Vec2 p)
{
    bool inside = abs(p.x) <= 0.5 && abs(p.y) <= 0.5;
    return inside ? 1.0 : 0.0;
}

[Differentiable]
Vec3 SampleUnitCube(Vec3 u)
{
    return u - 0.5;
}

Vec3 SampleUnitCube(inout RandState state)
{
    return SampleUnitCube(RandF3(state));
}

float EvalUnitCubePdf(Vec3 p)
{
    bool inside = abs(p.x) <= 0.5 && abs(p.y) <= 0.5 && abs(p.z) <= 0.5;
    return inside ? 1.0 : 0.0;
}

[Differentiable]
Vec2 SampleTriangle(Vec2 u)
{
    float root = sqrt(u.x);
    return Vec2(1.0 - root, root * u.y);
}

Vec2 SampleTriangle(inout RandState state)
{
    return SampleTriangle(RandF2(state));
}

[Differentiable]
float EvalTrianglePdf(Vec3 a, Vec3 b, Vec3 c)
{
    float twice_area = length(cross(b - a, c - a));
    return twice_area > 0.0 ? 2.0 / twice_area : 0.0;
}

}  // namespace chrono_compute
