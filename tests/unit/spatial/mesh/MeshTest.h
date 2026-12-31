// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <random>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "PointQueryKind.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/spatial/mesh/Mesh.h"
#include "support/DeviceTest.h"
#include "utest_MESH_mesh_kernels.h"

namespace mesh_test {

using namespace chrono_compute;

inline constexpr int32_t ring_count = 8;
inline constexpr int32_t segment_count = 12;
inline constexpr int32_t sample_count = 64;
inline constexpr float pi = 3.14159265358979f;
inline constexpr float infinity = INFINITY;
inline constexpr float distance_tolerance = 1.0e-5f;

inline Vec3 Add(const Vec3& a, const Vec3& b)
{
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

inline Vec3 Subtract(const Vec3& a, const Vec3& b)
{
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

inline Vec3 Scale(const Vec3& a, float factor)
{
    return {a.x * factor, a.y * factor, a.z * factor};
}

inline float Dot(const Vec3& a, const Vec3& b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3 Cross(const Vec3& a, const Vec3& b)
{
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

struct Triangles {
    std::vector<Vec3> points;
    std::vector<int32_t> indices;

    Vec3 Corner(size_t face, size_t corner) const
    {
        return points[static_cast<size_t>(indices[3 * face + corner])];
    }

    size_t CountFaces() const
    {
        return indices.size() / 3;
    }

    void AddFace(int32_t a, int32_t b, int32_t c, const Vec3& center)
    {
        const Vec3 corner_a = points[static_cast<size_t>(a)];
        const Vec3 normal = Cross(
            Subtract(points[static_cast<size_t>(b)], corner_a),
            Subtract(points[static_cast<size_t>(c)], corner_a)
        );
        const bool faces_inward = Dot(normal, Subtract(corner_a, center)) < 0.0f;
        indices.insert(indices.end(), {a, faces_inward ? c : b, faces_inward ? b : c});
    }

    void AddSphere(const Vec3& center)
    {
        const int32_t first = static_cast<int32_t>(points.size());
        points.push_back(Add(center, {0.0f, 0.0f, 1.0f}));
        for (int32_t ring = 1; ring < ring_count; ++ring)
        {
            const float polar = pi * static_cast<float>(ring) / ring_count;
            for (int32_t segment = 0; segment < segment_count; ++segment)
            {
                const float azimuth = 2.0f * pi * static_cast<float>(segment) / segment_count;
                const Vec3 offset = {
                    std::sin(polar) * std::cos(azimuth),
                    std::sin(polar) * std::sin(azimuth),
                    std::cos(polar)
                };
                points.push_back(Add(center, offset));
            }
        }
        points.push_back(Add(center, {0.0f, 0.0f, -1.0f}));

        const auto point = [&](int32_t ring, int32_t segment) {
            return first + 1 + (ring - 1) * segment_count + segment % segment_count;
        };
        const int32_t south = static_cast<int32_t>(points.size()) - 1;
        for (int32_t segment = 0; segment < segment_count; ++segment)
        {
            AddFace(first, point(1, segment), point(1, segment + 1), center);
            AddFace(
                south, point(ring_count - 1, segment), point(ring_count - 1, segment + 1), center
            );
            for (int32_t ring = 1; ring + 1 < ring_count; ++ring)
            {
                AddFace(
                    point(ring, segment),
                    point(ring + 1, segment),
                    point(ring + 1, segment + 1),
                    center
                );
                AddFace(
                    point(ring, segment),
                    point(ring + 1, segment + 1),
                    point(ring, segment + 1),
                    center
                );
            }
        }
    }
};

inline bool OverlapsBox(
    const Triangles& triangles,
    size_t face,
    const Vec3& center,
    float half_size
)
{
    for (int axis = 0; axis < 3; ++axis)
    {
        const auto coordinate = [axis](const Vec3& value) {
            return axis == 0 ? value.x : (axis == 1 ? value.y : value.z);
        };
        const float a = coordinate(triangles.Corner(face, 0));
        const float b = coordinate(triangles.Corner(face, 1));
        const float c = coordinate(triangles.Corner(face, 2));
        const bool is_apart = std::min({a, b, c}) > coordinate(center) + half_size ||
                              std::max({a, b, c}) < coordinate(center) - half_size;
        if (is_apart)
            return false;
    }
    return true;
}

inline std::vector<float> ListComponents(const std::vector<Vec4>& values)
{
    std::vector<float> components;
    for (const Vec4& value : values)
        components.insert(components.end(), {value.x, value.y, value.z, value.w});
    return components;
}

inline Triangles MakeSphere()
{
    Triangles sphere;
    sphere.AddSphere({0.0f, 0.0f, 0.0f});
    return sphere;
}

struct Samples {
    std::vector<Vec3> points;
    std::vector<Vec3> directions;
    std::vector<bool> is_inside;
};

inline Samples DrawSamples(uint32_t seed)
{
    std::mt19937 generator(seed);
    const auto draw = [&](float low, float high) {
        return low + (high - low) * static_cast<float>(generator() % 4096) / 4096.0f;
    };
    const auto draw_direction = [&] {
        const float polar = std::acos(draw(-1.0f, 1.0f));
        const float azimuth = draw(0.0f, 2.0f * pi);
        return Vec3{
            std::sin(polar) * std::cos(azimuth),
            std::sin(polar) * std::sin(azimuth),
            std::cos(polar)
        };
    };

    Samples samples;
    for (int32_t i = 0; i < sample_count; ++i)
    {
        const bool is_inside = i % 2 == 0;
        const float radius = is_inside ? draw(0.0f, 0.7f) : draw(1.15f, 1.6f);
        samples.points.push_back(Scale(draw_direction(), radius));
        samples.directions.push_back(draw_direction());
        samples.is_inside.push_back(is_inside);
    }
    return samples;
}

class MeshTest : public DeviceTest {
  protected:
    static Mesh BuildMesh(const Triangles& triangles, MeshOptions options = {})
    {
        return Mesh(
            Array<Vec3>(triangles.points, GetStream()),
            Array<int32_t>(triangles.indices, GetStream()),
            GetStream(),
            std::move(options)
        );
    }

    static Array<Vec3> Upload(const std::vector<Vec3>& values)
    {
        return Array<Vec3>(values, GetStream());
    }

    static std::vector<Vec4> QueryPoints(
        const Mesh& mesh,
        const std::vector<Vec3>& points,
        float limit,
        PointQueryKind kind
    )
    {
        const Array<Vec4> found = Zeros<Vec4>({sample_count}, GetStream());
        Launch(
            mesh_test::QueryPoints,
            {sample_count, 1, 1},
            {mesh.GetId(), Upload(points), limit, static_cast<int32_t>(kind), found},
            GetStream()
        );
        return found.List(GetStream());
    }

    static int32_t CountFaces(const Mesh& mesh)
    {
        return static_cast<int32_t>(mesh.GetIndices().GetSize() / 3);
    }

    static std::vector<Vec3> MeasureFaces(const Mesh& mesh, const std::vector<Vec3>& points)
    {
        const int32_t face_count = CountFaces(mesh);
        const auto measures = Zeros<Vec3, 2>({sample_count, face_count}, GetStream());
        Launch(
            mesh_test::MeasureFaces,
            {sample_count, static_cast<uint32_t>(face_count), 1},
            {mesh.GetId(), Upload(points), measures},
            GetStream()
        );
        return measures.List(GetStream());
    }

    static std::vector<Vec4> MeasureByBruteForce(const Mesh& mesh, const std::vector<Vec3>& points)
    {
        constexpr float accuracy = 3.0f;
        const auto windings = Zeros<float>({sample_count}, GetStream());
        if (mesh.SupportsWindingNumber())
            Launch(
                mesh_test::FindWindingNumbers,
                {sample_count, 1, 1},
                {mesh.GetId(), Upload(points), accuracy, windings},
                GetStream()
            );

        const size_t face_count = static_cast<size_t>(CountFaces(mesh));
        const std::vector<Vec3> faces = MeasureFaces(mesh, points);
        const std::vector<float> approximations = windings.List(GetStream());
        std::vector<Vec4> measures;
        for (size_t row = 0; row < sample_count; ++row)
        {
            Vec4 measure = {infinity, 0.0f, 0.0f, approximations[row]};
            for (size_t face = 0; face < face_count; ++face)
            {
                const Vec3 value = faces[row * face_count + face];
                measure.x = std::min(measure.x, value.x);
                measure.y = std::max(measure.y, value.y);
                measure.z += value.z;
            }
            measures.push_back(measure);
        }
        return measures;
    }

    struct Rays {
        std::vector<Vec4> hits;
        std::vector<Vec4> normals;
        std::vector<Vec2i> tallies;
    };

    static Rays CastRays(const Mesh& mesh, const Samples& samples, int32_t group = -1)
    {
        const Array<Vec4> hits = Zeros<Vec4>({sample_count}, GetStream());
        const Array<Vec4> normals = Zeros<Vec4>({sample_count}, GetStream());
        const Array<Vec2i> tallies = Zeros<Vec2i>({sample_count}, GetStream());
        Launch(
            mesh_test::CastRays,
            {sample_count, 1, 1},
            {mesh.GetId(),
             Upload(samples.points),
             Upload(samples.directions),
             infinity,
             group,
             hits,
             normals,
             tallies},
            GetStream()
        );
        return {hits.List(GetStream()), normals.List(GetStream()), tallies.List(GetStream())};
    }

    static Rays CastRaysByBruteForce(
        const Mesh& mesh,
        const Samples& samples,
        const std::function<bool(int32_t face)>& accepts = [](int32_t) { return true; }
    )
    {
        const int32_t face_count = CountFaces(mesh);
        const auto distances = Zeros<float, 2>({sample_count, face_count}, GetStream());
        Launch(
            mesh_test::IntersectFaces,
            {sample_count, static_cast<uint32_t>(face_count), 1},
            {mesh.GetId(), Upload(samples.points), Upload(samples.directions), distances},
            GetStream()
        );

        const std::vector<float> values = distances.List(GetStream());
        Rays rays;
        for (size_t row = 0; row < sample_count; ++row)
        {
            Vec4 nearest = {-1.0f, -1.0f, 0.0f, 0.0f};
            int32_t crossings = 0;
            for (int32_t face = 0; face < face_count; ++face)
            {
                const float t =
                    values[row * static_cast<size_t>(face_count) + static_cast<size_t>(face)];
                if (t < 0.0f || !accepts(face))
                    continue;
                ++crossings;
                if (nearest.x < 0.0f || t < nearest.y)
                    nearest = {static_cast<float>(face), t, 0.0f, 0.0f};
            }
            rays.hits.push_back(nearest);
            rays.tallies.push_back({crossings > 0 ? 1 : 0, crossings});
        }
        return rays;
    }
};

}  // namespace mesh_test
