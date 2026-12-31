// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/autodiff/GradCheck.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/tape/Tape.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/module/Launch.h"
#include "chrono_compute/runtime/module/Module.h"
#include "chrono_compute/spatial/mesh/Mesh.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

using MESH_gradients = DeviceTest;

constexpr const char* source = R"slang(
#include "chrono_compute/spatial/mesh/Mesh.slang"

static const float reach = 100.0f;

[Differentiable]
Vec3 LocateClosest(uint64_t mesh, MeshQueryPoint found)
{
    return MeshEvalPosition(mesh, found.face, found.u, found.v);
}

[Differentiable]
[shader("compute")]
[numthreads(64, 1, 1)]
void ProjectPoints(uniform uint64_t mesh,
                   uniform GradArrayView<Vec3> points,
                   uniform GradArrayView<Vec3> projections,
                   uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < Length(points))
        projections[i] = LocateClosest(mesh, MeshQueryPointNoSign(mesh, points[i], reach));
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void MeasureSignedDistances(uniform uint64_t mesh,
                            uniform GradArrayView<Vec3> points,
                            uniform GradArrayView<float> distances)
{
    Vec3 point = points[0];
    MeshQueryPoint by_rays = MeshQueryPoint(mesh, point, reach);
    MeshQueryPoint by_normal = MeshQueryPointSignNormal(mesh, point, reach);
    MeshQueryPoint by_parity = MeshQueryPointSignParity(mesh, point, reach);
    MeshQueryPoint by_winding = MeshQueryPointSignWindingNumber(mesh, point, reach);
    MeshQueryPoint furthest = MeshQueryFurthestPointNoSign(mesh, point, 0.0f);

    distances[0] = by_rays.sign * length(LocateClosest(mesh, by_rays) - point);
    distances[1] = by_normal.sign * length(LocateClosest(mesh, by_normal) - point);
    distances[2] = by_parity.sign * length(LocateClosest(mesh, by_parity) - point);
    distances[3] = by_winding.sign * length(LocateClosest(mesh, by_winding) - point);
    distances[4] = length(LocateClosest(mesh, furthest) - point);
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void CastRay(uniform uint64_t mesh,
             uniform GradArrayView<Vec3> ray,
             uniform GradArrayView<Vec3> outputs)
{
    MeshQueryRay hit = MeshQueryRay(mesh, ray[0], ray[1], reach);
    outputs[0] = Vec3(hit.t, hit.u, hit.v);
    outputs[1] = hit.normal;
    outputs[2] = MeshEvalVelocity(mesh, hit.face, hit.u, hit.v);
    outputs[3] = MeshEvalFaceNormal(mesh, hit.face);
    outputs[4] = MeshGetPoint(mesh, 1) + 2.0f * MeshGetVelocity(mesh, 2);
}

struct FarSide : HitFilter {
    bool Accepts(int face, FaceHit hit)
    {
        return hit.det < 0.0;
    }
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void CastFilteredRay(uniform uint64_t mesh,
                     uniform GradArrayView<Vec3> ray,
                     uniform GradArrayView<Vec3> outputs)
{
    MeshQueryRay hit = MeshQueryRay(mesh, ray[0], ray[1], reach, FarSide());
    outputs[0] = Vec3(hit.t, hit.u, hit.v);
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void MissEverything(uniform uint64_t mesh,
                    uniform GradArrayView<Vec3> ray,
                    uniform GradArrayView<float> outputs)
{
    static const float short_reach = 1.0e-3f;
    MeshQueryPoint closest = MeshQueryPointNoSign(mesh, ray[0], short_reach);
    MeshQueryRay hit = MeshQueryRay(mesh, ray[0], ray[1], short_reach);
    outputs[0] = closest.u + closest.v + hit.t + hit.u + hit.v + ray[0].x;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void Ignore(uniform uint64_t mesh)
{
}
)slang";

struct TrackedMesh {
    Array<Vec3> points;
    Array<Vec3> velocities;
};

Kernel GetKernel(const char* name)
{
    static const Module module(source);
    return module.GetKernel(name);
}

TrackedMesh TrackTetrahedron(const Stream& stream)
{
    const std::vector<Vec3> points = {
        {0.0f, 0.1f, 0.0f}, {1.0f, 0.0f, 0.2f}, {0.1f, 1.1f, 0.0f}, {0.0f, 0.2f, 1.0f}
    };
    const std::vector<Vec3> velocities = {
        {1.0f, 0.0f, 2.0f}, {0.0f, 3.0f, 1.0f}, {2.0f, 1.0f, 0.0f}, {1.0f, 1.0f, 4.0f}
    };
    return {
        Array<Vec3>(points, stream).WithGrad(stream),
        Array<Vec3>(velocities, stream).WithGrad(stream)
    };
}

Mesh BuildMesh(const AnyArray& points, const AnyArray& velocities, const Stream& stream)
{
    const std::vector<int32_t> faces = {0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3};
    MeshOptions options;
    options.velocities = Array<Vec3>(velocities);
    options.support_winding_number = true;
    return Mesh(Array<Vec3>(points), Array<int32_t>(faces, stream), stream, options);
}

void CheckKernel(
    const char* kernel,
    const std::vector<Vec3>& queries,
    const std::vector<int32_t>& output_shape,
    const DataType& output_dtype,
    const Stream& stream
)
{
    const auto run = [&](const std::vector<AnyArray>& inputs) {
        const Mesh mesh = BuildMesh(inputs[0], inputs[1], stream);
        const AnyArray outputs = Zeros(output_shape, output_dtype, stream).WithGrad(stream);
        Launch(GetKernel(kernel), {1, 1, 1}, {mesh, inputs[2], outputs}, stream);
        return std::vector<AnyArray>{outputs};
    };

    const TrackedMesh tracked = TrackTetrahedron(stream);
    const Array<Vec3> points = Array<Vec3>(queries, stream).WithGrad(stream);
    autodiff::GradCheck(run, {tracked.points, tracked.velocities, points}, stream);
}

}  // namespace

TEST_F(MESH_gradients, follow_the_closest_point_on_faces_edges_and_corners)
{
    const Vec3 near_face = {0.7f, 0.8f, 0.9f};
    const Vec3 near_edge = {0.5f, -0.6f, -0.7f};
    const Vec3 near_corner = {2.0f, -0.2f, 0.1f};

    CheckKernel(
        "ProjectPoints", {near_face, near_edge, near_corner}, {3}, dtype_for<Vec3>, GetStream()
    );
}

TEST_F(MESH_gradients, follow_distances_of_every_signed_query)
{
    CheckKernel(
        "MeasureSignedDistances", {{0.2f, 0.35f, 0.25f}}, {5}, dtype_for<float>, GetStream()
    );
}

TEST_F(MESH_gradients, follow_hits_velocities_and_normals)
{
    CheckKernel(
        "CastRay", {{1.0f, 1.2f, 1.1f}, {-0.6f, -0.7f, -0.65f}}, {5}, dtype_for<Vec3>, GetStream()
    );
}

TEST_F(MESH_gradients, follow_the_hit_a_filter_accepts)
{
    CheckKernel(
        "CastFilteredRay",
        {{1.0f, 1.2f, 1.1f}, {-0.6f, -0.7f, -0.65f}},
        {1},
        dtype_for<Vec3>,
        GetStream()
    );
}

TEST_F(MESH_gradients, are_zero_for_queries_that_find_nothing)
{
    CheckKernel(
        "MissEverything",
        {{2.0f, 2.0f, 2.0f}, {1.0f, 0.0f, 0.0f}},
        {1},
        dtype_for<float>,
        GetStream()
    );
}

TEST_F(MESH_gradients, are_kept_alive_and_cleared_with_the_mesh_given_to_a_launch)
{
    const Stream stream = GetStream();
    const TrackedMesh tracked = TrackTetrahedron(stream);
    const Array<Vec3> point =
        Array<Vec3>(std::vector<Vec3>{{2.0f, -0.2f, 0.1f}}, stream).WithGrad(stream);
    const Array<Vec3> projection = Zeros<Vec3>({1}, stream).WithGrad(stream);
    Tape tape;
    {
        const ScopedTape recording(tape);
        const Mesh mesh = BuildMesh(tracked.points, tracked.velocities, stream);
        Launch(GetKernel("ProjectPoints"), {1, 1, 1}, {mesh, point, projection}, stream);
    }
    const auto play = [&] {
        tape.Backward({{projection, OnesLike(projection, stream)}});
        return tracked.points.GetGrad()->List(stream)[1].x;
    };

    EXPECT_EQ(play(), 1.0f);
    tape.Zero();
    EXPECT_EQ(play(), 1.0f);
}

TEST_F(MESH_gradients, refuse_a_kernel_that_would_lose_them)
{
    const TrackedMesh tracked = TrackTetrahedron(GetStream());
    const Mesh mesh = BuildMesh(tracked.points, tracked.velocities, GetStream());
    Tape tape;
    const ScopedTape recording(tape);

    EXPECT_THROW(Launch(GetKernel("Ignore"), {1, 1, 1}, {mesh}, GetStream()), ArgumentError);
    EXPECT_NO_THROW(Launch(GetKernel("Ignore"), {1, 1, 1}, {mesh.GetId()}, GetStream()));
}
