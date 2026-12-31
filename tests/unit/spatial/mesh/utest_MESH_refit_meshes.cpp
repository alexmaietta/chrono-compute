// SPDX-License-Identifier: BSD-3-Clause

#include <cstddef>
#include <vector>

#include <gtest/gtest.h>

#include "MeshTest.h"
#include "PointQueryKind.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/spatial/mesh/Mesh.h"

using namespace mesh_test;

namespace {

struct MeshCase {
    Triangles triangles;
    MeshOptions options;
};

MeshOptions ChooseOptions(bool supports_winding_number, int32_t leaf_size)
{
    MeshOptions options;
    options.support_winding_number = supports_winding_number;
    options.bvh_leaf_size = leaf_size;
    return options;
}

std::vector<MeshCase> ListCases()
{
    const Triangles triangle = {
        {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}}, {0, 1, 2}
    };
    Triangles spheres = MakeSphere();
    spheres.AddSphere({0.8f, 0.0f, 0.0f});
    return {
        {MakeSphere(), ChooseOptions(false, 4)},
        {spheres, ChooseOptions(true, 4)},
        {triangle, ChooseOptions(false, 1)},
        {{}, ChooseOptions(false, 4)},
        {MakeSphere(), ChooseOptions(true, 1)},
    };
}

std::vector<Vec3> Stretch(std::vector<Vec3> points)
{
    for (Vec3& point : points)
        point = {1.5f * point.x + 0.2f, point.y, 0.7f * point.z};
    return points;
}

class MESH_refit_meshes : public MeshTest {
  protected:
    static std::vector<Mesh> BuildMeshes(const std::vector<MeshCase>& cases)
    {
        std::vector<Mesh> meshes;
        for (const MeshCase& mesh : cases)
            meshes.push_back(BuildMesh(mesh.triangles, mesh.options));
        return meshes;
    }

    static void StretchPoints(const std::vector<Mesh>& meshes, const std::vector<MeshCase>& cases)
    {
        for (size_t mesh = 0; mesh < meshes.size(); ++mesh)
        {
            Array<Vec3> points = meshes[mesh].GetPoints();
            points.Assign(Stretch(cases[mesh].triangles.points), GetStream());
        }
    }

    static void ExpectSameAnswers(const Mesh& mesh, const Mesh& expected)
    {
        constexpr float limit = 10.0f;
        const Samples samples = DrawSamples(11);
        const PointQueryKind kind = mesh.SupportsWindingNumber()
                                        ? PointQueryKind::SignByWindingNumber
                                        : PointQueryKind::SignByNormal;
        const auto query = [&](const Mesh& target) {
            return ListComponents(QueryPoints(target, samples.points, limit, kind));
        };
        EXPECT_EQ(query(mesh), query(expected));
        EXPECT_EQ(
            ListComponents(CastRays(mesh, samples).hits),
            ListComponents(CastRays(expected, samples).hits)
        );
    }
};

}  // namespace

TEST_F(MESH_refit_meshes, refits_a_batch_like_each_mesh_alone)
{
    const std::vector<MeshCase> cases = ListCases();
    const std::vector<Mesh> batched = BuildMeshes(cases);
    std::vector<Mesh> alone = BuildMeshes(cases);
    StretchPoints(batched, cases);
    StretchPoints(alone, cases);

    RefitMeshes(batched, GetStream());
    for (Mesh& mesh : alone)
        mesh.Refit(GetStream());

    for (size_t mesh = 0; mesh < cases.size(); ++mesh)
    {
        SCOPED_TRACE(testing::Message() << "mesh " << mesh);
        ExpectSameAnswers(batched[mesh], alone[mesh]);
        EXPECT_EQ(batched[mesh].GetRevision(), 1u);
        EXPECT_EQ(batched[mesh].GetTopologyRevision(), 0u);
    }
}

TEST_F(MESH_refit_meshes, replays_a_captured_refit_like_an_eager_one)
{
    const std::vector<MeshCase> cases = ListCases();
    const std::vector<Mesh> replayed = BuildMeshes(cases);
    const std::vector<Mesh> eager = BuildMeshes(cases);

    CaptureBegin(GetStream());
    RefitMeshes(replayed, GetStream());
    const Graph graph = CaptureEnd(GetStream());
    StretchPoints(replayed, cases);
    StretchPoints(eager, cases);
    CaptureLaunch(graph, GetStream());
    RefitMeshes(eager, GetStream());

    for (size_t mesh = 0; mesh < cases.size(); ++mesh)
    {
        SCOPED_TRACE(testing::Message() << "mesh " << mesh);
        ExpectSameAnswers(replayed[mesh], eager[mesh]);
    }
}

TEST_F(MESH_refit_meshes, refits_a_batch_of_one)
{
    const std::vector<MeshCase> cases = {ListCases().front()};
    const std::vector<Mesh> batched = BuildMeshes(cases);
    std::vector<Mesh> alone = BuildMeshes(cases);
    StretchPoints(batched, cases);
    StretchPoints(alone, cases);

    RefitMeshes(batched, GetStream());
    alone.front().Refit(GetStream());

    ExpectSameAnswers(batched.front(), alone.front());
}

TEST_F(MESH_refit_meshes, rejects_a_mesh_listed_twice)
{
    const Mesh mesh = BuildMesh(MakeSphere());

    EXPECT_THROW(RefitMeshes({mesh, mesh}, GetStream()), ArgumentError);
    EXPECT_EQ(mesh.GetRevision(), 0u);
}
