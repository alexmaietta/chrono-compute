// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "MeshTest.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/spatial/mesh/Mesh.h"

using namespace mesh_test;

namespace {

constexpr int32_t group_count = 3;

std::vector<Vec3> ShufflePoints(const std::vector<Vec3>& points)
{
    constexpr size_t stride = 7;
    std::vector<Vec3> shuffled;
    for (size_t point = 0; point < points.size(); ++point)
        shuffled.push_back(points[point * stride % points.size()]);
    return shuffled;
}

class MESH_growth : public MeshTest {
  protected:
    static MeshOptions TrackGroups(const Triangles& triangles)
    {
        std::vector<int32_t> groups;
        for (size_t face = 0; face < triangles.CountFaces(); ++face)
            groups.push_back(static_cast<int32_t>(face % group_count));

        MeshOptions options;
        options.groups = Array<int32_t>(groups, GetStream());
        options.group_count = group_count;
        options.track_growth = true;
        return options;
    }

    static std::vector<float> ListGrowth(const Mesh& mesh)
    {
        const Array<float> growth = Zeros<float, 1>(mesh.GetGroupRoots()->GetShape(), GetStream());
        mesh.MeasureGrowth(growth, GetStream());
        return growth.List(GetStream());
    }
};

}  // namespace

TEST_F(MESH_growth, rises_with_refits_and_starts_again_at_a_rebuild)
{
    const Triangles sphere = MakeSphere();
    Mesh mesh = BuildMesh(sphere, TrackGroups(sphere));
    const std::vector<float> unchanged(group_count, 1.0f);
    EXPECT_EQ(ListGrowth(mesh), unchanged);

    mesh.SetPoints(Upload(ShufflePoints(sphere.points)), GetStream());
    for (const float growth : ListGrowth(mesh))
        EXPECT_GT(growth, 1.0f);

    mesh.Rebuild(GetStream());
    EXPECT_EQ(ListGrowth(mesh), unchanged);
}

TEST_F(MESH_growth, keeps_tracking_through_a_new_topology)
{
    const Triangles sphere = MakeSphere();
    Mesh mesh = BuildMesh(sphere, TrackGroups(sphere));

    MeshTopologyOptions options;
    options.groups = Zeros<int32_t>({static_cast<int32_t>(sphere.CountFaces())}, GetStream());
    const Array<int32_t> indices(sphere.indices, GetStream());
    mesh.SetTopology(Upload(sphere.points), indices, GetStream(), options);
    EXPECT_TRUE(mesh.TracksGrowth());
    EXPECT_EQ(mesh.GetGroupCount(), group_count);
    EXPECT_EQ(ListGrowth(mesh), std::vector<float>(group_count, 1.0f));

    options.group_count = 1;
    mesh.SetTopology(Upload(sphere.points), indices, GetStream(), options);
    EXPECT_EQ(ListGrowth(mesh), std::vector<float>{1.0f});
}

TEST_F(MESH_growth, needs_refit_support)
{
    MeshOptions options;
    options.track_growth = true;
    options.support_refit = false;

    EXPECT_THROW(BuildMesh(MakeSphere(), options), ArgumentError);
}
