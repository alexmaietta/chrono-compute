// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include "MeshTest.h"
#include "PointQueryKind.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/device/MemoryReport.h"
#include "chrono_compute/spatial/mesh/Mesh.h"

using namespace mesh_test;

namespace {

Triangles ReverseFaces(const Triangles& triangles)
{
    Triangles reversed = {triangles.points, {}};
    for (size_t face = triangles.CountFaces(); face-- > 0;)
    {
        const auto first = triangles.indices.begin() + static_cast<ptrdiff_t>(3 * face);
        reversed.indices.insert(reversed.indices.end(), first, first + 3);
    }
    for (Vec3& point : reversed.points)
        point = Add(point, {0.4f, 0.0f, 0.0f});
    return reversed;
}

MeshOptions SupportEverything()
{
    MeshOptions options;
    options.support_winding_number = true;
    options.support_point_ranges = true;
    return options;
}

struct Pair {
    Triangles triangles;
    std::vector<int32_t> groups;
};

Pair MakePair(float distance)
{
    Pair pair;
    pair.triangles.AddSphere({0.0f, 0.0f, 0.0f});
    const size_t first_count = pair.triangles.CountFaces();
    pair.triangles.AddSphere({distance, 0.3f, 0.2f});
    for (size_t face = 0; face < pair.triangles.CountFaces(); ++face)
        pair.groups.push_back(face < first_count ? 0 : 1);
    return pair;
}

class MESH_rebuild : public MeshTest {
  protected:
    static Mesh BuildPair(const Pair& pair)
    {
        MeshOptions options;
        options.support_winding_number = true;
        options.groups = Array<int32_t>(pair.groups, GetStream());
        options.group_count = 2;
        return BuildMesh(pair.triangles, options);
    }

    static void ExpectSameAnswers(const Mesh& mesh, const Mesh& expected, const Samples& samples)
    {
        constexpr float limit = 10.0f;
        const auto query = [&](const Mesh& target) {
            return ListComponents(
                QueryPoints(target, samples.points, limit, PointQueryKind::SignByWindingNumber)
            );
        };
        EXPECT_EQ(query(mesh), query(expected));
        EXPECT_EQ(
            ListComponents(CastRays(mesh, samples).hits),
            ListComponents(CastRays(expected, samples).hits)
        );
    }
};

}  // namespace

TEST_F(MESH_rebuild, rebuilds_in_place_like_a_new_mesh)
{
    const Triangles target = ReverseFaces(MakeSphere());
    const Samples samples = DrawSamples(8);

    for (const BvhConstructor constructor : {BvhConstructor::Lbvh, BvhConstructor::Sah})
    {
        SCOPED_TRACE(testing::Message() << "constructor " << static_cast<int>(constructor));
        MeshOptions options = SupportEverything();
        options.bvh_constructor = constructor;
        Mesh mesh = BuildMesh(MakeSphere(), options);
        Mesh expected = BuildMesh(target, options);
        const uint64_t id = mesh.GetId();

        Array<Vec3> points = mesh.GetPoints();
        Array<int32_t> indices(mesh.GetIndices());
        points.Assign(target.points, GetStream());
        indices.Assign(target.indices, GetStream());
        mesh.Rebuild(GetStream(), constructor);

        ExpectSameAnswers(mesh, expected, samples);
        EXPECT_EQ(mesh.GetId(), id);
        EXPECT_EQ(mesh.GetRevision(), 1u);
        EXPECT_EQ(mesh.GetTopologyRevision(), 1u);

        const Array<Vec3> moved = Upload({{0.0f, 0.0f, 2.0f}, {0.5f, 0.0f, 1.5f}});
        mesh.SetPointRange(0, moved, GetStream());
        expected.SetPointRange(0, moved, GetStream());
        ExpectSameAnswers(mesh, expected, samples);
        EXPECT_EQ(mesh.GetTopologyRevision(), 1u);
    }
}

TEST_F(MESH_rebuild, replays_a_captured_rebuild_like_an_eager_one)
{
    const Triangles target = ReverseFaces(MakeSphere());
    Mesh mesh = BuildMesh(MakeSphere(), SupportEverything());

    CaptureBegin(GetStream());
    mesh.Rebuild(GetStream());
    const Graph graph = CaptureEnd(GetStream());
    Array<Vec3> points = mesh.GetPoints();
    Array<int32_t> indices(mesh.GetIndices());
    points.Assign(target.points, GetStream());
    indices.Assign(target.indices, GetStream());
    CaptureLaunch(graph, GetStream());

    ExpectSameAnswers(mesh, BuildMesh(target, SupportEverything()), DrawSamples(9));
}

TEST_F(MESH_rebuild, answers_the_same_without_its_refit_data)
{
    const Triangles sphere = MakeSphere();
    std::vector<int32_t> groups(sphere.CountFaces());
    for (size_t face = 0; face < groups.size(); ++face)
        groups[face] = static_cast<int32_t>(face % 3);
    const Samples samples = DrawSamples(11);

    for (const BvhConstructor constructor : {BvhConstructor::Lbvh, BvhConstructor::Sah})
    {
        SCOPED_TRACE(testing::Message() << "constructor " << static_cast<int>(constructor));
        MeshOptions options;
        options.support_winding_number = true;
        options.bvh_constructor = constructor;
        options.groups = Array<int32_t>(groups, GetStream());
        const Mesh expected = BuildMesh(sphere, options);
        options.support_refit = false;
        const Mesh mesh = BuildMesh(sphere, options);
        GetDevice().Synchronize();

        EXPECT_FALSE(mesh.SupportsRefit());
        ExpectSameAnswers(mesh, expected, samples);
        for (const int32_t group : {0, 2, 5})
            EXPECT_EQ(
                ListComponents(CastRays(mesh, samples, group).hits),
                ListComponents(CastRays(expected, samples, group).hits)
            );
        const auto sign_by_normal = [&](const Mesh& target) {
            constexpr float limit = 10.0f;
            return ListComponents(
                QueryPoints(target, samples.points, limit, PointQueryKind::SignByNormal)
            );
        };
        EXPECT_EQ(sign_by_normal(mesh), sign_by_normal(expected));
    }
}

TEST_F(MESH_rebuild, frees_what_only_a_refit_needs)
{
    const Triangles sphere = MakeSphere();
    const auto measure = [&](bool support_refit) {
        GetDevice().Synchronize();
        const size_t before = GetDevice().GetMemoryReport().used_memory;
        MeshOptions options;
        options.support_refit = support_refit;
        const Mesh mesh = BuildMesh(sphere, options);
        GetDevice().Synchronize();
        return GetDevice().GetMemoryReport().used_memory - before;
    };

    const size_t refittable = measure(true);
    const size_t fixed = measure(false);

    constexpr size_t least_bytes_per_face = 60;
    EXPECT_GE(refittable, fixed + least_bytes_per_face * sphere.CountFaces());
}

TEST_F(MESH_rebuild, only_takes_new_topology_without_refit_data)
{
    const Triangles target = ReverseFaces(MakeSphere());
    MeshOptions options;
    options.support_winding_number = true;
    options.support_refit = false;
    Mesh mesh = BuildMesh(MakeSphere(), options);
    MeshOptions contradictory = SupportEverything();
    contradictory.support_refit = false;

    EXPECT_THROW(mesh.Refit(GetStream()), ArgumentError);
    EXPECT_THROW(mesh.Rebuild(GetStream()), ArgumentError);
    EXPECT_THROW(mesh.SetPoints(Upload(target.points), GetStream()), ArgumentError);
    EXPECT_THROW(RefitMeshes({mesh}, GetStream()), ArgumentError);
    EXPECT_THROW(BuildMesh(target, contradictory), ArgumentError);
    EXPECT_EQ(mesh.GetRevision(), 0u);

    mesh.SetTopology(
        Upload(target.points), Array<int32_t>(target.indices, GetStream()), GetStream()
    );
    EXPECT_FALSE(mesh.SupportsRefit());
    ExpectSameAnswers(mesh, BuildMesh(target, options), DrawSamples(12));
}

TEST_F(MESH_rebuild, replays_a_captured_build_without_refit_data_like_an_eager_one)
{
    const Triangles sphere = MakeSphere();
    const Triangles target = ReverseFaces(sphere);
    Array<Vec3> points = Upload(sphere.points);
    const Array<int32_t> indices(sphere.indices, GetStream());
    MeshOptions options;
    options.support_winding_number = true;
    options.support_refit = false;

    CaptureBegin(GetStream());
    const Mesh mesh(points, indices, GetStream(), options);
    const Graph graph = CaptureEnd(GetStream());
    CaptureLaunch(graph, GetStream());
    points.Assign(target.points, GetStream());
    CaptureLaunch(graph, GetStream());

    ExpectSameAnswers(mesh, BuildMesh({target.points, sphere.indices}, options), DrawSamples(13));
}

TEST_F(MESH_rebuild, reads_short_indices_at_any_offset)
{
    const Triangles sphere = MakeSphere();
    std::vector<uint16_t> shorts = {0xffff};
    shorts.insert(shorts.end(), sphere.indices.begin(), sphere.indices.end());
    const Array<uint16_t> padded(shorts, GetStream());
    Mesh mesh(
        Upload(sphere.points), padded[ArraySlice{1, std::nullopt}], GetStream(), SupportEverything()
    );
    Mesh expected = BuildMesh(sphere, SupportEverything());
    const Samples samples = DrawSamples(14);

    ExpectSameAnswers(mesh, expected, samples);

    const Array<Vec3> moved = Upload({{0.0f, 0.0f, 2.0f}, {0.5f, 0.0f, 1.5f}});
    mesh.SetPointRange(0, moved, GetStream());
    expected.SetPointRange(0, moved, GetStream());
    ExpectSameAnswers(mesh, expected, samples);
}

TEST_F(MESH_rebuild, rejects_indices_of_other_types)
{
    const Array<Vec3> points = Upload(MakeSphere().points);

    EXPECT_THROW(
        Mesh(points, Array<float>({0.0f, 1.0f, 2.0f}, GetStream()), GetStream()), ArgumentError
    );
    EXPECT_THROW(Mesh(points, Zeros<int32_t, 2>({1, 3}, GetStream()), GetStream()), ArgumentError);
}

TEST_F(MESH_rebuild, takes_topology_of_another_size)
{
    const Samples samples = DrawSamples(10);
    Triangles spheres = MakeSphere();
    spheres.AddSphere({0.8f, 0.0f, 0.0f});
    Mesh mesh = BuildMesh(MakeSphere(), SupportEverything());
    const Mesh copy = mesh;
    const uint64_t id = mesh.GetId();

    for (const Triangles& target : {spheres, MakeSphere()})
    {
        mesh.SetTopology(
            Upload(target.points), Array<int32_t>(target.indices, GetStream()), GetStream()
        );
        ExpectSameAnswers(copy, BuildMesh(target, SupportEverything()), samples);
    }

    EXPECT_EQ(mesh.GetId(), id);
    EXPECT_TRUE(mesh.SupportsPointRanges());
    EXPECT_EQ(copy.GetRevision(), 2u);
    EXPECT_EQ(copy.GetTopologyRevision(), 2u);
}

TEST_F(MESH_rebuild, keeps_velocities_and_groups_only_while_they_fit)
{
    const Triangles sphere = MakeSphere();
    Triangles spheres = sphere;
    spheres.AddSphere({4.0f, 0.0f, 0.0f});
    const auto make_velocities = [](const Triangles& triangles) {
        return Zeros<Vec3>({static_cast<int32_t>(triangles.points.size())}, GetStream());
    };
    const auto make_groups = [](const Triangles& triangles) {
        return Zeros<int32_t>({static_cast<int32_t>(triangles.CountFaces())}, GetStream());
    };
    MeshOptions options;
    options.velocities = make_velocities(sphere);
    options.groups = make_groups(sphere);
    Mesh mesh = BuildMesh(sphere, options);
    const auto set_topology = [&](const Triangles& target, const MeshTopologyOptions& replaced) {
        mesh.SetTopology(
            Upload(target.points),
            Array<int32_t>(target.indices, GetStream()),
            GetStream(),
            replaced
        );
    };

    set_topology(ReverseFaces(sphere), {});
    EXPECT_EQ(mesh.GetVelocities()->GetPtr().address, options.velocities->GetPtr().address);
    EXPECT_EQ(mesh.GetGroups()->GetPtr().address, options.groups->GetPtr().address);
    EXPECT_THROW(set_topology(spheres, {}), ArgumentError);
    EXPECT_THROW(set_topology(spheres, {make_velocities(spheres), {}}), ArgumentError);
    EXPECT_EQ(mesh.GetPoints().GetSize(), sphere.points.size());

    set_topology(spheres, {make_velocities(spheres), make_groups(spheres)});
    EXPECT_EQ(mesh.GetGroups()->GetSize(), spheres.CountFaces());
}

TEST_F(MESH_rebuild, refuses_to_capture_new_topology)
{
    Mesh mesh = BuildMesh(MakeSphere());

    const ScopedCapture capture(GetStream());

    EXPECT_THROW(
        mesh.SetTopology(mesh.GetPoints(), mesh.GetIndices(), GetStream()), UnsupportedError
    );
}

TEST_F(MESH_rebuild, keeps_the_constructor_it_was_built_with)
{
    MeshOptions options;
    options.bvh_constructor = BvhConstructor::Sah;
    Mesh mesh = BuildMesh(MakeSphere(), options);

    mesh.Rebuild(GetStream());
    EXPECT_EQ(mesh.GetBvhConstructor(), BvhConstructor::Sah);

    mesh.SetTopology(mesh.GetPoints(), mesh.GetIndices(), GetStream());
    EXPECT_EQ(mesh.GetBvhConstructor(), BvhConstructor::Sah);
}

TEST_F(MESH_rebuild, updates_only_the_chosen_groups)
{
    const Pair near_pair = MakePair(0.5f);
    const Pair far_pair = MakePair(1.2f);
    const Samples samples = DrawSamples(21);
    const Array<Bool> second(std::vector<Bool>{false, true}, GetStream());
    Mesh whole = BuildPair(near_pair);
    Mesh chosen = BuildPair(near_pair);

    Array<Vec3>(whole.GetPoints()).Assign(far_pair.triangles.points, GetStream());
    Array<Vec3>(chosen.GetPoints()).Assign(far_pair.triangles.points, GetStream());
    whole.Refit(GetStream());
    chosen.RefitGroups(second, GetStream());
    ExpectSameAnswers(chosen, whole, samples);

    chosen.RebuildGroups(second, GetStream());
    EXPECT_EQ(
        ListComponents(CastRays(chosen, samples).hits),
        ListComponents(CastRays(whole, samples).hits)
    );
    EXPECT_EQ(
        ListComponents(CastRays(chosen, samples, 1).hits),
        ListComponents(CastRays(whole, samples, 1).hits)
    );
}

TEST_F(MESH_rebuild, rebuilds_some_groups_only_without_point_ranges)
{
    const Pair pair = MakePair(0.5f);
    MeshOptions options = SupportEverything();
    options.groups = Array<int32_t>(pair.groups, GetStream());
    options.group_count = 2;
    Mesh mesh = BuildMesh(pair.triangles, options);
    const Array<Bool> mask(std::vector<Bool>{true, true}, GetStream());

    mesh.RefitGroups(mask, GetStream());
    EXPECT_THROW(mesh.RebuildGroups(mask, GetStream()), UnsupportedError);
}
