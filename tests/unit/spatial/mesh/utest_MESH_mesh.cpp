// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "MeshTest.h"
#include "PointQueryKind.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/spatial/mesh/Mesh.h"

using namespace mesh_test;

namespace {

class MESH_mesh : public MeshTest {};

}  // namespace

TEST_F(MESH_mesh, rejects_inputs_of_the_wrong_size)
{
    const Triangles sphere = MakeSphere();
    const auto points = Upload(sphere.points);
    MeshOptions wrong_groups;
    wrong_groups.groups = Array<int32_t>({0, 1}, GetStream());
    MeshOptions wrong_velocities;
    wrong_velocities.velocities = Upload({{0.0f, 0.0f, 0.0f}});
    Mesh mesh = BuildMesh(sphere);

    EXPECT_THROW(
        Mesh(points, Array<int32_t>({0, 1, 2, 0}, GetStream()), GetStream()), ArgumentError
    );
    EXPECT_THROW(BuildMesh(sphere, wrong_groups), ArgumentError);
    EXPECT_THROW(BuildMesh(sphere, wrong_velocities), ArgumentError);
    EXPECT_THROW(mesh.SetPoints(Upload({{0.0f, 0.0f, 0.0f}}), GetStream()), ArgumentError);
}

TEST_F(MESH_mesh, finds_the_closest_and_furthest_faces_with_every_constructor)
{
    constexpr float limit = 10.0f;
    const Samples samples = DrawSamples(1);
    const std::vector<std::pair<BvhConstructor, int32_t>> trees = {
        {BvhConstructor::Lbvh, 1},
        {BvhConstructor::Lbvh, 4},
        {BvhConstructor::Sah, 4},
        {BvhConstructor::Median, 2}
    };

    for (const auto& [constructor, leaf_size] : trees)
    {
        MeshOptions options;
        options.bvh_constructor = constructor;
        options.bvh_leaf_size = leaf_size;
        const Mesh mesh = BuildMesh(MakeSphere(), options);
        const auto closest = QueryPoints(mesh, samples.points, limit, PointQueryKind::NoSign);
        const auto furthest =
            QueryPoints(mesh, samples.points, 0.0f, PointQueryKind::FurthestNoSign);
        const auto expected = MeasureByBruteForce(mesh, samples.points);

        for (int32_t i = 0; i < sample_count; ++i)
        {
            SCOPED_TRACE(testing::Message() << "leaf size " << leaf_size << ", sample " << i);
            EXPECT_GE(closest[i].x, 0.0f);
            EXPECT_NEAR(closest[i].y, expected[i].x, distance_tolerance);
            EXPECT_EQ(closest[i].z, 0.0f);
            EXPECT_LE(closest[i].w, 1.0f + distance_tolerance);
            EXPECT_NEAR(furthest[i].y, expected[i].y, distance_tolerance);
        }
    }
}

TEST_F(MESH_mesh, ignores_faces_beyond_the_distance_limit)
{
    constexpr float limit = 0.1f;
    const Samples samples = DrawSamples(2);
    const Mesh mesh = BuildMesh(MakeSphere());

    const auto closest = QueryPoints(mesh, samples.points, limit, PointQueryKind::SignByRays);

    for (int32_t i = 0; i < sample_count; ++i)
        EXPECT_EQ(closest[i].x, -1.0f) << "sample " << i;
}

TEST_F(MESH_mesh, skips_faces_nearer_than_the_minimum_distance)
{
    constexpr float start_distance = 3.0f;
    const Mesh mesh = BuildMesh(MakeSphere());
    const auto starts = Upload({{0.0f, 0.0f, -start_distance}, {0.0f, 0.0f, start_distance}});
    const auto directions = Upload({{0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, -1.0f}});
    const auto cast = [&](float min_t) {
        const Array<Vec2> hits = Zeros<Vec2>({2}, GetStream());
        Launch(
            mesh_test::CastRaysBeyond,
            {2, 1, 1},
            {mesh.GetId(), starts, directions, min_t, hits},
            GetStream()
        );
        return hits.List(GetStream());
    };

    const std::vector<Vec2> nearest = cast(0.0f);
    const std::vector<Vec2> beyond_center = cast(start_distance);

    const float far_side = 2.0f * start_distance - nearest[1].y;
    EXPECT_LT(nearest[0].y, start_distance);
    EXPECT_EQ(beyond_center[0].x, nearest[1].x);
    EXPECT_NEAR(beyond_center[0].y, far_side, distance_tolerance);
}

TEST_F(MESH_mesh, signs_points_inside_and_outside_with_every_method)
{
    constexpr float limit = 10.0f;
    const Samples samples = DrawSamples(3);
    MeshOptions options;
    options.support_winding_number = true;
    const Mesh mesh = BuildMesh(MakeSphere(), options);
    const Mesh without_moments = BuildMesh(MakeSphere());
    const std::vector<std::pair<const Mesh*, PointQueryKind>> methods = {
        {&mesh, PointQueryKind::SignByRays},
        {&mesh, PointQueryKind::SignByNormal},
        {&mesh, PointQueryKind::SignByParity},
        {&mesh, PointQueryKind::SignByWindingNumber},
        {&without_moments, PointQueryKind::SignByWindingNumber}
    };

    for (const auto& [target, kind] : methods)
    {
        const auto found = QueryPoints(*target, samples.points, limit, kind);
        for (int32_t i = 0; i < sample_count; ++i)
        {
            SCOPED_TRACE(
                testing::Message() << "method " << static_cast<int32_t>(kind) << ", sample " << i
            );
            EXPECT_EQ(found[i].z, samples.is_inside[i] ? -1.0f : 1.0f);
        }
    }
}

TEST_F(MESH_mesh, approximates_the_exact_winding_number)
{
    constexpr float exact_tolerance = 1.0e-4f;
    constexpr float approximation_tolerance = 1.0e-3f;
    const Samples samples = DrawSamples(4);
    MeshOptions options;
    options.support_winding_number = true;
    options.bvh_leaf_size = 1;

    const auto measures = MeasureByBruteForce(BuildMesh(MakeSphere(), options), samples.points);

    for (int32_t i = 0; i < sample_count; ++i)
    {
        SCOPED_TRACE(testing::Message() << "sample " << i);
        EXPECT_NEAR(measures[i].z, samples.is_inside[i] ? 1.0f : 0.0f, exact_tolerance);
        EXPECT_NEAR(measures[i].w, measures[i].z, approximation_tolerance);
    }
}

TEST_F(MESH_mesh, casts_rays_like_brute_force)
{
    const Samples samples = DrawSamples(5);
    const Mesh mesh = BuildMesh(MakeSphere());

    const Rays rays = CastRays(mesh, samples);
    const Rays expected = CastRaysByBruteForce(mesh, samples);

    for (int32_t i = 0; i < sample_count; ++i)
    {
        SCOPED_TRACE(testing::Message() << "sample " << i);
        const Vec4 normal = rays.normals[i];
        EXPECT_EQ(rays.hits[i].x, expected.hits[i].x);
        EXPECT_EQ(rays.hits[i].y, expected.hits[i].y);
        EXPECT_EQ(rays.tallies[i].x, expected.tallies[i].x);
        EXPECT_EQ(rays.tallies[i].y, expected.tallies[i].y);
        if (rays.hits[i].x < 0.0f)
            continue;
        EXPECT_NEAR(
            Dot({normal.x, normal.y, normal.z}, {normal.x, normal.y, normal.z}),
            1.0f,
            distance_tolerance
        );
        EXPECT_EQ(normal.w < 0.0f, samples.is_inside[i]);
    }
}

TEST_F(MESH_mesh, continues_past_hits_a_filter_rejects)
{
    const Samples samples = DrawSamples(5);
    const Mesh mesh = BuildMesh(MakeSphere());
    const Array<Vec2> hits = Zeros<Vec2>({sample_count}, GetStream());
    const Array<Vec2i> tallies = Zeros<Vec2i>({sample_count}, GetStream());

    Launch(
        mesh_test::CastRaysAtOddFaces,
        {sample_count, 1, 1},
        {mesh.GetId(), Upload(samples.points), Upload(samples.directions), hits, tallies},
        GetStream()
    );

    const std::vector<Vec2> found = hits.List(GetStream());
    const std::vector<Vec2i> counted = tallies.List(GetStream());
    const Rays expected =
        CastRaysByBruteForce(mesh, samples, [](int32_t face) { return face % 2 == 1; });
    for (int32_t i = 0; i < sample_count; ++i)
    {
        SCOPED_TRACE(testing::Message() << "sample " << i);
        EXPECT_EQ(found[i].x, expected.hits[i].x);
        EXPECT_EQ(found[i].y, expected.hits[i].y);
        EXPECT_EQ(counted[i].x, expected.tallies[i].x);
        EXPECT_EQ(counted[i].y, expected.tallies[i].y);
    }
}

TEST_F(MESH_mesh, finds_faces_overlapping_boxes_and_spheres)
{
    constexpr float half_size = 0.3f;
    const Triangles sphere = MakeSphere();
    const int32_t face_count = static_cast<int32_t>(sphere.CountFaces());
    const Samples samples = DrawSamples(6);
    const Mesh mesh = BuildMesh(sphere);
    const auto box_hits = Zeros<int32_t, 2>({sample_count, face_count}, GetStream());
    const auto sphere_hits = Zeros<int32_t, 2>({sample_count, face_count}, GetStream());

    Launch(
        mesh_test::QueryVolumes,
        {sample_count, 1, 1},
        {mesh.GetId(), Upload(samples.points), half_size, box_hits, sphere_hits},
        GetStream()
    );

    const auto boxes = box_hits.List(GetStream());
    const auto spheres = sphere_hits.List(GetStream());
    const auto measures = MeasureFaces(mesh, samples.points);
    for (size_t row = 0; row < sample_count; ++row)
        for (size_t face = 0; face < sphere.CountFaces(); ++face)
        {
            const bool overlaps_box = OverlapsBox(sphere, face, samples.points[row], half_size);
            const size_t cell = row * sphere.CountFaces() + face;
            EXPECT_EQ(boxes[cell], overlaps_box ? 1 : 0) << "row " << row << ", face " << face;
            EXPECT_EQ(spheres[cell], measures[cell].x <= half_size ? 1 : 0)
                << "row " << row << ", face " << face;
        }
}

TEST_F(MESH_mesh, finds_faces_overlapping_boxes_after_the_points_move)
{
    constexpr float half_size = 0.3f;
    constexpr int32_t leaf_size = 4;
    const Vec3 shift = {5.0f, 0.0f, 0.0f};
    const Triangles sphere = MakeSphere();
    Triangles moved = sphere;
    for (Vec3& point : moved.points)
        point = Add(point, shift);
    std::vector<Vec3> centers;
    for (const Vec3& point : DrawSamples(6).points)
        centers.push_back(Add(point, shift));
    MeshOptions options;
    options.bvh_leaf_size = leaf_size;
    Mesh mesh = BuildMesh(sphere, options);
    const int32_t face_count = CountFaces(mesh);
    const auto box_hits = Zeros<int32_t, 2>({sample_count, face_count}, GetStream());
    const auto sphere_hits = Zeros<int32_t, 2>({sample_count, face_count}, GetStream());

    mesh.SetPoints(Upload(moved.points), GetStream());
    Launch(
        mesh_test::QueryVolumes,
        {sample_count, 1, 1},
        {mesh.GetId(), Upload(centers), half_size, box_hits, sphere_hits},
        GetStream()
    );

    const auto boxes = box_hits.List(GetStream());
    for (size_t row = 0; row < sample_count; ++row)
        for (size_t face = 0; face < moved.CountFaces(); ++face)
        {
            const bool overlaps_box = OverlapsBox(moved, face, centers[row], half_size);
            EXPECT_EQ(boxes[row * moved.CountFaces() + face], overlaps_box ? 1 : 0)
                << "row " << row << ", face " << face;
        }
}

TEST_F(MESH_mesh, evaluates_faces_points_and_velocities)
{
    constexpr int32_t face = 30;
    constexpr Vec2 weights = {0.2f, 0.3f};
    const Triangles sphere = MakeSphere();
    std::vector<Vec3> velocities;
    for (const Vec3& point : sphere.points)
        velocities.push_back(Scale(point, 2.0f));
    MeshOptions options;
    options.velocities = Upload(velocities);
    const auto values = Zeros<Vec3>({5}, GetStream());
    const auto corners = Zeros<int32_t>({2}, GetStream());

    Launch(
        mesh_test::EvaluateFace,
        {1, 1, 1},
        {BuildMesh(sphere, options).GetId(), face, weights, values, corners},
        GetStream()
    );

    const Vec3 a = sphere.Corner(face, 0);
    const Vec3 b = sphere.Corner(face, 1);
    const Vec3 c = sphere.Corner(face, 2);
    const Vec3 position =
        Add(Add(Scale(a, weights.x), Scale(b, weights.y)), Scale(c, 1.0f - weights.x - weights.y));
    const Vec3 normal = Cross(Subtract(b, a), Subtract(c, a));
    const auto result = values.List(GetStream());
    EXPECT_NEAR(
        Dot(Subtract(result[0], position), Subtract(result[0], position)), 0.0f, distance_tolerance
    );
    EXPECT_NEAR(result[1].x, 2.0f * result[0].x, distance_tolerance);
    EXPECT_NEAR(Dot(result[2], normal), std::sqrt(Dot(normal, normal)), distance_tolerance);
    EXPECT_EQ(result[3].x, a.x);
    EXPECT_EQ(result[4].x, 2.0f * a.x);
    EXPECT_EQ(corners.List(GetStream()), (std::vector<int32_t>{sphere.indices[3 * face + 1], 1}));
}

TEST_F(MESH_mesh, reads_zero_velocity_without_velocities)
{
    const auto values = Zeros<Vec3>({5}, GetStream());
    const auto corners = Zeros<int32_t>({2}, GetStream());

    Launch(
        mesh_test::EvaluateFace,
        {1, 1, 1},
        {BuildMesh(MakeSphere()).GetId(), 0, Vec2{0.5f, 0.5f}, values, corners},
        GetStream()
    );

    EXPECT_EQ(values.List(GetStream())[1].x, 0.0f);
    EXPECT_EQ(values.List(GetStream())[4].z, 0.0f);
}

TEST_F(MESH_mesh, follows_velocities_set_after_the_build)
{
    const Triangles sphere = MakeSphere();
    Mesh mesh = BuildMesh(sphere);
    const auto read_velocity = [&] {
        const Array<Vec3> velocity = Full<Vec3>({1}, Vec3{9.0f, 9.0f, 9.0f}, GetStream());
        Launch(mesh_test::ReadVelocity, {1, 1, 1}, {mesh.GetId(), 1, velocity}, GetStream());
        return velocity.List(GetStream())[0];
    };
    EXPECT_EQ(read_velocity(), (Vec3{0.0f, 0.0f, 0.0f}));

    mesh.SetVelocities(Upload(sphere.points), GetStream());

    EXPECT_EQ(read_velocity(), sphere.points[1]);
}

TEST_F(MESH_mesh, refits_winding_numbers_with_the_points)
{
    constexpr float exact_tolerance = 1.0e-4f;
    constexpr float approximation_tolerance = 1.0e-3f;
    const Vec3 shift = {5.0f, 0.0f, 0.0f};
    const Triangles sphere = MakeSphere();
    const Samples samples = DrawSamples(5);
    std::vector<Vec3> moved;
    for (const Vec3& point : sphere.points)
        moved.push_back(Add(point, shift));
    std::vector<Vec3> probes;
    for (const Vec3& point : samples.points)
        probes.push_back(Add(point, shift));
    MeshOptions options;
    options.support_winding_number = true;
    Mesh mesh = BuildMesh(sphere, options);

    mesh.SetPoints(Upload(moved), GetStream());
    mesh.Refit(GetStream());
    const auto measures = MeasureByBruteForce(mesh, probes);

    for (int32_t i = 0; i < sample_count; ++i)
    {
        SCOPED_TRACE(testing::Message() << "sample " << i);
        EXPECT_NEAR(measures[i].z, samples.is_inside[i] ? 1.0f : 0.0f, exact_tolerance);
        EXPECT_NEAR(measures[i].w, measures[i].z, approximation_tolerance);
    }
}

TEST_F(MESH_mesh, refits_when_points_are_set_or_edited)
{
    constexpr float limit = 10.0f;
    const Vec3 shift = {5.0f, 0.0f, 0.0f};
    const Triangles sphere = MakeSphere();
    std::vector<Vec3> moved;
    for (const Vec3& point : sphere.points)
        moved.push_back(Add(point, shift));
    const std::vector<Vec3> probe = std::vector<Vec3>(sample_count, shift);
    Mesh mesh = BuildMesh(sphere);
    const uint64_t id = mesh.GetId();
    const uint64_t revision = mesh.GetRevision();

    mesh.SetPoints(Upload(moved), GetStream());
    const float set_distance = QueryPoints(mesh, probe, limit, PointQueryKind::NoSign)[0].y;
    Array<Vec3> edited = mesh.GetPoints();
    edited.Assign(sphere.points, GetStream());
    mesh.Refit(GetStream());
    const float edited_distance = QueryPoints(mesh, probe, limit, PointQueryKind::NoSign)[0].y;

    EXPECT_LT(set_distance, 1.0f);
    EXPECT_GT(edited_distance, 3.0f);
    EXPECT_EQ(mesh.GetId(), id);
    EXPECT_EQ(mesh.GetRevision(), revision + 2);
}

TEST_F(MESH_mesh, refits_point_ranges_like_the_whole_mesh)
{
    constexpr float limit = 10.0f;
    const Vec3 push = {0.3f, -0.2f, 0.5f};
    const std::vector<std::pair<int32_t, int32_t>> ranges = {{1, 12}, {40, 30}};
    const Triangles sphere = MakeSphere();
    const Samples samples = DrawSamples(6);
    MeshOptions options;
    options.support_winding_number = true;
    options.support_point_ranges = true;

    for (const BvhConstructor constructor : {BvhConstructor::Lbvh, BvhConstructor::Sah})
    {
        SCOPED_TRACE(testing::Message() << "constructor " << static_cast<int>(constructor));
        options.bvh_constructor = constructor;
        Mesh ranged = BuildMesh(sphere, options);
        Mesh whole = BuildMesh(sphere, options);
        std::vector<Vec3> moved = sphere.points;
        for (const auto& [first, count] : ranges)
        {
            for (int32_t point = first; point < first + count; ++point)
                moved[point] = Add(moved[point], push);
            ranged.SetPointRange(
                first, Upload({moved.begin() + first, moved.begin() + first + count}), GetStream()
            );
        }
        whole.SetPoints(Upload(moved), GetStream());

        EXPECT_EQ(
            ListComponents(
                QueryPoints(ranged, samples.points, limit, PointQueryKind::SignByWindingNumber)
            ),
            ListComponents(
                QueryPoints(whole, samples.points, limit, PointQueryKind::SignByWindingNumber)
            )
        );
        EXPECT_EQ(
            ListComponents(MeasureByBruteForce(ranged, samples.points)),
            ListComponents(MeasureByBruteForce(whole, samples.points))
        );
    }
}

TEST_F(MESH_mesh, repeats_winding_numbers_bit_for_bit_after_a_partial_refit)
{
    constexpr int32_t sphere_count = 16;
    constexpr int32_t moved_count = 200;
    constexpr float accuracy = 2.0f;
    Triangles spheres;
    for (int32_t sphere = 0; sphere < sphere_count; ++sphere)
        spheres.AddSphere({0.1f * static_cast<float>(sphere), 0.0f, 0.0f});
    std::vector<Vec3> moved(spheres.points.begin(), spheres.points.begin() + moved_count);
    for (Vec3& point : moved)
        point = Scale(point, 1.1f);
    const Samples samples = DrawSamples(9);
    MeshOptions options;
    options.support_winding_number = true;
    options.support_point_ranges = true;

    const auto find_windings = [&] {
        Mesh mesh = BuildMesh(spheres, options);
        mesh.SetPointRange(0, Upload(moved), GetStream());
        const Array<float> windings = Zeros<float>({sample_count}, GetStream());
        Launch(
            mesh_test::FindWindingNumbers,
            {sample_count, 1, 1},
            {mesh.GetId(), Upload(samples.points), accuracy, windings},
            GetStream()
        );
        return windings.List(GetStream());
    };

    EXPECT_EQ(find_windings(), find_windings());
}

TEST_F(MESH_mesh, refits_a_point_range_edited_in_place)
{
    constexpr float limit = 10.0f;
    const Vec3 shift = {5.0f, 0.0f, 0.0f};
    const Triangles sphere = MakeSphere();
    std::vector<Vec3> moved;
    for (const Vec3& point : sphere.points)
        moved.push_back(Add(point, shift));
    MeshOptions options;
    options.support_point_ranges = true;
    Mesh mesh = BuildMesh(sphere, options);
    const uint64_t revision = mesh.GetRevision();

    Array<Vec3> edited = mesh.GetPoints();
    edited.Assign(moved, GetStream());
    mesh.RefitPointRange(0, static_cast<int32_t>(moved.size()), GetStream());

    const std::vector<Vec3> probe(sample_count, shift);
    EXPECT_LT(QueryPoints(mesh, probe, limit, PointQueryKind::NoSign)[0].y, 1.0f);
    EXPECT_EQ(mesh.GetRevision(), revision + 1);
}

TEST_F(MESH_mesh, rejects_point_ranges_outside_the_mesh_or_without_support)
{
    const Triangles sphere = MakeSphere();
    const int32_t point_count = static_cast<int32_t>(sphere.points.size());
    MeshOptions options;
    options.support_point_ranges = true;
    Mesh ranged = BuildMesh(sphere, options);
    Mesh whole = BuildMesh(sphere);

    try
    {
        ranged.RefitPointRange(point_count - 1, 2, GetStream());
        FAIL() << "A range past the last point was refit";
    }
    catch (const ArgumentError& error)
    {
        EXPECT_STREQ(
            error.what(), "A range of 2 points from point 85 isn't inside a mesh of 86 points"
        );
    }
    EXPECT_THROW(
        ranged.SetPointRange(-1, Upload({{0.0f, 0.0f, 0.0f}}), GetStream()), ArgumentError
    );
    EXPECT_THROW(whole.RefitPointRange(0, 1, GetStream()), ArgumentError);
    EXPECT_FALSE(whole.SupportsPointRanges());
}

TEST_F(MESH_mesh, refuses_to_refit_on_the_stream_of_another_device)
{
    const std::vector<Device> devices = GetDevices();
    if (devices.size() < 2)
        GTEST_SKIP() << "Needs a second device";

    const bool is_first = devices.front() == GetDevice();
    const Stream elsewhere = (is_first ? devices.back() : devices.front()).GetStream();
    MeshOptions options;
    options.support_point_ranges = true;
    Mesh mesh = BuildMesh(MakeSphere(), options);
    const uint64_t revision = mesh.GetRevision();

    EXPECT_THROW(mesh.Refit(elsewhere), ArgumentError);
    EXPECT_THROW(mesh.RefitPointRange(0, 1, elsewhere), ArgumentError);
    EXPECT_THROW(mesh.SetPoints(mesh.GetPoints(), elsewhere), ArgumentError);
    EXPECT_EQ(mesh.GetRevision(), revision);
}

TEST_F(MESH_mesh, builds_meshes_on_slices_of_one_shared_column)
{
    constexpr float limit = 10.0f;
    const Vec3 apart = {5.0f, 0.0f, 0.0f};
    const Vec3 lift = {0.0f, 0.0f, 1.0f};
    const std::vector<Vec3> triangle = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
    std::vector<Vec3> both = triangle;
    for (const Vec3& corner : triangle)
        both.push_back(Add(corner, apart));
    Array<Vec3> column = Upload(both);
    const Array<int32_t> indices(std::vector<int32_t>{0, 1, 2}, GetStream());
    Mesh first(column[{0, 3}], indices, GetStream());
    Mesh second(column[{3, 6}], indices, GetStream());
    const Vec3 above_first = {0.25f, 0.25f, 1.0f};
    const std::vector<Vec3> first_probe(sample_count, above_first);
    const std::vector<Vec3> second_probe(sample_count, Add(above_first, apart));

    const float second_before =
        QueryPoints(second, second_probe, limit, PointQueryKind::NoSign)[0].y;
    std::vector<Vec3> lifted = both;
    for (size_t corner = triangle.size(); corner < lifted.size(); ++corner)
        lifted[corner] = Add(lifted[corner], lift);
    column.Assign(lifted, GetStream());
    second.Refit(GetStream());

    EXPECT_NEAR(second_before, 1.0f, distance_tolerance);
    EXPECT_NEAR(
        QueryPoints(second, second_probe, limit, PointQueryKind::NoSign)[0].y,
        0.0f,
        distance_tolerance
    );
    EXPECT_NEAR(
        QueryPoints(first, first_probe, limit, PointQueryKind::NoSign)[0].y,
        1.0f,
        distance_tolerance
    );
}

TEST_F(MESH_mesh, casts_rays_within_one_group)
{
    constexpr int32_t second_group = 1;
    Triangles spheres;
    spheres.AddSphere({0.0f, 0.0f, 0.0f});
    const int32_t first_face_count = static_cast<int32_t>(spheres.CountFaces());
    spheres.AddSphere({4.0f, 0.0f, 0.0f});
    std::vector<int32_t> groups(spheres.CountFaces(), 0);
    std::fill(groups.begin() + first_face_count, groups.end(), second_group);
    MeshOptions options;
    options.groups = Array<int32_t>(groups, GetStream());
    Samples samples;
    samples.points.assign(sample_count, {-3.0f, 0.1f, 0.05f});
    samples.directions.assign(sample_count, {1.0f, 0.0f, 0.0f});

    const Mesh mesh = BuildMesh(spheres, options);
    const Rays whole = CastRays(mesh, samples);
    const Rays second = CastRays(mesh, samples, second_group);

    EXPECT_LT(whole.hits[0].x, first_face_count);
    EXPECT_NEAR(whole.hits[0].y, 2.0f, 0.1f);
    EXPECT_EQ(whole.tallies[0].y, 4);
    EXPECT_GE(second.hits[0].x, first_face_count);
    EXPECT_NEAR(second.hits[0].y, 6.0f, 0.1f);
    EXPECT_EQ(second.tallies[0].y, 2);
}

TEST_F(MESH_mesh, answers_queries_on_a_mesh_without_faces)
{
    const Mesh mesh(
        Upload({{0.0f, 0.0f, 0.0f}}),
        Array<int32_t>(std::vector<int32_t>{}, GetStream()),
        GetStream()
    );
    const Samples samples = DrawSamples(7);

    const auto found = QueryPoints(mesh, samples.points, infinity, PointQueryKind::SignByRays);
    const Rays rays = CastRays(mesh, samples);

    EXPECT_EQ(found[0].x, -1.0f);
    EXPECT_EQ(rays.hits[0].x, -1.0f);
    EXPECT_EQ(rays.tallies[0].y, 0);
}
