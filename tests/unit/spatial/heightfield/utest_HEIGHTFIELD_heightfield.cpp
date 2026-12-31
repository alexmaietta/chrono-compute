// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/spatial/heightfield/Heightfield.h"
#include "chrono_compute/spatial/mesh/Mesh.h"
#include "support/DeviceTest.h"
#include "utest_HEIGHTFIELD_heightfield_kernels.h"

using namespace chrono_compute;

namespace {

constexpr int32_t row_count = 10;
constexpr int32_t column_count = 14;
constexpr int32_t cell_rows = row_count - 1;
constexpr int32_t cell_columns = column_count - 1;
constexpr int32_t face_count = 2 * cell_rows * cell_columns;
constexpr int32_t sample_count = 256;
constexpr Vec2 spacing = {0.5f, 0.25f};
constexpr float tallest = 0.6f;
constexpr float infinity = std::numeric_limits<float>::infinity();
constexpr float tolerance = 1.0e-5f;

struct GridShape {
    int32_t rows;
    int32_t columns;
};

constexpr GridShape small = {row_count, column_count};
constexpr GridShape large = {41, 70};

class Draw {
  public:
    explicit Draw(uint32_t seed)
        : m_generator(seed)
    {
    }

    float Between(float low, float high)
    {
        constexpr uint32_t step_count = 4096;
        const float fraction = static_cast<float>(m_generator() % step_count) / step_count;
        return low + (high - low) * fraction;
    }

  private:
    std::mt19937 m_generator;
};

struct Rays {
    std::vector<Vec3> starts;
    std::vector<Vec3> directions;
};

struct Hits {
    std::vector<Vec4> hits;
    std::vector<Vec4> normals;
};

std::vector<Vec3> DrawPoints(uint32_t seed, const GridShape& shape = small)
{
    const float half_width = 0.6f * spacing.x * static_cast<float>(shape.columns - 1);
    const float half_length = 0.6f * spacing.y * static_cast<float>(shape.rows - 1);
    Draw draw(seed);
    std::vector<Vec3> points;
    for (int32_t i = 0; i < sample_count; ++i)
    {
        const float x = draw.Between(-half_width, half_width);
        const float y = draw.Between(-half_length, half_length);
        points.push_back({x, y, draw.Between(-1.5f, 1.5f)});
    }
    return points;
}

Rays DrawRays(uint32_t seed, const GridShape& shape = small)
{
    constexpr int32_t axis_ray_period = 8;
    Draw draw(seed);
    Rays rays = {DrawPoints(seed, shape), {}};
    const float width = spacing.x * static_cast<float>(shape.columns - 1);
    const float length = spacing.y * static_cast<float>(shape.rows - 1);
    for (int32_t i = 0; i < sample_count; ++i)
    {
        const Vec3& start = rays.starts[i];
        const float target_x = draw.Between(-0.5f, 0.5f) * width;
        const float target_y = draw.Between(-0.5f, 0.5f) * length;
        const Vec3 slanted = {target_x - start.x, target_y - start.y, -start.z};
        const Vec3 vertical = {0.0f, 0.0f, start.z > 0.0f ? -1.0f : 1.0f};
        rays.directions.push_back(i % axis_ray_period == 0 ? vertical : slanted);
    }
    return rays;
}

void ExpectSameHits(const Hits& actual, const Hits& expected)
{
    ASSERT_EQ(actual.hits.size(), expected.hits.size());
    for (size_t ray = 0; ray < actual.hits.size(); ++ray)
    {
        SCOPED_TRACE(testing::Message() << "ray " << ray);
        EXPECT_EQ(actual.hits[ray].x, expected.hits[ray].x);
        EXPECT_EQ(actual.hits[ray].y, expected.hits[ray].y);
        EXPECT_EQ(actual.normals[ray].x, expected.normals[ray].x);
        EXPECT_EQ(actual.normals[ray].z, expected.normals[ray].z);
        EXPECT_EQ(actual.normals[ray].w, expected.normals[ray].w);
    }
}

class HEIGHTFIELD_heightfield : public DeviceTest {
  protected:
    static Array<float, 3> MakeHeights(
        int32_t grid_count,
        uint32_t seed,
        const GridShape& shape = small
    )
    {
        Draw draw(seed);
        std::vector<float> values(static_cast<size_t>(grid_count * shape.rows * shape.columns));
        std::generate(values.begin(), values.end(), [&] {
            return draw.Between(-tallest, tallest);
        });

        const Array<float, 3> heights =
            Empty<float, 3>({grid_count, shape.rows, shape.columns}, GetDevice());
        static_cast<const AnyArray&>(heights).Write(0, values.data(), values.size(), GetStream());
        return heights;
    }

    static Mesh MakeMatchingMesh(const Heightfield& heightfield, int32_t grid)
    {
        const auto [grids, rows, columns] = heightfield.GetHeights().GetShape();
        const auto points = Empty<Vec3, 2>({rows, columns}, GetDevice());
        Launch(
            heightfield_test::ReadPoints,
            {static_cast<uint32_t>(columns), static_cast<uint32_t>(rows), 1},
            {heightfield.GetId(), grid, 0, points},
            GetStream()
        );

        std::vector<int32_t> indices;
        for (int32_t row = 0; row + 1 < rows; ++row)
            for (int32_t column = 0; column + 1 < columns; ++column)
            {
                const int32_t start = row * columns + column;
                const int32_t end = start + columns + 1;
                indices.insert(indices.end(), {start, start + 1, end, start, end, start + columns});
            }
        const AnyArray& grid_points = points;
        return Mesh(
            Array<Vec3>(grid_points.Flatten()), Array<int32_t>(indices, GetStream()), GetStream()
        );
    }

    static Hits CastRays(
        const Heightfield& heightfield,
        int32_t grid,
        const Rays& rays,
        float max_t = infinity
    )
    {
        const auto hits = Zeros<Vec4>({sample_count}, GetStream());
        const auto normals = Zeros<Vec4>({sample_count}, GetStream());
        Launch(
            heightfield_test::CastRays,
            {sample_count, 1, 1},
            {heightfield.GetId(),
             grid,
             Array<Vec3>(rays.starts, GetStream()),
             Array<Vec3>(rays.directions, GetStream()),
             max_t,
             hits,
             normals},
            GetStream()
        );
        return {hits.List(GetStream()), normals.List(GetStream())};
    }

    static Hits CastRays(const Mesh& mesh, const Rays& rays, float max_t = infinity)
    {
        const auto hits = Zeros<Vec4>({sample_count}, GetStream());
        const auto normals = Zeros<Vec4>({sample_count}, GetStream());
        Launch(
            heightfield_test::CastMeshRays,
            {sample_count, 1, 1},
            {mesh.GetId(),
             Array<Vec3>(rays.starts, GetStream()),
             Array<Vec3>(rays.directions, GetStream()),
             max_t,
             hits,
             normals},
            GetStream()
        );
        return {hits.List(GetStream()), normals.List(GetStream())};
    }

    static std::vector<Vec4> QueryPoints(
        const Heightfield& heightfield,
        const std::vector<Vec3>& points,
        float limit
    )
    {
        constexpr int32_t grid = 1;
        const auto found = Zeros<Vec4>({sample_count}, GetStream());
        Launch(
            heightfield_test::QueryPoints,
            {sample_count, 1, 1},
            {heightfield.GetId(),
             grid,
             MakeMatchingMesh(heightfield, grid).GetId(),
             Array<Vec3>(points, GetStream()),
             limit,
             found},
            GetStream()
        );
        return found.List(GetStream());
    }
};

}  // namespace

TEST_F(HEIGHTFIELD_heightfield, rejects_grids_without_cells_and_invalid_spacings)
{
    const Stream stream = GetStream();
    const Array<float, 3> heights = MakeHeights(2, 1);
    const auto thin = Zeros<float, 3>({1, 1, column_count}, stream);
    const auto empty_pool = Empty<float, 3>({0, row_count, column_count}, GetDevice());
    Heightfield heightfield(heights, spacing, stream);

    EXPECT_THROW(Heightfield(thin, spacing, stream), ArgumentError);
    EXPECT_THROW(Heightfield(empty_pool, spacing, stream), ArgumentError);
    EXPECT_THROW(Heightfield(heights, spacing, stream, {row_count / 2}), ArgumentError);
    EXPECT_THROW(Heightfield(heights, spacing, stream, {-1}), ArgumentError);
    EXPECT_THROW(Heightfield(heights, {0.0f, 1.0f}, stream), ArgumentError);
    EXPECT_THROW(Heightfield(heights, {1.0f, infinity}, stream), ArgumentError);
    EXPECT_THROW(heightfield.SetHeights(MakeHeights(1, 1), stream), ArgumentError);
}

TEST_F(HEIGHTFIELD_heightfield, casts_rays_like_a_mesh_of_the_same_grid)
{
    constexpr float short_reach = 0.7f;
    const Rays rays = DrawRays(2);
    const Heightfield heightfield(MakeHeights(3, 3), spacing, GetStream());

    for (int32_t grid = 0; grid < 3; ++grid)
    {
        SCOPED_TRACE(testing::Message() << "grid " << grid);
        const Mesh mesh = MakeMatchingMesh(heightfield, grid);
        const Hits expected = CastRays(mesh, rays);
        const int64_t hit_count =
            std::count_if(expected.hits.begin(), expected.hits.end(), [](const Vec4& hit) {
                return hit.x >= 0.0f;
            });

        EXPECT_GT(hit_count, sample_count / 4);
        ExpectSameHits(CastRays(heightfield, grid, rays), expected);
        ExpectSameHits(
            CastRays(heightfield, grid, rays, short_reach), CastRays(mesh, rays, short_reach)
        );
    }
}

TEST_F(HEIGHTFIELD_heightfield, hits_flat_ground_through_shared_posts_and_edges)
{
    const Stream stream = GetStream();
    const Heightfield heightfield(
        Zeros<float, 3>({1, row_count, column_count}, stream), spacing, stream
    );
    Rays rays;
    for (int32_t i = 0; i < sample_count; ++i)
    {
        const float half_columns = static_cast<float>(i % (2 * cell_columns));
        const float half_rows = static_cast<float>(i / (2 * cell_columns));
        rays.starts.push_back(
            {0.5f * spacing.x * (half_columns - cell_columns),
             0.5f * spacing.y * (half_rows - cell_rows),
             2.0f}
        );
        rays.directions.push_back({0.0f, 0.0f, -1.0f});
    }

    const Hits hits = CastRays(heightfield, 0, rays);

    for (int32_t i = 0; i < sample_count; ++i)
    {
        EXPECT_EQ(hits.hits[i].y, 2.0f) << "ray " << i;
        EXPECT_EQ(hits.normals[i].z, 1.0f) << "ray " << i;
    }
}

TEST_F(HEIGHTFIELD_heightfield, skips_hits_nearer_than_the_minimum_distance)
{
    const Stream stream = GetStream();
    const Heightfield heightfield(Zeros<float, 3>({1, 2, 2}, stream), {1.0f, 1.0f}, stream);
    const auto hits = Zeros<Vec2>({2}, stream);

    Launch(
        heightfield_test::CastRaysBeyond,
        {2, 1, 1},
        {heightfield.GetId(),
         Vec3{0.1f, 0.2f, 2.0f},
         Vec3{0.0f, 0.0f, -1.0f},
         Array<float>({1.0f, 3.0f}, stream),
         hits},
        stream
    );

    const std::vector<Vec2> found = hits.List(stream);
    EXPECT_EQ(found[0].x, 2.0f);
    EXPECT_EQ(found[0].y, 1.0f);
    EXPECT_EQ(found[1].x, -1.0f);
    EXPECT_EQ(found[1].y, 0.0f);
}

TEST_F(HEIGHTFIELD_heightfield, finds_closest_points_like_a_mesh_and_signs_them_by_height)
{
    const std::vector<Vec3> points = DrawPoints(4);
    const Heightfield heightfield(MakeHeights(2, 5), spacing, GetStream());

    const std::vector<Vec4> found = QueryPoints(heightfield, points, infinity);
    const std::vector<Vec4> limited = QueryPoints(heightfield, points, 0.3f);

    for (int32_t i = 0; i < sample_count; ++i)
    {
        SCOPED_TRACE(testing::Message() << "point " << i);
        EXPECT_NEAR(found[i].x, found[i].y, tolerance);
        EXPECT_EQ(found[i].z, points[i].z < found[i].w ? -1.0f : 1.0f);
        EXPECT_NEAR(limited[i].x, limited[i].y, tolerance);
    }
}

TEST_F(HEIGHTFIELD_heightfield, evaluates_heights_where_vertical_rays_hit)
{
    const std::vector<Vec3> points = DrawPoints(6);
    Rays rays;
    for (const Vec3& point : points)
    {
        rays.starts.push_back({point.x, point.y, 0.0f});
        rays.directions.push_back({0.0f, 0.0f, 1.0f});
    }
    Rays downward = rays;
    for (Vec3& direction : downward.directions)
        direction.z = -1.0f;
    const Heightfield heightfield(MakeHeights(2, 7), spacing, GetStream());

    const std::vector<Vec4> found = QueryPoints(heightfield, points, infinity);
    const Hits above = CastRays(heightfield, 1, rays);
    const Hits below = CastRays(heightfield, 1, downward);

    int32_t hit_count = 0;
    for (int32_t i = 0; i < sample_count; ++i)
    {
        const bool is_above = above.hits[i].x >= 0.0f;
        const bool is_below = below.hits[i].x >= 0.0f;
        if (!is_above && !is_below)
            continue;
        ++hit_count;
        const float height = is_above ? above.hits[i].y : -below.hits[i].y;
        EXPECT_NEAR(found[i].w, height, tolerance) << "point " << i;
    }
    EXPECT_GT(hit_count, sample_count / 2);
}

TEST_F(HEIGHTFIELD_heightfield, finds_faces_overlapping_boxes_and_spheres_like_a_mesh)
{
    constexpr int32_t grid = 1;
    constexpr float half_size = 0.3f;
    const Stream stream = GetStream();
    const Heightfield heightfield(MakeHeights(2, 8), spacing, stream);
    const Mesh mesh = MakeMatchingMesh(heightfield, grid);
    const auto box_hits = Zeros<Vec2i, 2>({sample_count, face_count}, stream);
    const auto sphere_hits = Zeros<Vec2i, 2>({sample_count, face_count}, stream);

    Launch(
        heightfield_test::QueryVolumes,
        {sample_count, 1, 1},
        {heightfield.GetId(),
         grid,
         mesh.GetId(),
         Array<Vec3>(DrawPoints(9), stream),
         half_size,
         box_hits,
         sphere_hits},
        stream
    );

    const std::vector<Vec2i> boxes = box_hits.List(stream);
    const std::vector<Vec2i> spheres = sphere_hits.List(stream);
    int32_t box_count = 0;
    int32_t sphere_count = 0;
    for (size_t i = 0; i < boxes.size(); ++i)
    {
        ASSERT_EQ(boxes[i].x, boxes[i].y) << "entry " << i;
        ASSERT_EQ(spheres[i].x, spheres[i].y) << "entry " << i;
        box_count += boxes[i].x;
        sphere_count += spheres[i].x;
    }
    EXPECT_GT(sphere_count, 0);
    EXPECT_GT(box_count, sphere_count);
}

TEST_F(HEIGHTFIELD_heightfield, refits_listed_grids_to_match_separate_heightfields)
{
    constexpr int32_t grid_count = 3;
    const Stream stream = GetStream();
    const Rays rays = DrawRays(10);
    const Array<float, 3> initial = MakeHeights(grid_count, 11);
    const Array<float, 3> refilled = MakeHeights(grid_count, 12);
    const auto listed = Array<int32_t>({2, -1, 0, grid_count}, stream);
    const Heightfield expected(refilled, spacing, stream);

    const Array<float, 3> eager_heights = Clone(initial, stream);
    Heightfield eager(eager_heights, spacing, stream);
    Copy(eager_heights, refilled, stream);
    eager.Refit(listed, stream);

    const Array<float, 3> replayed_heights = Clone(initial, stream);
    Heightfield replayed(replayed_heights, spacing, stream);
    CaptureBegin(stream);
    Copy(replayed_heights, refilled, stream);
    replayed.Refit(listed, stream);
    const Graph graph = CaptureEnd(stream);
    CaptureLaunch(graph, stream);

    for (const int32_t grid : {0, 2})
    {
        SCOPED_TRACE(testing::Message() << "grid " << grid);
        const Heightfield alone(refilled[{grid, grid + 1}], spacing, stream);
        const Hits separate = CastRays(alone, 0, rays);
        ExpectSameHits(CastRays(expected, grid, rays), separate);
        ExpectSameHits(CastRays(eager, grid, rays), separate);
        ExpectSameHits(CastRays(replayed, grid, rays), separate);
    }
    EXPECT_EQ(eager.GetRevision(), 1u);
}

TEST_F(HEIGHTFIELD_heightfield, replaces_heights_and_refits_every_grid)
{
    const Stream stream = GetStream();
    const Rays rays = DrawRays(13);
    const Array<float, 3> replacement = MakeHeights(2, 15);
    Heightfield heightfield(MakeHeights(2, 14), spacing, stream);

    heightfield.SetHeights(replacement, stream);

    const Heightfield expected(replacement, spacing, stream);
    for (int32_t grid = 0; grid < 2; ++grid)
        ExpectSameHits(CastRays(heightfield, grid, rays), CastRays(expected, grid, rays));
}

TEST_F(HEIGHTFIELD_heightfield, casts_rays_like_a_mesh_when_its_tree_takes_several_passes)
{
    const Rays rays = DrawRays(16, large);
    const Heightfield heightfield(MakeHeights(2, 17, large), spacing, GetStream());

    ExpectSameHits(
        CastRays(heightfield, 1, rays), CastRays(MakeMatchingMesh(heightfield, 1), rays)
    );
}

TEST_F(HEIGHTFIELD_heightfield, sets_regions_to_match_a_mesh_of_the_changed_grid)
{
    constexpr float raised_height = 3.0f;
    constexpr int32_t grid = 1;
    const Stream stream = GetStream();
    const Rays rays = DrawRays(18, large);
    const std::vector<HeightfieldRegion> regions = {
        {grid, 0, 0, 1, 1}, {grid, 15, 31, 3, 18}, {grid, 40, 69, 1, 1}, {grid, 5, 0, 20, 70}
    };
    Heightfield heightfield(MakeHeights(2, 19, large), spacing, stream);
    const Hits untouched = CastRays(heightfield, 0, rays);

    for (const HeightfieldRegion& region : regions)
    {
        SCOPED_TRACE(testing::Message() << "region at row " << region.first_row);
        const auto raised =
            Full<float, 2>({region.row_count, region.column_count}, raised_height, stream);
        heightfield.SetRegion(region, raised, stream);
        ExpectSameHits(
            CastRays(heightfield, grid, rays), CastRays(MakeMatchingMesh(heightfield, grid), rays)
        );
    }
    ExpectSameHits(CastRays(heightfield, 0, rays), untouched);
}

TEST_F(HEIGHTFIELD_heightfield, refits_listed_regions_eagerly_and_replayed)
{
    const Stream stream = GetStream();
    const Rays rays = DrawRays(20, large);
    const Array<float, 3> initial = MakeHeights(2, 21, large);
    const Array<float, 3> changed = Clone(initial, stream);
    const std::vector<HeightfieldRegion> regions = {
        {0, 3, 60, 9, 10}, {1, 30, 14, 4, 5}, {-1, 0, 0, 5, 5}, {1, 39, 66, 9, 10}, {0, 0, 0, 0, 0}
    };
    for (const HeightfieldRegion& region :
         {regions[0], regions[1], HeightfieldRegion{1, 39, 66, 2, 4}})
    {
        const ArraySlice rows = {region.first_row, region.first_row + region.row_count};
        const ArraySlice columns = {region.first_column, region.first_column + region.column_count};
        const float raised_height = 4.0f;
        static_cast<const AnyArray&>(changed)[{region.grid, rows, columns}].Fill(
            &raised_height, stream
        );
    }
    const auto listed = Array<HeightfieldRegion>(regions, stream);

    const Array<float, 3> eager_heights = Clone(initial, stream);
    Heightfield eager(eager_heights, spacing, stream);
    Copy(eager_heights, changed, stream);
    eager.RefitRegions(listed, 9, 10, stream);

    const Array<float, 3> replayed_heights = Clone(initial, stream);
    Heightfield replayed(replayed_heights, spacing, stream);
    CaptureBegin(stream);
    Copy(replayed_heights, changed, stream);
    replayed.RefitRegions(listed, 9, 10, stream);
    const Graph graph = CaptureEnd(stream);
    CaptureLaunch(graph, stream);

    for (int32_t grid = 0; grid < 2; ++grid)
    {
        SCOPED_TRACE(testing::Message() << "grid " << grid);
        const Hits expected = CastRays(MakeMatchingMesh(eager, grid), rays);
        ExpectSameHits(CastRays(eager, grid, rays), expected);
        ExpectSameHits(CastRays(replayed, grid, rays), expected);
    }
}

TEST_F(HEIGHTFIELD_heightfield, marks_only_the_grid_of_a_region_as_changed)
{
    const Stream stream = GetStream();
    Heightfield heightfield(Zeros<float, 3>({3, 4, 4}, stream), spacing, stream);
    const auto expect_revisions = [&heightfield](const std::vector<uint64_t>& revisions) {
        for (int32_t grid = 0; grid < 3; ++grid)
            EXPECT_EQ(heightfield.GetGridRevision(grid), revisions[grid]) << "grid " << grid;
    };

    expect_revisions({0, 0, 0});
    heightfield.RefitRegion({1, 0, 0, 2, 2}, stream);
    expect_revisions({0, 1, 0});
    heightfield.Refit(Array<int32_t>(std::vector<int32_t>{2}, stream), stream);
    expect_revisions({2, 2, 2});
    EXPECT_THROW(heightfield.GetGridRevision(3), ArgumentError);
}

TEST_F(HEIGHTFIELD_heightfield, rejects_regions_outside_its_grids_or_of_another_size)
{
    const Stream stream = GetStream();
    Heightfield heightfield(MakeHeights(2, 22), spacing, stream);
    const auto patch = Zeros<float, 2>({2, 3}, stream);
    const auto regions = Zeros<HeightfieldRegion>({1}, stream);

    EXPECT_THROW(heightfield.RefitRegion({2, 0, 0, 1, 1}, stream), ArgumentError);
    EXPECT_THROW(heightfield.RefitRegion({0, row_count - 1, 0, 2, 1}, stream), ArgumentError);
    EXPECT_THROW(heightfield.RefitRegion({0, 0, -1, 1, 2}, stream), ArgumentError);
    EXPECT_THROW(heightfield.RefitRegion({0, 0, 0, 0, 1}, stream), ArgumentError);
    EXPECT_THROW(heightfield.SetRegion({0, 0, 0, 3, 2}, patch, stream), ArgumentError);
    EXPECT_THROW(heightfield.RefitRegions(regions, 0, 1, stream), ArgumentError);
}

TEST_F(HEIGHTFIELD_heightfield, refuses_to_refit_on_the_stream_of_another_device)
{
    const std::vector<Device> devices = GetDevices();
    if (devices.size() < 2)
        GTEST_SKIP() << "Needs a second device";

    const bool is_first = devices.front() == GetDevice();
    const Stream elsewhere = (is_first ? devices.back() : devices.front()).GetStream();
    const Stream stream = GetStream();
    Heightfield heightfield(Zeros<float, 3>({1, 4, 4}, stream), spacing, stream);
    const auto grids = Zeros<int32_t>({1}, stream);
    const auto regions = Zeros<HeightfieldRegion>({1}, stream);
    const uint64_t revision = heightfield.GetRevision();

    EXPECT_THROW(heightfield.Refit(elsewhere), ArgumentError);
    EXPECT_THROW(heightfield.Refit(grids, elsewhere), ArgumentError);
    EXPECT_THROW(heightfield.RefitRegion({0, 0, 0, 2, 2}, elsewhere), ArgumentError);
    EXPECT_THROW(heightfield.RefitRegions(regions, 2, 2, elsewhere), ArgumentError);
    EXPECT_THROW(heightfield.SetHeights(heightfield.GetHeights(), elsewhere), ArgumentError);
    EXPECT_EQ(heightfield.GetRevision(), revision);
}

TEST_F(HEIGHTFIELD_heightfield, keeps_the_border_out_of_the_surface_but_readable)
{
    constexpr float border_height = 9.0f;
    constexpr float ground_height = 1.0f;
    const Stream stream = GetStream();
    std::vector<float> values(16, border_height);
    for (const size_t post : {5, 6, 9, 10})
        values[post] = ground_height;
    const auto heights = Empty<float, 3>({1, 4, 4}, GetDevice());
    static_cast<const AnyArray&>(heights).Write(0, values.data(), values.size(), stream);
    const Heightfield heightfield(heights, {2.0f, 2.0f}, stream, {1});
    const auto points = Zeros<Vec3, 2>({4, 4}, stream);
    const auto normals = Zeros<Vec3>({2}, stream);

    Launch(heightfield_test::ReadPoints, {4, 4, 1}, {heightfield.GetId(), 0, -1, points}, stream);
    Launch(
        heightfield_test::EvaluateFaceNormals, {1, 1, 1}, {heightfield.GetId(), normals}, stream
    );
    Rays rays = {
        std::vector<Vec3>(sample_count, {3.0f, 0.5f, 20.0f}),
        std::vector<Vec3>(sample_count, {0.0f, 0.0f, -1.0f})
    };
    rays.starts[0].x = 0.5f;
    const Hits hits = CastRays(heightfield, 0, rays);

    const std::vector<Vec3> posts = points.List(stream);
    EXPECT_EQ(posts[0].x, -3.0f);
    EXPECT_EQ(posts[0].z, border_height);
    EXPECT_EQ(posts[5].y, -1.0f);
    EXPECT_EQ(posts[5].z, ground_height);
    EXPECT_EQ(normals.List(stream)[0].z, 1.0f);
    EXPECT_EQ(normals.List(stream)[1].z, 1.0f);
    EXPECT_EQ(hits.hits[0].y, 20.0f - ground_height);
    EXPECT_EQ(hits.hits[1].x, -1.0f);
}
