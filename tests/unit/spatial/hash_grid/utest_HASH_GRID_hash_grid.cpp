// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <optional>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/device/MemoryReport.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/spatial/hash_grid/HashGrid.h"
#include "support/DeviceTest.h"
#include "utest_HASH_GRID_hash_grid_kernels.h"

using namespace chrono_compute;

namespace {

constexpr int32_t point_count = 200;
constexpr int32_t query_count = 16;
constexpr float cell_width = 1.0f;
constexpr float radius = 1.5f;
constexpr Vec3i dims = {8, 8, 8};

std::vector<Vec3> DrawPoints(int32_t count, uint32_t seed)
{
    constexpr uint32_t step_count = 80;
    constexpr float steps_per_unit = 8.0f;
    constexpr float lowest = -5.0f;
    std::mt19937 generator(seed);
    const auto draw = [&] {
        return lowest + static_cast<float>(generator() % step_count) / steps_per_unit;
    };

    std::vector<Vec3> points;
    for (int32_t i = 0; i < count; ++i)
        points.push_back({draw(), draw(), draw()});
    return points;
}

bool IsNear(const Vec3& a, const Vec3& b, float distance)
{
    const float x = a.x - b.x;
    const float y = a.y - b.y;
    const float z = a.z - b.z;
    return x * x + y * y + z * z <= distance * distance;
}

struct Neighborhoods {
    std::vector<Vec3> centers;
    float radius = 0.0f;
    std::vector<int32_t> groups;
};

std::vector<int32_t> CountOnHost(
    const std::vector<Vec3>& points,
    const Neighborhoods& queries,
    const std::vector<int32_t>& groups = {}
)
{
    std::vector<int32_t> hits;
    for (size_t query = 0; query < queries.centers.size(); ++query)
        for (size_t point = 0; point < points.size(); ++point)
        {
            const bool is_same_group =
                queries.groups.empty() || queries.groups[query] == groups[point];
            const bool is_hit =
                is_same_group && IsNear(points[point], queries.centers[query], queries.radius);
            hits.push_back(is_hit ? 1 : 0);
        }
    return hits;
}

class HASH_GRID_hash_grid : public DeviceTest {
  protected:
    static HashGrid BuildGrid(
        const Array<Vec3>& points,
        const std::optional<Array<int32_t>>& groups = std::nullopt,
        const Vec3i& grid_dims = dims
    )
    {
        HashGrid grid(grid_dims, GetStream());
        grid.Build(points, cell_width, GetStream(), groups);
        return grid;
    }

    static std::vector<int32_t> CountNeighbors(
        const HashGrid& grid,
        const Array<Vec3>& points,
        const Neighborhoods& queries
    )
    {
        const int32_t center_count = static_cast<int32_t>(queries.centers.size());
        const int32_t column_count = static_cast<int32_t>(points.GetSize());
        const Array<int32_t, 2> hits = Zeros<int32_t, 2>({center_count, column_count}, GetStream());
        Launch(
            hash_grid_test::CountNeighbors,
            {static_cast<uint32_t>(center_count), 1, 1},
            {grid.GetId(),
             points,
             Array<Vec3>(queries.centers, GetStream()),
             Array<int32_t>(queries.groups, GetStream()),
             queries.radius,
             hits},
            GetStream()
        );
        return hits.List(GetStream());
    }

    static std::vector<int32_t> ListPointIds(const HashGrid& grid, int32_t count)
    {
        const Array<int32_t> ids = Zeros<int32_t>({count}, GetStream());
        Launch(
            hash_grid_test::ListPointIds,
            {static_cast<uint32_t>(count), 1, 1},
            {grid.GetId(), ids},
            GetStream()
        );
        return ids.List(GetStream());
    }

    static void ExpectNeighbors(const HashGrid& grid, const std::vector<Vec3>& points)
    {
        const Neighborhoods queries = {DrawPoints(query_count, 100), radius, {}};
        const Array<Vec3> point_array(points, GetStream());
        EXPECT_EQ(CountNeighbors(grid, point_array, queries), CountOnHost(points, queries));
    }
};

}  // namespace

TEST_F(HASH_GRID_hash_grid, finds_every_neighbor_once)
{
    const std::vector<Vec3> points = DrawPoints(point_count, 1);
    const Array<Vec3> point_array(points, GetStream());
    const Neighborhoods queries = {DrawPoints(query_count, 2), radius, {}};

    const HashGrid grid = BuildGrid(point_array);

    EXPECT_EQ(CountNeighbors(grid, point_array, queries), CountOnHost(points, queries));
}

TEST_F(HASH_GRID_hash_grid, builds_from_a_point_count_on_the_device)
{
    constexpr int32_t live_count = 70;
    std::vector<Vec3> points = DrawPoints(point_count, 1);
    const Array<Vec3> point_array(points, GetStream());
    HashGrid grid(dims, GetStream());

    grid.Build(
        point_array,
        cell_width,
        GetStream(),
        std::nullopt,
        Array<int32_t>({live_count}, GetStream())
    );

    points.resize(live_count);
    ExpectNeighbors(grid, points);
}

TEST_F(HASH_GRID_hash_grid, wraps_negative_cells_in_a_grid_with_odd_dims)
{
    const std::vector<Vec3> points = DrawPoints(point_count, 6);

    ExpectNeighbors(BuildGrid(Array<Vec3>(points, GetStream()), std::nullopt, {5, 7, 9}), points);
}

TEST_F(HASH_GRID_hash_grid, visits_each_cell_once_when_the_radius_spans_the_grid)
{
    constexpr float spanning_radius = 100.0f;
    const std::vector<Vec3> points = DrawPoints(point_count, 3);
    const Array<Vec3> point_array(points, GetStream());
    const Neighborhoods queries = {DrawPoints(query_count, 4), spanning_radius, {}};

    const HashGrid grid = BuildGrid(point_array, std::nullopt, {2, 3, 1});

    EXPECT_EQ(
        CountNeighbors(grid, point_array, queries),
        std::vector<int32_t>(query_count * point_count, 1)
    );
}

TEST_F(HASH_GRID_hash_grid, limits_queries_to_a_group)
{
    constexpr int32_t first_group = -2;
    constexpr int32_t group_count = 5;
    const std::vector<Vec3> points = DrawPoints(point_count, 5);
    std::vector<int32_t> groups;
    for (int32_t point = 0; point < point_count; ++point)
        groups.push_back(first_group + point % group_count);

    Neighborhoods queries = {DrawPoints(query_count, 6), radius, {}};
    for (int32_t query = 0; query < query_count; ++query)
        queries.groups.push_back(first_group - 1 + query % (group_count + 2));

    const Array<Vec3> point_array(points, GetStream());
    const HashGrid grid = BuildGrid(point_array, Array<int32_t>(groups, GetStream()));

    EXPECT_EQ(CountNeighbors(grid, point_array, queries), CountOnHost(points, queries, groups));
    ExpectNeighbors(grid, points);
}

TEST_F(HASH_GRID_hash_grid, finds_the_same_neighbors_for_a_world_alone_and_in_a_batch)
{
    constexpr int32_t world_size = point_count / 2;
    const std::vector<Vec3> world = DrawPoints(world_size, 7);
    std::vector<Vec3> batch = DrawPoints(world_size, 8);
    batch.insert(batch.end(), world.begin(), world.end());
    std::vector<int32_t> groups(world_size, 0);
    groups.resize(point_count, 1);

    const Array<Vec3> world_array(world, GetStream());
    const Array<Vec3> batch_array(batch, GetStream());
    const HashGrid alone = BuildGrid(world_array);
    const HashGrid batched = BuildGrid(batch_array, Array<int32_t>(groups, GetStream()));

    const Neighborhoods queries = {DrawPoints(query_count, 9), radius, {}};
    const Neighborhoods world_queries = {
        queries.centers, radius, std::vector<int32_t>(query_count, 1)
    };
    const std::vector<int32_t> alone_hits = CountNeighbors(alone, world_array, queries);
    const std::vector<int32_t> batch_hits = CountNeighbors(batched, batch_array, world_queries);
    for (int32_t query = 0; query < query_count; ++query)
    {
        const auto alone_row = alone_hits.begin() + query * world_size;
        const auto batch_row = batch_hits.begin() + query * point_count;
        EXPECT_EQ(
            std::vector<int32_t>(batch_row, batch_row + world_size),
            std::vector<int32_t>(world_size, 0)
        );
        EXPECT_EQ(
            std::vector<int32_t>(batch_row + world_size, batch_row + point_count),
            std::vector<int32_t>(alone_row, alone_row + world_size)
        );
    }
}

TEST_F(HASH_GRID_hash_grid, orders_point_ids_by_cell)
{
    const std::vector<Vec3> points = {
        {3.5f, 0.5f, 0.5f}, {2.5f, 0.5f, 0.5f}, {0.5f, 0.5f, 0.5f}, {1.5f, 0.5f, 0.5f}
    };

    const HashGrid grid = BuildGrid(Array<Vec3>(points, GetStream()), std::nullopt, {4, 1, 1});

    EXPECT_EQ(ListPointIds(grid, 4), (std::vector<int32_t>{2, 3, 1, 0}));
}

TEST_F(HASH_GRID_hash_grid, orders_points_within_cells_the_same_on_every_run)
{
    constexpr int32_t crowded_count = 5000;
    const Array<Vec3> points(DrawPoints(crowded_count, 4), GetStream());

    EXPECT_EQ(
        ListPointIds(BuildGrid(points), crowded_count),
        ListPointIds(BuildGrid(points), crowded_count)
    );
}

TEST_F(HASH_GRID_hash_grid, lists_no_point_outside_the_built_ones)
{
    HashGrid grid(dims, GetStream());
    const auto read_id = [&](int32_t index) {
        const Array<int32_t> id = Zeros<int32_t>({1}, GetStream());
        Launch(hash_grid_test::ReadPointId, {1, 1, 1}, {grid.GetId(), index, id}, GetStream());
        return id.List(GetStream())[0];
    };
    EXPECT_EQ(read_id(0), -1);

    grid.Build(Array<Vec3>(DrawPoints(1, 12), GetStream()), cell_width, GetStream());

    EXPECT_EQ(read_id(0), 0);
    EXPECT_EQ(read_id(1), -1);
}

TEST_F(HASH_GRID_hash_grid, finds_nothing_before_a_build_or_without_points)
{
    HashGrid grid(dims, GetStream());
    const std::vector<Vec3> points = DrawPoints(point_count, 10);
    const Array<Vec3> point_array(points, GetStream());
    const Neighborhoods queries = {DrawPoints(query_count, 11), radius, {}};
    const std::vector<int32_t> no_hits(query_count * point_count, 0);

    EXPECT_EQ(CountNeighbors(grid, point_array, queries), no_hits);
    EXPECT_EQ(ListPointIds(grid, 1), std::vector<int32_t>{-1});

    grid.Build(Empty<Vec3>({0}, GetDevice()), cell_width, GetStream());
    EXPECT_EQ(CountNeighbors(grid, point_array, queries), no_hits);
}

TEST_F(HASH_GRID_hash_grid, rebuilds_moved_and_added_points_in_place)
{
    HashGrid grid(dims, GetStream());
    grid.Reserve(point_count / 4);
    const uint64_t id = grid.GetId();

    const std::vector<Vec3> few = DrawPoints(point_count / 4, 12);
    grid.Build(Array<Vec3>(few, GetStream()), cell_width, GetStream());
    ExpectNeighbors(grid, few);

    const std::vector<Vec3> many = DrawPoints(point_count, 13);
    grid.Build(Array<Vec3>(many, GetStream()), cell_width, GetStream());
    ExpectNeighbors(grid, many);
    EXPECT_EQ(grid.GetId(), id);
}

TEST_F(HASH_GRID_hash_grid, replays_a_captured_build_like_an_eager_one)
{
    Array<Vec3> points(DrawPoints(point_count, 14), GetStream());
    HashGrid captured(dims, GetStream());

    CaptureBegin(GetStream());
    captured.Build(points, cell_width, GetStream());
    const Graph graph = CaptureEnd(GetStream());

    const std::vector<Vec3> moved = DrawPoints(point_count, 15);
    points.Assign(moved, GetStream());
    CaptureLaunch(graph, GetStream());

    const Neighborhoods queries = {DrawPoints(query_count, 16), radius, {}};
    const HashGrid eager = BuildGrid(points);
    EXPECT_EQ(CountNeighbors(captured, points, queries), CountNeighbors(eager, points, queries));
    EXPECT_EQ(ListPointIds(captured, point_count), ListPointIds(eager, point_count));
}

TEST_F(HASH_GRID_hash_grid, rejects_invalid_dims_cell_widths_groups_and_points)
{
    constexpr int32_t largest_dim = 2048;
    const Array<Vec3> points(DrawPoints(4, 17), GetStream());
    HashGrid grid(dims, GetStream());

    EXPECT_THROW(HashGrid({0, 1, 1}, GetStream()), ArgumentError);
    EXPECT_THROW(HashGrid({largest_dim, largest_dim, largest_dim}, GetStream()), ArgumentError);
    EXPECT_THROW(grid.Build(points, 0.0f, GetStream()), ArgumentError);
    EXPECT_THROW(
        grid.Build(points, cell_width, GetStream(), Zeros<int32_t>({3}, GetStream())), ArgumentError
    );

    const AnyArray& untyped = points;
    const Array<Vec3> every_other_point(untyped[{ArraySlice{0, std::nullopt, 2}}]);
    EXPECT_THROW(grid.Build(every_other_point, cell_width, GetStream()), ArgumentError);
}

TEST_F(HASH_GRID_hash_grid, keeps_the_arrays_a_copy_grew)
{
    HashGrid grid = BuildGrid(Array<Vec3>(DrawPoints(1, 20), GetStream()));
    const std::vector<Vec3> points = DrawPoints(point_count, 21);
    const auto measure_memory = [] {
        GetDevice().Synchronize();
        return GetDevice().GetMemoryReport().used_memory;
    };

    size_t used_with_copy = 0;
    {
        HashGrid copy = grid;
        copy.Build(Array<Vec3>(points, GetStream()), cell_width, GetStream());
        used_with_copy = measure_memory();
    }

    EXPECT_EQ(measure_memory(), used_with_copy);
    ExpectNeighbors(grid, points);
}
