// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/spatial/bvh/Bvh.h"
#include "support/DeviceTest.h"
#include "utest_BVH_bvh_kernels.h"

using namespace chrono_compute;

namespace {

constexpr int32_t box_count = 300;
constexpr int32_t query_count = 16;
constexpr float world_size = 10.0f;
constexpr float infinity = std::numeric_limits<float>::infinity();

struct Boxes {
    std::vector<Vec3> lowers;
    std::vector<Vec3> uppers;
};

struct GroupedBoxes {
    Boxes boxes;
    std::vector<int32_t> groups;
};

std::vector<Vec3> DrawPoints(int32_t count, float size, uint32_t seed)
{
    std::mt19937 generator(seed);
    const auto draw = [&] { return size * static_cast<float>(generator() % 4096) / 4096.0f; };

    std::vector<Vec3> points;
    for (int32_t i = 0; i < count; ++i)
        points.push_back({draw(), draw(), draw()});
    return points;
}

Vec3 Add(const Vec3& a, const Vec3& b)
{
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

Boxes DrawBoxes(int32_t count, uint32_t seed, float size = 1.0f)
{
    Boxes boxes = {DrawPoints(count, world_size, seed), DrawPoints(count, size, seed + 1)};
    std::transform(
        boxes.lowers.begin(), boxes.lowers.end(), boxes.uppers.begin(), boxes.uppers.begin(), Add
    );
    return boxes;
}

bool Overlap(const Boxes& a, size_t i, const Boxes& b, size_t j)
{
    return a.lowers[i].x <= b.uppers[j].x && a.uppers[i].x >= b.lowers[j].x &&
           a.lowers[i].y <= b.uppers[j].y && a.uppers[i].y >= b.lowers[j].y &&
           a.lowers[i].z <= b.uppers[j].z && a.uppers[i].z >= b.lowers[j].z;
}

float FindGap(float value, float lower, float upper)
{
    return std::max({lower - value, 0.0f, value - upper});
}

struct Interval {
    float begin = 0.0f;
    float end = infinity;

    void Clip(float start, float direction, float lower, float upper)
    {
        if (direction == 0.0f)
        {
            const bool is_between = start >= lower && start <= upper;
            end = is_between ? end : -infinity;
            return;
        }
        const auto [near, far] =
            std::minmax({(lower - start) / direction, (upper - start) / direction});
        begin = std::max(begin, near);
        end = std::min(end, far);
    }
};

Interval ClipRay(
    const Vec3& start,
    const Vec3& direction,
    const Vec3& lower,
    const Vec3& upper,
    float radius
)
{
    Interval interval;
    interval.Clip(start.x, direction.x, lower.x - radius, upper.x + radius);
    interval.Clip(start.y, direction.y, lower.y - radius, upper.y + radius);
    interval.Clip(start.z, direction.z, lower.z - radius, upper.z + radius);
    return interval;
}

template <typename Predicate>
std::vector<int32_t> CountOnHost(int32_t item_count, const Predicate& is_hit)
{
    std::vector<int32_t> hits;
    for (int32_t query = 0; query < query_count; ++query)
        for (int32_t item = 0; item < item_count; ++item)
            hits.push_back(is_hit(static_cast<size_t>(query), static_cast<size_t>(item)) ? 1 : 0);
    return hits;
}

class BVH_bvh : public DeviceTest {
  protected:
    static Bvh BuildBvh(const Boxes& boxes, BvhOptions options = {})
    {
        return Bvh(
            Array<Vec3>(boxes.lowers, GetStream()),
            Array<Vec3>(boxes.uppers, GetStream()),
            GetStream(),
            std::move(options)
        );
    }

    static Array<int32_t, 2> CreateHits(const Bvh& bvh)
    {
        const int32_t item_count = static_cast<int32_t>(bvh.GetLowers().GetSize());
        return Zeros<int32_t, 2>({query_count, item_count}, GetStream());
    }

    static std::vector<int32_t> CountAabbHits(
        const Bvh& bvh,
        const Boxes& queries,
        const std::vector<int32_t>& groups = {}
    )
    {
        const Array<int32_t, 2> hits = CreateHits(bvh);
        Launch(
            bvh_test::QueryAabbs,
            {query_count, 1, 1},
            {bvh.GetId(),
             Array<Vec3>(queries.lowers, GetStream()),
             Array<Vec3>(queries.uppers, GetStream()),
             Array<int32_t>(groups, GetStream()),
             hits},
            GetStream()
        );
        return hits.List(GetStream());
    }

    static std::vector<int32_t> ListVisits(const Bvh& bvh)
    {
        const Boxes queries = DrawBoxes(query_count, 11, 3.0f);
        const Array<int32_t, 2> visits = CreateHits(bvh);
        Launch(
            bvh_test::ListVisits,
            {query_count, 1, 1},
            {bvh.GetId(),
             Array<Vec3>(queries.lowers, GetStream()),
             Array<Vec3>(queries.uppers, GetStream()),
             visits},
            GetStream()
        );
        return visits.List(GetStream());
    }

    static std::vector<Vec3> ReadRootBounds(const Bvh& bvh)
    {
        const Array<Vec3> bounds = Zeros<Vec3>({2}, GetStream());
        Launch(bvh_test::ReadRootBounds, {1, 1, 1}, {bvh.GetId(), bounds}, GetStream());
        return bounds.List(GetStream());
    }

    static void ExpectGroupHits(
        const Bvh& bvh,
        const GroupedBoxes& items,
        const GroupedBoxes& queries
    )
    {
        const int32_t item_count = static_cast<int32_t>(items.groups.size());
        EXPECT_EQ(
            CountAabbHits(bvh, queries.boxes, queries.groups),
            CountOnHost(item_count, [&](size_t i, size_t j) {
                return queries.groups[i] == items.groups[j] &&
                       Overlap(queries.boxes, i, items.boxes, j);
            })
        );
    }

    static void ExpectAabbHits(const Bvh& bvh, const Boxes& boxes)
    {
        const Boxes queries = DrawBoxes(query_count, 11, 3.0f);
        const int32_t item_count = static_cast<int32_t>(boxes.lowers.size());
        EXPECT_EQ(CountAabbHits(bvh, queries), CountOnHost(item_count, [&](size_t i, size_t j) {
                      return Overlap(queries, i, boxes, j);
                  }));
    }
};

struct Build {
    BvhConstructor constructor;
    int32_t leaf_size;
};

class BVH_bvh_builds : public BVH_bvh, public ::testing::WithParamInterface<Build> {
  protected:
    static BvhOptions GetOptions()
    {
        return {GetParam().constructor, std::nullopt, GetParam().leaf_size};
    }
};

}  // namespace

TEST_P(BVH_bvh_builds, finds_every_overlapping_box_once)
{
    const Boxes boxes = DrawBoxes(box_count, 1);
    ExpectAabbHits(BuildBvh(boxes, GetOptions()), boxes);
}

TEST_P(BVH_bvh_builds, offers_every_overlapping_box_once_as_a_candidate)
{
    const Boxes boxes = DrawBoxes(box_count, 1);
    const Boxes queries = DrawBoxes(query_count, 11, 3.0f);
    const Bvh bvh = BuildBvh(boxes, GetOptions());
    const Array<int32_t, 2> candidates = CreateHits(bvh);

    Launch(
        bvh_test::QueryAabbCandidates,
        {query_count, 1, 1},
        {bvh.GetId(),
         Array<Vec3>(queries.lowers, GetStream()),
         Array<Vec3>(queries.uppers, GetStream()),
         candidates},
        GetStream()
    );

    const std::vector<int32_t> counts = candidates.List(GetStream());
    const std::vector<int32_t> hits =
        CountOnHost(box_count, [&](size_t i, size_t j) { return Overlap(queries, i, boxes, j); });
    for (size_t pair = 0; pair < counts.size(); ++pair)
    {
        EXPECT_LE(counts[pair], 1) << "query " << pair / box_count << " box " << pair % box_count;
        EXPECT_GE(counts[pair], hits[pair])
            << "query " << pair / box_count << " box " << pair % box_count;
    }
}

TEST_P(BVH_bvh_builds, separates_identical_boxes)
{
    const Boxes boxes = {
        std::vector<Vec3>(box_count, {1.0f, 1.0f, 1.0f}),
        std::vector<Vec3>(box_count, {9.0f, 9.0f, 9.0f})
    };
    ExpectAabbHits(BuildBvh(boxes, GetOptions()), boxes);
}

TEST_P(BVH_bvh_builds, handles_zero_one_and_two_boxes)
{
    for (int32_t count : {0, 1, 2})
    {
        const Boxes boxes = DrawBoxes(count, 2, world_size);
        ExpectAabbHits(BuildBvh(boxes, GetOptions()), boxes);
    }
}

TEST_P(BVH_bvh_builds, limits_queries_to_a_group)
{
    constexpr int32_t first_group = -2;
    constexpr int32_t group_count = 5;
    const Boxes boxes = DrawBoxes(box_count, 3);
    std::vector<int32_t> groups;
    for (int32_t item = 0; item < box_count; ++item)
        groups.push_back(first_group + item % group_count);

    BvhOptions options = GetOptions();
    options.groups = Array<int32_t>(groups, GetStream());
    const Bvh bvh = BuildBvh(boxes, options);

    std::vector<int32_t> query_groups;
    for (int32_t query = 0; query < query_count; ++query)
        query_groups.push_back(first_group - 1 + query % (group_count + 2));

    ExpectGroupHits(bvh, {boxes, groups}, {DrawBoxes(query_count, 13, 4.0f), query_groups});
    ExpectAabbHits(bvh, boxes);
}

TEST_P(BVH_bvh_builds, limits_queries_to_groups_smaller_than_a_leaf)
{
    constexpr int32_t group_size = 2;
    const Boxes boxes = DrawBoxes(box_count, 3);
    std::vector<int32_t> groups;
    for (int32_t item = 0; item < box_count; ++item)
        groups.push_back(item / group_size);

    BvhOptions options = GetOptions();
    options.groups = Array<int32_t>(groups, GetStream());
    const Bvh bvh = BuildBvh(boxes, options);

    GroupedBoxes queries;
    for (int32_t query = 0; query < query_count; ++query)
    {
        const int32_t item = query * box_count / query_count;
        queries.boxes.lowers.push_back(boxes.lowers[item]);
        queries.boxes.uppers.push_back(boxes.uppers[item]);
        queries.groups.push_back(groups[item]);
    }
    ExpectGroupHits(bvh, {boxes, groups}, queries);
}

TEST_P(BVH_bvh_builds, refits_and_rebuilds_moved_boxes_in_place)
{
    Bvh bvh = BuildBvh(DrawBoxes(box_count, 4), GetOptions());
    const uint64_t id = bvh.GetId();

    const Boxes refitted = DrawBoxes(box_count, 5);
    Array<Vec3>(bvh.GetLowers()).Assign(refitted.lowers, GetStream());
    Array<Vec3>(bvh.GetUppers()).Assign(refitted.uppers, GetStream());
    bvh.Refit(GetStream());
    ExpectAabbHits(bvh, refitted);

    const Boxes rebuilt = DrawBoxes(box_count, 6);
    Array<Vec3>(bvh.GetLowers()).Assign(rebuilt.lowers, GetStream());
    Array<Vec3>(bvh.GetUppers()).Assign(rebuilt.uppers, GetStream());
    bvh.Rebuild(GetStream(), GetParam().constructor);
    ExpectAabbHits(bvh, rebuilt);
    EXPECT_EQ(bvh.GetId(), id);
}

TEST_P(BVH_bvh_builds, rebuilds_the_way_it_was_built)
{
    Bvh bvh = BuildBvh(DrawBoxes(box_count, 4), GetOptions());
    bvh.Rebuild(GetStream());
    EXPECT_EQ(bvh.GetConstructor(), GetParam().constructor);

    bvh.Rebuild(GetStream(), BvhConstructor::Lbvh);
    bvh.Rebuild(GetStream());
    EXPECT_EQ(bvh.GetConstructor(), BvhConstructor::Lbvh);
}

TEST_P(BVH_bvh_builds, visits_boxes_in_the_same_order_on_every_run)
{
    constexpr int32_t many_boxes = 4000;
    const Boxes boxes = DrawBoxes(many_boxes, 1);
    const Boxes moved = DrawBoxes(many_boxes, 5);
    const auto list_visits = [&] {
        Bvh bvh = BuildBvh(boxes, GetOptions());
        std::vector<int32_t> visits = ListVisits(bvh);

        Array<Vec3>(bvh.GetLowers()).Assign(moved.lowers, GetStream());
        Array<Vec3>(bvh.GetUppers()).Assign(moved.uppers, GetStream());
        bvh.Refit(GetStream());
        const std::vector<int32_t> refitted = ListVisits(bvh);
        visits.insert(visits.end(), refitted.begin(), refitted.end());
        return visits;
    };

    EXPECT_EQ(list_visits(), list_visits());
}

INSTANTIATE_TEST_SUITE_P(
    constructors,
    BVH_bvh_builds,
    ::testing::Values(
        Build{BvhConstructor::Lbvh, 1},
        Build{BvhConstructor::Lbvh, 4},
        Build{BvhConstructor::Sah, 1},
        Build{BvhConstructor::Sah, 4},
        Build{BvhConstructor::Median, 1}
    )
);

TEST_F(BVH_bvh, finds_boxes_near_a_point)
{
    constexpr float radius = 1.5f;
    const Boxes boxes = DrawBoxes(box_count, 7);
    const std::vector<Vec3> centers = DrawPoints(query_count, world_size, 17);
    const Bvh bvh = BuildBvh(boxes);
    const Array<int32_t, 2> hits = CreateHits(bvh);

    Launch(
        bvh_test::QuerySpheres,
        {query_count, 1, 1},
        {bvh.GetId(), Array<Vec3>(centers, GetStream()), radius, hits},
        GetStream()
    );

    EXPECT_EQ(hits.List(GetStream()), CountOnHost(box_count, [&](size_t i, size_t j) {
                  const Vec3& lower = boxes.lowers[j];
                  const Vec3& upper = boxes.uppers[j];
                  const float x = FindGap(centers[i].x, lower.x, upper.x);
                  const float y = FindGap(centers[i].y, lower.y, upper.y);
                  const float z = FindGap(centers[i].z, lower.z, upper.z);
                  return x * x + y * y + z * z <= radius * radius;
              }));
}

TEST_F(BVH_bvh, finds_boxes_along_rays_and_capsules)
{
    constexpr float max_dist = 6.0f;
    constexpr float radius = 0.4f;
    const Boxes boxes = DrawBoxes(box_count, 8);
    const std::vector<Vec3> starts = DrawPoints(query_count, world_size, 18);
    std::vector<Vec3> directions = DrawPoints(query_count, 1.0f, 19);
    directions[0] = {1.0f, 0.0f, 0.0f};
    directions[1] = {0.0f, -1.0f, 0.0f};
    directions[2] = {-0.6f, 0.0f, 0.8f};

    const Bvh bvh = BuildBvh(boxes);
    const Array<Vec3> start_array(starts, GetStream());
    const Array<Vec3> direction_array(directions, GetStream());
    const Array<int32_t, 2> ray_hits = CreateHits(bvh);
    const Array<int32_t, 2> capsule_hits = CreateHits(bvh);

    Launch(
        bvh_test::QueryRays,
        {query_count, 1, 1},
        {bvh.GetId(), start_array, direction_array, max_dist, ray_hits},
        GetStream()
    );
    Launch(
        bvh_test::QueryCapsules,
        {query_count, 1, 1},
        {bvh.GetId(), start_array, direction_array, radius, max_dist, capsule_hits},
        GetStream()
    );

    const auto count_hits = [&](float inflation) {
        return CountOnHost(box_count, [&](size_t i, size_t j) {
            const Interval interval =
                ClipRay(starts[i], directions[i], boxes.lowers[j], boxes.uppers[j], inflation);
            return interval.begin <= interval.end && interval.begin < max_dist;
        });
    };
    EXPECT_EQ(ray_hits.List(GetStream()), count_hits(0.0f));
    EXPECT_EQ(capsule_hits.List(GetStream()), count_hits(radius));
}

TEST_F(BVH_bvh, walks_rays_front_to_back_to_the_nearest_box)
{
    constexpr float below_the_boxes = -2.0f;
    constexpr float upward = 0.5f;
    const Boxes boxes = DrawBoxes(box_count, 28);
    std::vector<Vec3> starts = DrawPoints(query_count, world_size, 29);
    std::vector<Vec3> directions = DrawPoints(query_count, 1.0f, 30);
    for (int32_t query = 0; query < query_count; ++query)
    {
        starts[query].z = below_the_boxes;
        directions[query].z += upward;
    }

    const Bvh bvh = BuildBvh(boxes);
    const Array<int32_t> nearest = Zeros<int32_t>({query_count}, GetStream());
    Launch(
        bvh_test::FindNearestBoxes,
        {query_count, 1, 1},
        {bvh.GetId(),
         Array<Vec3>(starts, GetStream()),
         Array<Vec3>(directions, GetStream()),
         nearest},
        GetStream()
    );

    std::vector<int32_t> expected;
    for (int32_t query = 0; query < query_count; ++query)
    {
        int32_t nearest_box = -1;
        float nearest_entry = infinity;
        for (int32_t box = 0; box < box_count; ++box)
        {
            const Interval interval = ClipRay(
                starts[query], directions[query], boxes.lowers[box], boxes.uppers[box], 0.0f
            );
            const bool is_nearer = interval.begin <= interval.end && interval.begin < nearest_entry;
            if (!is_nearer)
                continue;

            nearest_entry = interval.begin;
            nearest_box = box;
        }
        expected.push_back(nearest_box);
    }
    EXPECT_EQ(nearest.List(GetStream()), expected);
}

TEST_F(BVH_bvh, reads_group_zero_as_the_whole_tree_without_groups)
{
    const Boxes boxes = DrawBoxes(box_count, 9);
    const Boxes queries = DrawBoxes(query_count, 20, 3.0f);
    const Bvh bvh = BuildBvh(boxes);

    EXPECT_EQ(
        CountAabbHits(bvh, queries, std::vector<int32_t>(query_count, 0)),
        CountAabbHits(bvh, queries)
    );
    EXPECT_EQ(
        CountAabbHits(bvh, queries, std::vector<int32_t>(query_count, 1)),
        std::vector<int32_t>(query_count * box_count, 0)
    );
}

TEST_F(BVH_bvh, finds_no_group_in_an_empty_tree)
{
    const Array<int32_t> groups(std::vector<int32_t>{}, GetStream());
    const Bvh bvh = BuildBvh({}, {BvhConstructor::Lbvh, groups});

    EXPECT_TRUE(
        CountAabbHits(bvh, DrawBoxes(query_count, 21), std::vector<int32_t>(query_count, 0)).empty()
    );
}

TEST_F(BVH_bvh, bounds_many_boxes)
{
    constexpr int32_t many = 100000;
    const Boxes boxes = DrawBoxes(many, 10, 0.01f);
    Boxes expected = {{boxes.lowers[0]}, {boxes.uppers[0]}};
    for (int32_t item = 0; item < many; ++item)
    {
        Vec3& lower = expected.lowers[0];
        Vec3& upper = expected.uppers[0];
        lower = {
            std::min(lower.x, boxes.lowers[item].x),
            std::min(lower.y, boxes.lowers[item].y),
            std::min(lower.z, boxes.lowers[item].z)
        };
        upper = {
            std::max(upper.x, boxes.uppers[item].x),
            std::max(upper.y, boxes.uppers[item].y),
            std::max(upper.z, boxes.uppers[item].z)
        };
    }

    const Bvh bvh = BuildBvh(boxes);
    ExpectAabbHits(bvh, boxes);

    const std::vector<Vec3> first = ReadRootBounds(bvh);
    const std::vector<Vec3> second = ReadRootBounds(BuildBvh(boxes));

    EXPECT_EQ(std::memcmp(&first[0], &expected.lowers[0], sizeof(Vec3)), 0);
    EXPECT_EQ(std::memcmp(&first[1], &expected.uppers[0], sizeof(Vec3)), 0);
    EXPECT_EQ(std::memcmp(first.data(), second.data(), 2 * sizeof(Vec3)), 0);
}

TEST_F(BVH_bvh, rejects_mismatched_bounds_groups_and_leaf_sizes)
{
    const Array<Vec3> bounds = Zeros<Vec3>({4}, GetStream());
    const Array<int32_t> groups = Zeros<int32_t>({3}, GetStream());

    EXPECT_THROW(Bvh(bounds, Zeros<Vec3>({3}, GetStream()), GetStream()), ArgumentError);
    EXPECT_THROW(Bvh(bounds, bounds, GetStream(), {BvhConstructor::Lbvh, groups}), ArgumentError);
    EXPECT_THROW(
        Bvh(bounds, bounds, GetStream(), {BvhConstructor::Lbvh, std::nullopt, 0}), ArgumentError
    );
}

TEST_F(BVH_bvh, rejects_strided_bounds)
{
    const Array<Vec3> doubled_bounds = Zeros<Vec3>({8}, GetStream());
    const AnyArray& untyped = doubled_bounds;
    const Array<Vec3> every_other_bound(untyped[{ArraySlice{0, std::nullopt, 2}}]);

    EXPECT_THROW(Bvh(every_other_bound, every_other_bound, GetStream()), ArgumentError);
}
