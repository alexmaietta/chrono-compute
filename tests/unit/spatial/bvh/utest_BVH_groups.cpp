// SPDX-License-Identifier: BSD-3-Clause

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/spatial/bvh/Bvh.h"
#include "support/DeviceTest.h"
#include "utest_BVH_bvh_kernels.h"

using namespace chrono_compute;

namespace {

constexpr int32_t group_count = 5;
constexpr int32_t box_count = 200;
constexpr int32_t query_count = 16;
constexpr float world_size = 10.0f;
constexpr float half_size = 0.5f;
constexpr float query_half_size = 2.0f;

std::vector<Vec3> DrawCenters(int32_t count, uint32_t seed)
{
    std::mt19937 generator(seed);
    const auto draw = [&] { return world_size * static_cast<float>(generator() % 4096) / 4096.0f; };

    std::vector<Vec3> centers;
    for (int32_t i = 0; i < count; ++i)
        centers.push_back({draw(), draw(), draw()});
    return centers;
}

std::vector<Vec3> Shift(std::vector<Vec3> points, float distance)
{
    for (Vec3& point : points)
        point = {point.x + distance, point.y + distance, point.z + distance};
    return points;
}

std::vector<int32_t> InterleaveGroups(int32_t first_group = 0)
{
    std::vector<int32_t> groups;
    for (int32_t box = 0; box < box_count; ++box)
        groups.push_back(first_group + box % group_count);
    return groups;
}

bool IsChosen(const std::vector<Bool>& mask, int32_t group)
{
    const bool has_mask = group >= 0 && group < static_cast<int32_t>(mask.size());
    return has_mask && static_cast<bool>(mask[static_cast<size_t>(group)]);
}

std::vector<Vec3> MoveChosen(
    std::vector<Vec3> centers,
    const std::vector<int32_t>& groups,
    const std::vector<Bool>& mask,
    uint32_t seed
)
{
    const std::vector<Vec3> moved = DrawCenters(static_cast<int32_t>(centers.size()), seed);
    for (size_t box = 0; box < centers.size(); ++box)
    {
        if (IsChosen(mask, groups[box]))
            centers[box] = moved[box];
    }
    return centers;
}

bool AreNear(const Vec3& a, const Vec3& b)
{
    constexpr float reach = half_size + query_half_size;
    return std::abs(a.x - b.x) <= reach && std::abs(a.y - b.y) <= reach &&
           std::abs(a.z - b.z) <= reach;
}

class BVH_groups : public DeviceTest {
  protected:
    static Bvh BuildBvh(
        const std::vector<Vec3>& centers,
        const std::vector<int32_t>& groups,
        BvhOptions options = {}
    )
    {
        options.groups = Array<int32_t>(groups, GetStream());
        if (!options.group_count)
            options.group_count = group_count;
        return Bvh(
            Array<Vec3>(Shift(centers, -half_size), GetStream()),
            Array<Vec3>(Shift(centers, half_size), GetStream()),
            GetStream(),
            options
        );
    }

    static void Move(const Bvh& bvh, const std::vector<Vec3>& centers)
    {
        Array<Vec3>(bvh.GetLowers()).Assign(Shift(centers, -half_size), GetStream());
        Array<Vec3>(bvh.GetUppers()).Assign(Shift(centers, half_size), GetStream());
    }

    static Array<Bool> Upload(const std::vector<Bool>& mask)
    {
        return Array<Bool>(mask, GetStream());
    }

    static std::vector<int32_t> CountHits(const Bvh& bvh, const std::vector<int32_t>& groups)
    {
        const std::vector<Vec3> queries = DrawCenters(query_count, 99);
        const int32_t item_count = static_cast<int32_t>(bvh.GetLowers().GetSize());
        const Array<int32_t, 2> hits = Zeros<int32_t, 2>({query_count, item_count}, GetStream());
        Launch(
            bvh_test::QueryAabbs,
            {query_count, 1, 1},
            {bvh.GetId(),
             Array<Vec3>(Shift(queries, -query_half_size), GetStream()),
             Array<Vec3>(Shift(queries, query_half_size), GetStream()),
             Array<int32_t>(groups, GetStream()),
             hits},
            GetStream()
        );
        return hits.List(GetStream());
    }

    static void ExpectHits(
        const Bvh& bvh,
        const std::vector<Vec3>& centers,
        const std::vector<int32_t>& groups
    )
    {
        const std::vector<Vec3> queries = DrawCenters(query_count, 99);
        std::vector<int32_t> query_groups;
        std::vector<int32_t> hits;
        std::vector<int32_t> group_hits;
        for (size_t query = 0; query < queries.size(); ++query)
        {
            query_groups.push_back(static_cast<int32_t>(query) % group_count);
            for (size_t box = 0; box < centers.size(); ++box)
            {
                const bool is_near = AreNear(queries[query], centers[box]);
                hits.push_back(is_near ? 1 : 0);
                group_hits.push_back(is_near && groups[box] == query_groups[query] ? 1 : 0);
            }
        }

        EXPECT_EQ(CountHits(bvh, {}), hits);
        EXPECT_EQ(CountHits(bvh, query_groups), group_hits);
    }

    static std::vector<int32_t> ListVisitsOutside(
        const Bvh& bvh,
        const std::vector<int32_t>& groups,
        const std::vector<Bool>& mask
    )
    {
        const std::vector<Vec3> queries = DrawCenters(query_count, 99);
        const int32_t item_count = static_cast<int32_t>(groups.size());
        const Array<int32_t, 2> visits = Zeros<int32_t, 2>({query_count, item_count}, GetStream());
        Launch(
            bvh_test::ListVisits,
            {query_count, 1, 1},
            {bvh.GetId(),
             Array<Vec3>(Shift(queries, -query_half_size), GetStream()),
             Array<Vec3>(Shift(queries, query_half_size), GetStream()),
             visits},
            GetStream()
        );

        std::vector<int32_t> outside;
        for (const int32_t visit : visits.List(GetStream()))
        {
            const bool visits_box = visit > 0;
            if (visits_box && !IsChosen(mask, groups[static_cast<size_t>(visit - 1)]))
                outside.push_back(visit);
        }
        return outside;
    }

    static std::vector<float> ListGrowth(const Bvh& bvh)
    {
        const Array<float> growth = Zeros<float>({group_count}, GetStream());
        bvh.MeasureGrowth(growth, GetStream());
        return growth.List(GetStream());
    }
};

class BVH_groups_leaves : public BVH_groups, public ::testing::WithParamInterface<int32_t> {
  protected:
    static BvhOptions GetOptions()
    {
        BvhOptions options;
        options.leaf_size = GetParam();
        return options;
    }
};

}  // namespace

TEST_P(BVH_groups_leaves, update_only_the_chosen_groups)
{
    const std::vector<int32_t> groups = InterleaveGroups();
    const std::vector<Bool> mask = {false, true, false, true, false};
    std::vector<Vec3> centers = DrawCenters(box_count, 1);
    Bvh bvh = BuildBvh(centers, groups, GetOptions());
    const std::vector<int32_t> roots = bvh.GetGroupRoots()->List(GetStream());
    const std::vector<int32_t> visits = ListVisitsOutside(bvh, groups, mask);

    centers = MoveChosen(centers, groups, mask, 2);
    Move(bvh, centers);
    bvh.RefitGroups(Upload(mask), GetStream());
    ExpectHits(bvh, centers, groups);

    centers = MoveChosen(centers, groups, mask, 3);
    Move(bvh, centers);
    bvh.RebuildGroups(Upload(mask), GetStream());
    ExpectHits(bvh, centers, groups);
    EXPECT_EQ(ListVisitsOutside(bvh, groups, mask), visits);

    bvh.Rebuild(GetStream());
    EXPECT_EQ(bvh.GetGroupRoots()->List(GetStream()), roots);
}

TEST_P(BVH_groups_leaves, handle_every_small_group_and_mask)
{
    const std::vector<int32_t> groups = {-1, 0, 2, 2, 4, 4, 4, 7};
    const int32_t count = static_cast<int32_t>(groups.size());
    const std::vector<std::vector<Bool>> masks = {
        {false, false, false, false, false},
        {true, false, false, false, false},
        {false, true, true, false, true},
        {true, true, true, true, true},
    };
    std::vector<Vec3> centers = DrawCenters(count, 4);
    Bvh bvh = BuildBvh(centers, groups, GetOptions());

    uint32_t seed = 5;
    for (const std::vector<Bool>& mask : masks)
    {
        centers = MoveChosen(centers, groups, mask, seed++);
        Move(bvh, centers);
        bvh.RebuildGroups(Upload(mask), GetStream());
        ExpectHits(bvh, centers, groups);
    }
}

INSTANTIATE_TEST_SUITE_P(leaf_sizes, BVH_groups_leaves, ::testing::Values(1, 4));

TEST_F(BVH_groups, handle_trees_of_no_boxes_and_one_box)
{
    const std::vector<Bool> mask(group_count, true);
    Bvh empty = BuildBvh({}, {});
    empty.RebuildGroups(Upload(mask), GetStream());
    empty.RefitGroups(Upload(mask), GetStream());

    Bvh single = BuildBvh(DrawCenters(1, 20), {3});
    const std::vector<Vec3> moved = DrawCenters(1, 21);
    Move(single, moved);
    single.RebuildGroups(Upload(mask), GetStream());
    ExpectHits(single, moved, {3});
}

TEST_F(BVH_groups, replay_with_the_mask_of_the_moment)
{
    const std::vector<int32_t> groups = InterleaveGroups();
    const std::vector<Bool> second_mask = {true, false, false, true, true};
    std::vector<Vec3> centers = DrawCenters(box_count, 6);
    Bvh bvh = BuildBvh(centers, groups);
    Array<Bool> mask = Upload({false, true, false, false, false});

    CaptureBegin(GetStream());
    bvh.RebuildGroups(mask, GetStream());
    const Graph rebuild = CaptureEnd(GetStream());

    centers = MoveChosen(centers, groups, second_mask, 7);
    Move(bvh, centers);
    mask.Assign(second_mask, GetStream());
    CaptureLaunch(rebuild, GetStream());

    ExpectHits(bvh, centers, groups);
}

TEST_F(BVH_groups, give_one_world_alone_the_same_hits_as_in_a_batch)
{
    constexpr int32_t world = 3;
    const std::vector<int32_t> groups = InterleaveGroups();
    const std::vector<Vec3> centers = DrawCenters(box_count, 8);
    const std::vector<Bool> mask(group_count, true);
    Bvh batch = BuildBvh(DrawCenters(box_count, 9), groups);
    Move(batch, centers);
    batch.RebuildGroups(Upload(mask), GetStream());

    std::vector<Vec3> world_centers;
    std::vector<size_t> world_boxes;
    for (size_t box = 0; box < centers.size(); ++box)
    {
        if (groups[box] != world)
            continue;
        world_centers.push_back(centers[box]);
        world_boxes.push_back(box);
    }
    BvhOptions options;
    options.group_count = 1;
    const int32_t world_box_count = static_cast<int32_t>(world_centers.size());
    Bvh alone = BuildBvh(
        DrawCenters(world_box_count, 10), std::vector<int32_t>(world_centers.size(), 0), options
    );
    Move(alone, world_centers);
    alone.RebuildGroups(Upload({true}), GetStream());

    const std::vector<int32_t> batch_hits =
        CountHits(batch, std::vector<int32_t>(query_count, world));
    std::vector<int32_t> world_hits;
    for (size_t query = 0; query < query_count; ++query)
    {
        for (const size_t box : world_boxes)
            world_hits.push_back(batch_hits[query * centers.size() + box]);
    }
    EXPECT_EQ(CountHits(alone, std::vector<int32_t>(query_count, 0)), world_hits);
}

TEST_F(BVH_groups, start_growth_again_only_where_rebuilt)
{
    const std::vector<int32_t> groups = InterleaveGroups();
    BvhOptions options;
    options.track_growth = true;
    Bvh bvh = BuildBvh(DrawCenters(box_count, 11), groups, options);
    Move(bvh, DrawCenters(box_count, 12));
    bvh.Refit(GetStream());
    const std::vector<float> worn = ListGrowth(bvh);

    bvh.RebuildGroups(Upload({false, false, true, false, false}), GetStream());

    std::vector<float> expected = worn;
    expected[2] = 1.0f;
    EXPECT_GT(worn[2], 1.0f);
    EXPECT_EQ(ListGrowth(bvh), expected);
}

TEST_F(BVH_groups, reject_unusable_masks_and_trees)
{
    const std::vector<int32_t> groups = InterleaveGroups();
    const std::vector<Vec3> centers = DrawCenters(box_count, 13);
    const Array<Bool> mask = Upload(std::vector<Bool>(group_count, true));
    Bvh bvh = BuildBvh(centers, groups);
    EXPECT_THROW(bvh.RefitGroups(Upload({true}), GetStream()), ArgumentError);

    Bvh ungrouped(bvh.GetLowers(), bvh.GetUppers(), GetStream());
    EXPECT_THROW(ungrouped.RebuildGroups(mask, GetStream()), ArgumentError);

    BvhOptions options;
    options.constructor = BvhConstructor::Sah;
    Bvh from_host = BuildBvh(centers, groups, options);
    from_host.RefitGroups(mask, GetStream());
    EXPECT_THROW(from_host.RebuildGroups(mask, GetStream()), UnsupportedError);
}
